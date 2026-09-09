from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qi import ArtifactModality, InferenceMode, InferenceOptions, ObservationBundle, WAMRequest, create_runner
from qi.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FastWAM on a small LIBERO HDF5 subset.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--max-tasks", type=int, default=3)
    parser.add_argument("--demo-index", type=int, default=0)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def _select_files(dataset_root: Path, max_tasks: int) -> list[Path]:
    files = sorted(dataset_root.glob("*_demo.hdf5"))
    if not files:
        raise FileNotFoundError(f"No *_demo.hdf5 files found under {dataset_root}")
    if max_tasks <= 0:
        raise ValueError(f"max_tasks must be positive, got {max_tasks}")

    selected: list[Path] = []
    for scene in ("KITCHEN", "LIVING_ROOM", "STUDY"):
        match = next((path for path in files if path.name.startswith(f"{scene}_SCENE")), None)
        if match is not None:
            selected.append(match)
            if len(selected) == max_tasks:
                return selected
    for path in files:
        if path not in selected:
            selected.append(path)
            if len(selected) == max_tasks:
                break
    return selected


def _instruction_from_path(path: Path) -> str:
    stem = path.stem.removesuffix("_demo")
    task_slug = re.sub(r"^[A-Z_]+SCENE\d+_", "", stem)
    return task_slug.replace("_", " ")


def _demo_key(data: h5py.Group, demo_index: int) -> str:
    keys = sorted(data.keys(), key=lambda key: int(key.rsplit("_", 1)[1]))
    if demo_index < 0 or demo_index >= len(keys):
        raise IndexError(f"demo_index={demo_index} is outside [0, {len(keys) - 1}]")
    return keys[demo_index]


def _decode_jpeg(value: np.ndarray) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(bytes(value))).convert("RGB"), dtype=np.uint8)


def _resize_camera(image: np.ndarray, size: int = 224) -> np.ndarray:
    return np.asarray(Image.fromarray(image).resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def _load_sample(path: Path, demo_index: int, horizon: int) -> dict[str, object]:
    with h5py.File(path, "r") as handle:
        data = handle["data"]
        key = _demo_key(data, demo_index)
        demo = data[key]
        if int(demo["actions"].shape[0]) < horizon:
            raise ValueError(f"{path.name}/{key} has fewer than {horizon} actions")
        agent = _resize_camera(_decode_jpeg(demo["obs/agentview_rgb_jpeg"][0]))
        wrist = _resize_camera(_decode_jpeg(demo["obs/eye_in_hand_rgb_jpeg"][0]))
        rgb = np.concatenate([agent, wrist], axis=1)
        state = np.concatenate(
            [
                np.asarray(demo["obs/ee_pos"][0], dtype=np.float32),
                np.asarray(demo["obs/ee_ori"][0], dtype=np.float32),
                np.asarray(demo["obs/gripper_states"][0], dtype=np.float32),
            ]
        )
        actions = np.asarray(demo["actions"][:horizon], dtype=np.float32)
        return {
            "demo_key": key,
            "num_frames": int(demo["actions"].shape[0]),
            "rgb": rgb,
            "state": state,
            "actions": actions,
        }


def _compose_config(checkpoint: Path, dataset_stats: Path):
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        return compose(
            config_name="sim_libero.yaml",
            overrides=[
                "task=libero_uncond_2cam224_1e-4",
                f"ckpt={checkpoint}",
                f"EVALUATION.dataset_stats_path={dataset_stats}",
                "EVALUATION.expert_cache=false",
                "EVALUATION.cuda_graph=false",
                "EVALUATION.torch_compile=false",
            ],
        )


def _predict(runner, sample: dict[str, object], instruction: str, *, steps: int, seed: int) -> np.ndarray:
    rgb = np.asarray(sample["rgb"], dtype=np.uint8)
    frame = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0)
    request = WAMRequest(
        observation=ObservationBundle(
            condition_frame=frame,
            state=np.asarray(sample["state"], dtype=np.float32),
            prompt=DEFAULT_PROMPT.format(task=instruction),
            source="tests.libero.hdf5_subset",
        ),
        mode=InferenceMode.ACTION,
        options=InferenceOptions(
            action_horizon=32,
            num_video_frames=9,
            num_inference_steps=steps,
            seed=seed,
            rand_device="cpu",
            cuda_graph=False,
        ),
    )
    artifacts = runner.infer(request)
    payload = next(item.payload for item in artifacts if item.modality is ArtifactModality.ACTION)
    if hasattr(payload, "detach"):
        payload = payload.detach().cpu().numpy()
    predicted = np.asarray(payload, dtype=np.float32)
    predicted[:, -1] = 1.0 - 2.0 * predicted[:, -1]
    return predicted


def _metrics(predicted: np.ndarray, target: np.ndarray) -> dict[str, float]:
    continuous_error = predicted[:, :6] - target[:, :6]
    predicted_gripper = np.where(predicted[:, -1] >= 0.0, 1.0, -1.0)
    target_gripper = np.where(target[:, -1] >= 0.0, 1.0, -1.0)
    return {
        "continuous_mae": float(np.mean(np.abs(continuous_error))),
        "continuous_rmse": float(np.sqrt(np.mean(np.square(continuous_error)))),
        "gripper_accuracy": float(np.mean(predicted_gripper == target_gripper)),
    }


def main() -> None:
    args = _parse_args()
    dataset_root = args.dataset_root.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve()
    dataset_stats = args.dataset_stats.expanduser().resolve()
    selected_files = _select_files(dataset_root, args.max_tasks)
    samples = [(path, _load_sample(path, args.demo_index, horizon=32)) for path in selected_files]

    cfg = _compose_config(checkpoint, dataset_stats)
    load_start = time.perf_counter()
    runner = create_runner(
        cfg=cfg,
        ckpt=str(checkpoint),
        dataset_stats=str(dataset_stats),
        device=args.device,
        mixed_precision="bf16",
        cuda_graph=False,
        torch_compile=False,
        load_text_encoder=True,
    )
    load_seconds = time.perf_counter() - load_start

    results = []
    try:
        for index, (path, sample) in enumerate(samples):
            instruction = _instruction_from_path(path)
            infer_start = time.perf_counter()
            predicted = _predict(
                runner,
                sample,
                instruction,
                steps=args.num_inference_steps,
                seed=args.seed + index,
            )
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            inference_seconds = time.perf_counter() - infer_start
            target = np.asarray(sample["actions"], dtype=np.float32)
            item = {
                "file": str(path),
                "demo_key": sample["demo_key"],
                "instruction": instruction,
                "source_num_frames": sample["num_frames"],
                "inference_seconds": inference_seconds,
                **_metrics(predicted, target),
                "predicted_actions": predicted.tolist(),
                "target_actions": target.tolist(),
            }
            results.append(item)
            print(
                f"{path.name}/{sample['demo_key']}: "
                f"MAE={item['continuous_mae']:.6f} "
                f"RMSE={item['continuous_rmse']:.6f} "
                f"gripper_acc={item['gripper_accuracy']:.3f} "
                f"time={inference_seconds:.3f}s",
                flush=True,
            )
    finally:
        runner.close()

    summary = {
        "dataset_root": str(dataset_root),
        "checkpoint": str(checkpoint),
        "dataset_stats": str(dataset_stats),
        "seed": args.seed,
        "num_inference_steps": args.num_inference_steps,
        "num_samples": len(results),
        "model_load_seconds": load_seconds,
        "continuous_mae_mean": float(np.mean([item["continuous_mae"] for item in results])),
        "continuous_rmse_mean": float(np.mean([item["continuous_rmse"] for item in results])),
        "gripper_accuracy_mean": float(np.mean([item["gripper_accuracy"] for item in results])),
        "samples": results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Results written to {args.output_json}")


if __name__ == "__main__":
    main()
