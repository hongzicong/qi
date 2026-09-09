#!/usr/bin/env python3
"""Measure two simple element-level Cosmos activation-reuse observations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt


WORKSPACE = Path(__file__).resolve().parents[1]
COSMOS_ROOT = Path("/mnt/others/model/cosmos-policy")
DEFAULT_MODEL_DIR = Path("/mnt/others/model/Cosmos-Policy-LIBERO-Predict2-2B")
DEFAULT_DATA_DIR = Path(
    "/mnt/others/datasets/LIBERO-Cosmos-Policy/success_only/libero_10_regen"
)
DEFAULT_TARGET = "net.blocks.14._checkpoint_wrapped_module.mlp.layer2"
GAPS = (1, 2, 4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--task-indices", type=int, nargs="+", default=tuple(range(10)))
    parser.add_argument("--calibration-per-task", type=int, default=2)
    parser.add_argument("--heldout-per-task", type=int, default=2)
    parser.add_argument("--episodes-per-task", type=int, default=5)
    parser.add_argument("--pair-progress", type=float, default=0.5)
    parser.add_argument("--reuse-ratio", type=float, default=0.25)
    parser.add_argument("--row-tile", type=int, default=128)
    parser.add_argument("--channel-tile", type=int, default=128)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--heatmap-clip-quantile", type=float, default=0.995)
    parser.add_argument("--target-module", default=DEFAULT_TARGET)
    parser.add_argument("--expected-rows", type=int, default=1764)
    parser.add_argument("--expected-width", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=195)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_MODEL_DIR / "Cosmos-Policy-LIBERO-Predict2-2B.pt"),
    )
    parser.add_argument(
        "--dataset-stats",
        default=str(DEFAULT_MODEL_DIR / "libero_dataset_statistics.json"),
    )
    parser.add_argument(
        "--t5-embeddings",
        default=str(DEFAULT_MODEL_DIR / "libero_t5_embeddings.pkl"),
    )
    parser.add_argument(
        "--tokenizer-path", default=str(DEFAULT_MODEL_DIR / "tokenizer/tokenizer.pth")
    )
    parser.add_argument(
        "--model-config", default="cosmos_predict2_2b_480p_libero__inference_only"
    )
    parser.add_argument("--config-file", default="cosmos_policy/config/config.py")
    parser.add_argument("--num-denoising-steps", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--flip-images", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_action_chunk_pairs(args, libero_data, split: str, per_task: int):
    """Load deterministic same-episode samples at t and t+chunk_size."""

    if not 0.0 <= args.pair_progress <= 1.0:
        raise ValueError("pair_progress must be in [0, 1]")
    files = sorted(Path(args.data_dir).rglob("*.hdf5"))
    if not files:
        raise FileNotFoundError(f"no HDF5 files below {args.data_dir}")
    pairs = []
    for task_id in args.task_indices:
        path = files[int(task_id)]
        task_name = libero_data.task_name_from_path(path)
        with h5py.File(path, "r") as handle:
            demo_keys = sorted(
                handle["data"].keys(), key=lambda key: int(key.split("_")[-1])
            )
            selected = libero_data._split_demo_keys(
                demo_keys, int(task_id), args.seed, args.episodes_per_task, split
            )[:per_task]
            if len(selected) != per_task:
                raise RuntimeError(
                    f"task {task_id} split {split} yielded {len(selected)} episodes"
                )
            for episode_index, demo_key in enumerate(selected):
                episode = handle[f"data/{demo_key}"]
                actions = episode["actions"][:].astype(np.float32)
                robot_states = episode["robot_states"]
                obs_group = episode["obs"]
                max_base_step = len(actions) - 1 - args.chunk_size
                if max_base_step < 0:
                    raise RuntimeError(
                        f"{path}:{demo_key} is too short for a {args.chunk_size}-step pair"
                    )
                base_step = int(round(args.pair_progress * max_base_step))
                next_step = base_step + args.chunk_size
                episode_id = f"task{task_id}:{demo_key}"
                pair_id = f"{split}:task{task_id}:{demo_key}:pair{base_step}-{next_step}"
                samples = []
                for chunk_index, step_index in enumerate((base_step, next_step)):
                    primary = libero_data._decode_observation(
                        obs_group, step_index, "agentview_rgb", "agentview_rgb_jpeg"
                    )
                    wrist = libero_data._decode_observation(
                        obs_group,
                        step_index,
                        "eye_in_hand_rgb",
                        "eye_in_hand_rgb_jpeg",
                    )
                    sample = libero_data.LiberoProfileSample(
                        sample_id=f"{pair_id}:chunk{chunk_index}:step{step_index}",
                        task_id=int(task_id),
                        task_name=task_name,
                        episode_id=episode_id,
                        episode_index=episode_index,
                        step_index=step_index,
                        progress=float(step_index / max(len(actions) - 1, 1)),
                        split=split,
                        obs={
                            "primary_image": primary,
                            "wrist_image": wrist,
                            "proprio": robot_states[step_index].astype(np.float32),
                        },
                        target_actions=libero_data._padded_action_chunk(
                            actions, step_index, args.chunk_size
                        ),
                    )
                    samples.append(sample)
                pairs.append(
                    {
                        "pair_id": pair_id,
                        "task_id": int(task_id),
                        "episode_id": episode_id,
                        "base_step": base_step,
                        "next_step": next_step,
                        "split": split,
                        "samples": tuple(samples),
                    }
                )
    return pairs


def flatten_pairs(pairs):
    samples = []
    metadata = {}
    for pair in pairs:
        for chunk_index, sample in enumerate(pair["samples"]):
            samples.append(sample)
            metadata[sample.sample_id] = {
                "pair_id": pair["pair_id"],
                "chunk_index": chunk_index,
                "base_step": pair["base_step"],
                "next_step": pair["next_step"],
            }
    return samples, metadata


def validate_pair_protocol(calibration_pairs, heldout_pairs, chunk_size: int) -> None:
    for pair in [*calibration_pairs, *heldout_pairs]:
        if pair["next_step"] - pair["base_step"] != chunk_size:
            raise RuntimeError("action-chunk pair offset is not exact")
        left, right = pair["samples"]
        if left.episode_id != right.episode_id or left.task_id != right.task_id:
            raise RuntimeError("action-chunk pair crosses task or episode")
    calibration_episodes = {pair["episode_id"] for pair in calibration_pairs}
    heldout_episodes = {pair["episode_id"] for pair in heldout_pairs}
    overlap = calibration_episodes & heldout_episodes
    if overlap:
        raise RuntimeError(f"calibration/held-out episode leakage: {sorted(overlap)}")


def equal_task_summary(
    rows: list[dict],
    metric: str,
    bootstrap_samples: int,
    seed: int,
) -> dict:
    by_task = defaultdict(list)
    for row in rows:
        by_task[int(row["task_id"])].append(float(row[metric]))
    if not by_task:
        raise ValueError("cannot summarize empty rows")
    task_values = np.asarray(
        [np.mean(by_task[task]) for task in sorted(by_task)], dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, task_values.size, size=(bootstrap_samples, task_values.size)
    )
    boot = task_values[indices].mean(axis=1)
    return {
        "mean": float(task_values.mean()),
        "median": float(np.median(task_values)),
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
        "task_count": int(task_values.size),
    }


def shared_vmax(heatmaps: list[np.ndarray], quantile: float) -> float:
    if not 0.0 < quantile <= 1.0:
        raise ValueError("heatmap quantile must be in (0, 1]")
    values = [float(np.quantile(value, quantile)) for value in heatmaps]
    result = max(values)
    return result if result > 0.0 else 1.0


def plot_observation_1(
    output_dir: Path,
    heatmaps: dict[int, np.ndarray],
    representative_sample_id: str,
    quantile: float,
) -> None:
    ordered = [heatmaps[gap] for gap in GAPS]
    vmax = shared_vmax(ordered, quantile)
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.2), sharex=True, sharey=True)
    image = None
    for axis, gap, values in zip(axes, GAPS, ordered):
        image = axis.imshow(
            values,
            aspect="auto",
            interpolation="nearest",
            cmap="magma",
            vmin=0.0,
            vmax=vmax,
            origin="upper",
        )
        axis.set_title(f"Gap {gap}: |X{gap} - X0|")
        axis.set_xlabel("Activation channel")
        axis.set_xticks((0, 2048, 4096, 6144, values.shape[1] - 1))
    axes[0].set_ylabel("Flattened token / spatial position")
    axes[0].set_yticks((0, 588, 1176, ordered[0].shape[0] - 1))
    fig.subplots_adjust(left=0.06, right=0.92, bottom=0.14, top=0.82, wspace=0.08)
    colorbar_axis = fig.add_axes((0.94, 0.14, 0.012, 0.68))
    colorbar = fig.colorbar(image, cax=colorbar_axis)
    colorbar.set_label("|Xd - X0| / RMS(X0)")
    fig.suptitle(
        "Observation 1: elementwise FFN-W2 activation change from denoising Step 0\n"
        f"{representative_sample_id}"
    )
    for suffix in ("png", "pdf"):
        fig.savefig(
            output_dir / f"observation_1_element_delta_heatmaps.{suffix}",
            dpi=240,
        )
    plt.close(fig)


def plot_observation_2(
    output_dir: Path,
    heatmaps: dict[str, np.ndarray],
    scalar_errors: dict[str, float],
    representative_sample_id: str,
    quantile: float,
) -> None:
    granularities = ("element", "tile")
    ordered = [heatmaps[name] for name in granularities]
    vmax = shared_vmax(ordered, quantile)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharex=True, sharey=True)
    image = None
    labels = {"element": "Offline element mask", "tile": "Offline BM128 x BK128 mask"}
    for axis, granularity, values in zip(axes, granularities, ordered):
        image = axis.imshow(
            values,
            aspect="auto",
            interpolation="nearest",
            cmap="magma",
            vmin=0.0,
            vmax=vmax,
            origin="upper",
        )
        axis.set_title(
            f"{labels[granularity]}\n"
            f"activation Relative-L2 = {scalar_errors[granularity]:.4%}"
        )
        axis.set_xlabel("Activation channel")
        axis.set_xticks((0, 2048, 4096, 6144, values.shape[1] - 1))
    axes[0].set_ylabel("Flattened token / spatial position")
    axes[0].set_yticks((0, 588, 1176, ordered[0].shape[0] - 1))
    fig.subplots_adjust(left=0.07, right=0.90, bottom=0.14, top=0.80, wspace=0.08)
    colorbar_axis = fig.add_axes((0.92, 0.14, 0.015, 0.66))
    colorbar = fig.colorbar(image, cax=colorbar_axis)
    colorbar.set_label("Stale-value error / RMS(X0)")
    fig.suptitle(
        "Observation 2: error after applying calibration-only masks to a new sample\n"
        f"{representative_sample_id}, Gap 4"
    )
    for suffix in ("png", "pdf"):
        fig.savefig(
            output_dir / f"observation_2_offline_mask_error_heatmaps.{suffix}",
            dpi=240,
        )
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.num_denoising_steps != 5:
        raise ValueError("the experiment requires exactly five denoising steps")
    if not 0.0 < args.reuse_ratio < 1.0:
        raise ValueError("reuse_ratio must be in (0, 1)")
    if args.row_tile != 128 or args.channel_tile != 128:
        raise ValueError("the tile comparison is fixed to BM128 x BK128")
    if args.bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("COSMOS_POLICY_SKIP_EAGER_CHECKPOINT_DOWNLOADS", "1")
    os.environ.setdefault("COSMOS_POLICY_TOKENIZER_PATH", args.tokenizer_path)
    sys.path.insert(0, str(WORKSPACE / "src"))
    sys.path.insert(0, str(WORKSPACE / "scripts"))
    sys.path.insert(0, str(COSMOS_ROOT))

    import torch

    from analyze_cosmos_activation_tiles import call_action
    from qi.analysis.cosmos_activation_tiles import (
        discover_linear_targets,
        role_manifest,
    )
    from qi.analysis.cosmos_reuse_motivation import (
        AnchoredActivationStream,
        element_reuse_mask,
        expand_tile_reuse_grid,
        flatten_activation,
        mask_retention,
        normalized_absolute_change,
        reuse_relative_l2,
        tile_reuse_grid,
    )
    from cosmos_policy.experiments.ffn_sparsity import libero_data
    from cosmos_policy.experiments.ffn_sparsity.run_profile import build_eval_config
    from cosmos_policy.experiments.robot.cosmos_utils import (
        get_action,
        get_model,
        init_t5_text_embeddings_cache,
        load_dataset_stats,
    )
    from cosmos_policy.utils.utils import set_seed_everywhere

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    set_seed_everywhere(args.seed)

    calibration_pairs = build_action_chunk_pairs(
        args, libero_data, "calibration", args.calibration_per_task
    )
    heldout_pairs = build_action_chunk_pairs(
        args, libero_data, "test", args.heldout_per_task
    )
    validate_pair_protocol(calibration_pairs, heldout_pairs, args.chunk_size)
    calibration_samples, calibration_info = flatten_pairs(calibration_pairs)
    heldout_samples, heldout_info = flatten_pairs(heldout_pairs)
    sample_info = {**calibration_info, **heldout_info}
    representative_sample_id = heldout_pairs[0]["samples"][1].sample_id
    pair_manifest = [
        {
            "pair_id": pair["pair_id"],
            "task_id": pair["task_id"],
            "episode_id": pair["episode_id"],
            "base_step": pair["base_step"],
            "next_step": pair["next_step"],
            "split": pair["split"],
        }
        for pair in [*calibration_pairs, *heldout_pairs]
    ]
    sample_hash = hashlib.sha256(
        json.dumps(pair_manifest, sort_keys=True).encode("utf-8")
    ).hexdigest()

    cfg = build_eval_config(args)
    init_t5_text_embeddings_cache(args.t5_embeddings)
    dataset_stats = load_dataset_stats(args.dataset_stats)
    build_started = time.perf_counter()
    model, _ = get_model(cfg)
    build_seconds = time.perf_counter() - build_started
    targets = discover_linear_targets(model)
    target_map = {target.name: target for target in targets}
    if args.target_module not in target_map:
        matches = [name for name in target_map if name.endswith(".mlp.layer2")]
        raise RuntimeError(
            f"target {args.target_module!r} not found; FFN-W2 candidates: {matches}"
        )
    target = target_map[args.target_module]
    if target.role != "ffn_w2":
        raise RuntimeError(f"target role is {target.role}, expected ffn_w2")

    module_manifest = role_manifest(targets)
    module_manifest.update(
        {
            "expected_unique_linear_count": 454,
            "complete": module_manifest["unique_linear_count"] == 454
            and not module_manifest["unsupported"],
            "target_module": target.name,
            "target_role": target.role,
            "model_build_seconds": build_seconds,
            "gpu": {
                "visible_index": 0,
                "requested_physical_index": str(args.gpu),
                "name": torch.cuda.get_device_name(0),
                "uuid": str(torch.cuda.get_device_properties(0).uuid),
                "compute_capability": list(torch.cuda.get_device_capability(0)),
                "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            },
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
        }
    )
    if not module_manifest["complete"]:
        raise RuntimeError("Cosmos Linear manifest is incomplete")

    current_sample = None
    current_split = ""
    calibration_score_sums: dict[int, torch.Tensor] = {}
    calibration_counts = defaultdict(int)
    offline_element_masks: dict[int, torch.Tensor] = {}
    offline_tile_grids: dict[int, torch.Tensor] = {}
    observation_1_rows: list[dict] = []
    observation_2_rows: list[dict] = []
    observation_1_heatmaps: dict[int, torch.Tensor] = {}
    observation_2_heatmaps: dict[str, torch.Tensor] = {}
    observation_2_representative_errors: dict[str, float] = {}

    def validate_shape(value: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        matrix = flatten_activation(value)
        rows, width = matrix.shape
        if (rows, width) != (args.expected_rows, args.expected_width):
            raise RuntimeError(
                f"unexpected target activation shape {(rows, width)}, "
                f"expected {(args.expected_rows, args.expected_width)}"
            )
        return matrix, rows, width

    def observe(step, current, anchor, delta):
        if step not in GAPS:
            return
        info = sample_info[current_sample.sample_id]
        current_matrix, rows, width = validate_shape(current)
        anchor_matrix, _, _ = validate_shape(anchor)
        delta_matrix, _, _ = validate_shape(delta)
        task_id = int(current_sample.task_id)

        if current_split == "calibration":
            if step == 4:
                score = delta_matrix.float().square().cpu()
                if task_id not in calibration_score_sums:
                    calibration_score_sums[task_id] = score
                else:
                    calibration_score_sums[task_id].add_(score)
                calibration_counts[task_id] += 1
            return

        scores = delta_matrix.float().square()
        element_oracle = element_reuse_mask(scores, args.reuse_ratio)
        tile_oracle_grid = tile_reuse_grid(
            scores, args.reuse_ratio, args.row_tile, args.channel_tile
        )
        tile_oracle = expand_tile_reuse_grid(
            tile_oracle_grid,
            (rows, width),
            args.row_tile,
            args.channel_tile,
        )
        denominator = current_matrix.float().square().sum().clamp_min(1e-30)
        full_relative_l2 = float(torch.sqrt(scores.sum() / denominator).item())
        element_oracle_l2 = reuse_relative_l2(
            delta_matrix, current_matrix, element_oracle
        )
        tile_oracle_l2 = reuse_relative_l2(
            delta_matrix, current_matrix, tile_oracle
        )
        observation_1_rows.append(
            {
                "task_id": task_id,
                "sample_id": current_sample.sample_id,
                "pair_id": info["pair_id"],
                "chunk_index": info["chunk_index"],
                "gap": int(step),
                "full_relative_l2": full_relative_l2,
                "element_oracle_relative_l2": element_oracle_l2,
                "tile_oracle_relative_l2": tile_oracle_l2,
                "element_reuse_ratio": float(element_oracle.float().mean().item()),
                "tile_reuse_ratio": float(tile_oracle.float().mean().item()),
            }
        )

        if current_sample.sample_id == representative_sample_id:
            observation_1_heatmaps[int(step)] = (
                normalized_absolute_change(current_matrix, anchor_matrix).cpu()
            )

        if step != 4:
            return
        offline_element = offline_element_masks[task_id].to(scores.device)
        offline_tile_grid = offline_tile_grids[task_id].to(scores.device)
        offline_tile = expand_tile_reuse_grid(
            offline_tile_grid,
            (rows, width),
            args.row_tile,
            args.channel_tile,
        )
        for granularity, offline_mask, oracle_mask, oracle_l2 in (
            ("element", offline_element, element_oracle, element_oracle_l2),
            ("tile", offline_tile, tile_oracle, tile_oracle_l2),
        ):
            offline_l2 = reuse_relative_l2(
                delta_matrix, current_matrix, offline_mask
            )
            observation_2_rows.append(
                {
                    "task_id": task_id,
                    "sample_id": current_sample.sample_id,
                    "pair_id": info["pair_id"],
                    "chunk_index": info["chunk_index"],
                    "granularity": granularity,
                    "offline_relative_l2": offline_l2,
                    "oracle_relative_l2": oracle_l2,
                    "transfer_penalty": offline_l2 - oracle_l2,
                    "offline_over_oracle": (
                        offline_l2 / oracle_l2 if oracle_l2 > 0.0 else 1.0
                    ),
                    "mask_retention": mask_retention(offline_mask, oracle_mask),
                    "actual_reuse_ratio": float(offline_mask.float().mean().item()),
                }
            )
            if current_sample.sample_id == representative_sample_id:
                change = normalized_absolute_change(current_matrix, anchor_matrix)
                observation_2_heatmaps[granularity] = (
                    change * offline_mask.float()
                ).cpu()
                observation_2_representative_errors[granularity] = offline_l2

    def capture(samples, split):
        nonlocal current_sample, current_split
        current_split = split
        stream = AnchoredActivationStream(
            target,
            observe,
            expected_steps=args.num_denoising_steps,
        )
        stream.install()
        try:
            for index, sample in enumerate(samples):
                current_sample = sample
                stream.begin_request()
                call_action(cfg, model, dataset_stats, sample, args, get_action)
                stream.end_request()
                print(
                    f"element observations {split} {index + 1}/{len(samples)} "
                    f"{sample.sample_id}",
                    flush=True,
                )
        finally:
            stream.remove()

    capture(calibration_samples, "calibration")
    expected_calibration_samples = 2 * args.calibration_per_task
    for task_id in args.task_indices:
        if calibration_counts[int(task_id)] != expected_calibration_samples:
            raise RuntimeError(
                f"task {task_id} calibration count is "
                f"{calibration_counts[int(task_id)]}, "
                f"expected {expected_calibration_samples}"
            )
        mean_scores = (
            calibration_score_sums.pop(int(task_id))
            / calibration_counts[int(task_id)]
        ).cuda()
        offline_element_masks[int(task_id)] = element_reuse_mask(
            mean_scores, args.reuse_ratio
        ).cpu()
        offline_tile_grids[int(task_id)] = tile_reuse_grid(
            mean_scores,
            args.reuse_ratio,
            args.row_tile,
            args.channel_tile,
        ).cpu()
        del mean_scores
        torch.cuda.empty_cache()

    capture(heldout_samples, "heldout")
    if set(observation_1_heatmaps) != set(GAPS):
        raise RuntimeError("representative Observation-1 heatmaps are incomplete")
    if set(observation_2_heatmaps) != {"element", "tile"}:
        raise RuntimeError("representative Observation-2 heatmaps are incomplete")

    observation_1_summary = []
    for gap in GAPS:
        selected = [row for row in observation_1_rows if row["gap"] == gap]
        observation_1_summary.append(
            {
                "gap": gap,
                "full_relative_l2": equal_task_summary(
                    selected,
                    "full_relative_l2",
                    args.bootstrap_samples,
                    args.seed + gap,
                ),
                "element_oracle_relative_l2": equal_task_summary(
                    selected,
                    "element_oracle_relative_l2",
                    args.bootstrap_samples,
                    args.seed + 10 + gap,
                ),
                "tile_oracle_relative_l2": equal_task_summary(
                    selected,
                    "tile_oracle_relative_l2",
                    args.bootstrap_samples,
                    args.seed + 20 + gap,
                ),
            }
        )

    observation_2_summary = []
    for index, granularity in enumerate(("element", "tile")):
        selected = [
            row for row in observation_2_rows
            if row["granularity"] == granularity
        ]
        observation_2_summary.append(
            {
                "granularity": granularity,
                "offline_relative_l2": equal_task_summary(
                    selected,
                    "offline_relative_l2",
                    args.bootstrap_samples,
                    args.seed + 100 + index,
                ),
                "oracle_relative_l2": equal_task_summary(
                    selected,
                    "oracle_relative_l2",
                    args.bootstrap_samples,
                    args.seed + 110 + index,
                ),
                "transfer_penalty": equal_task_summary(
                    selected,
                    "transfer_penalty",
                    args.bootstrap_samples,
                    args.seed + 120 + index,
                ),
                "offline_over_oracle": equal_task_summary(
                    selected,
                    "offline_over_oracle",
                    args.bootstrap_samples,
                    args.seed + 130 + index,
                ),
                "mask_retention": equal_task_summary(
                    selected,
                    "mask_retention",
                    args.bootstrap_samples,
                    args.seed + 140 + index,
                ),
            }
        )

    observation_1_numpy = {
        gap: value.numpy() for gap, value in observation_1_heatmaps.items()
    }
    observation_2_numpy = {
        name: value.numpy() for name, value in observation_2_heatmaps.items()
    }
    plot_observation_1(
        output_dir,
        observation_1_numpy,
        representative_sample_id,
        args.heatmap_clip_quantile,
    )
    plot_observation_2(
        output_dir,
        observation_2_numpy,
        observation_2_representative_errors,
        representative_sample_id,
        args.heatmap_clip_quantile,
    )

    write_csv(output_dir / "observation_1_metrics.csv", observation_1_rows)
    write_csv(output_dir / "observation_2_transfer_metrics.csv", observation_2_rows)
    torch.save(
        {
            "schema_version": 2,
            "target_module": target.name,
            "representative_sample_id": representative_sample_id,
            "observation_1_normalized_absolute_change": observation_1_heatmaps,
            "observation_2_normalized_stale_error": observation_2_heatmaps,
        },
        output_dir / "heatmap_tensors.pt",
    )
    torch.save(
        {
            "schema_version": 2,
            "reuse_ratio": args.reuse_ratio,
            "row_tile": args.row_tile,
            "channel_tile": args.channel_tile,
            "element_masks": offline_element_masks,
            "tile_grids": offline_tile_grids,
        },
        output_dir / "offline_masks.pt",
    )

    summary = {
        "schema_version": 2,
        "experiment": "cosmos_element_activation_observations",
        "args": vars(args),
        "sample_hash": sample_hash,
        "pair_manifest": pair_manifest,
        "module_manifest": module_manifest,
        "representative_sample_id": representative_sample_id,
        "observation_1": observation_1_summary,
        "observation_2": observation_2_summary,
        "representative_observation_2_relative_l2": (
            observation_2_representative_errors
        ),
        "protocol_checks": {
            "task_count": len(args.task_indices),
            "calibration_pairs": len(calibration_pairs),
            "heldout_pairs": len(heldout_pairs),
            "calibration_heldout_episode_disjoint": True,
            "action_chunk_offset": args.chunk_size,
            "denoising_steps": args.num_denoising_steps,
            "activation_shape": [args.expected_rows, args.expected_width],
            "elementwise_observation_1": True,
            "offline_masks_use_calibration_only": True,
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "module_manifest.json").write_text(
        json.dumps(module_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    observation_1_text = "\n".join(
        f"- Gap {row['gap']}: full={row['full_relative_l2']['mean']:.6f}, "
        f"element-oracle={row['element_oracle_relative_l2']['mean']:.6f}, "
        f"tile-oracle={row['tile_oracle_relative_l2']['mean']:.6f}."
        for row in observation_1_summary
    )
    observation_2_text = "\n".join(
        f"- {row['granularity']}: offline={row['offline_relative_l2']['mean']:.6f}, "
        f"oracle={row['oracle_relative_l2']['mean']:.6f}, "
        f"penalty={row['transfer_penalty']['mean']:.6f}, "
        f"retention={row['mask_retention']['mean']:.2%}."
        for row in observation_2_summary
    )
    results_md = f"""# Cosmos element-level reuse observations

## Observation 1

{observation_1_text}

## Observation 2

{observation_2_text}
"""
    (output_dir / "observation_results.md").write_text(
        results_md, encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
