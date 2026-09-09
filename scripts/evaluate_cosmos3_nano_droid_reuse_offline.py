#!/usr/bin/env python3
"""Evaluate Cosmos3 Nano temporal activation reuse on cached DROID requests."""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = Path("/mnt/others/model/Cosmos3-Nano-Policy-DROID")
DEFAULT_DATA_ROOT = Path("/mnt/others/datasets/Cosmos3-DROID-offline-500")
DEFAULT_OUTPUT = WORKSPACE / "evaluate_results/cosmos3_nano_droid_offline_reuse"
GRANULARITIES = ("linear_call", "token", "tile", "element")
FORMAL_RATIOS = (0.5, 0.75, 0.9, 0.95)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-steps", type=int, default=4)
    parser.add_argument("--row-tile", type=int, default=128)
    parser.add_argument("--channel-tile", type=int, default=128)
    parser.add_argument(
        "--reuse-ratios", type=float, nargs="+", default=list(FORMAL_RATIOS)
    )
    parser.add_argument(
        "--granularities", nargs="+", choices=GRANULARITIES, default=list(GRANULARITIES)
    )
    parser.add_argument("--measure-flops", action="store_true")
    parser.add_argument("--flops-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.num_steps != 4:
        raise ValueError("the Nano DROID formal protocol requires exactly four denoising steps")
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard index/count")
    if args.max_samples <= 0:
        raise ValueError("max samples must be positive")
    if tuple(float(value) for value in args.reuse_ratios) != FORMAL_RATIOS:
        raise ValueError(f"formal reuse ratios are exactly {FORMAL_RATIOS}")


def configure_process(args: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("HF_HOME", "/mnt/others/model/huggingface")
    cosmos_root = "/mnt/others/cosmos-framework"
    current = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = ":".join(
        value for value in (cosmos_root, str(WORKSPACE / "src"), current) if value
    )
    for path in (str(WORKSPACE / "src"), cosmos_root):
        if path not in sys.path:
            sys.path.insert(0, path)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False, default=_json_default) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(line)
        handle.flush()
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def capture_rng(torch_module) -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch_module.get_rng_state().clone(),
        "cuda": [state.clone() for state in torch_module.cuda.get_rng_state_all()],
    }


def restore_rng(torch_module, state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch_module.set_rng_state(state["torch"])
    torch_module.cuda.set_rng_state_all(state["cuda"])


def condition_id(granularity: str, ratio: float) -> str:
    return f"{granularity}_r{int(round(100 * ratio))}"


def action_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    reference = np.asarray(reference, dtype=np.float32)
    candidate = np.asarray(candidate, dtype=np.float32)
    if reference.shape != (32, 8) or candidate.shape != reference.shape:
        raise ValueError(f"unexpected action shapes: {reference.shape}, {candidate.shape}")
    continuous_error = candidate[:, :7] - reference[:, :7]
    left = reference[:, :7].reshape(-1).astype(np.float64)
    right = candidate[:, :7].reshape(-1).astype(np.float64)
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return {
        "joint_mae": float(np.mean(np.abs(continuous_error))),
        "joint_rmse": float(np.sqrt(np.mean(np.square(continuous_error)))),
        "joint_cosine": float(np.dot(left, right) / denominator) if denominator else 1.0,
        "gripper_mae": float(np.mean(np.abs(candidate[:, -1] - reference[:, -1]))),
        "gripper_binary_agreement": float(
            np.mean((candidate[:, -1] >= 0.5) == (reference[:, -1] >= 0.5))
        ),
    }


def load_request(data_root: Path, sample: dict) -> tuple[dict, np.ndarray]:
    cache_path = data_root / sample["cache_file"]
    with np.load(cache_path) as data:
        obs = {
            "prompt": sample["task"],
            "observation/wrist_image_left": data[
                "observation.image.wrist_image_left"
            ].copy(),
            "observation/exterior_image_1_left": data[
                "observation.image.exterior_image_1_left"
            ].copy(),
            "observation/exterior_image_2_left": data[
                "observation.image.exterior_image_2_left"
            ].copy(),
            "observation/joint_position": data["joint_position"].copy(),
            "observation/gripper_position": data["gripper_position"].copy(),
        }
        gt_action = data["gt_action"].astype(np.float32, copy=True)
    return obs, gt_action


def sample_seed(base_seed: int, sample_id: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{sample_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def make_service(args: argparse.Namespace):
    from cosmos_framework.scripts.action_policy_server_robolab import (
        RobolabPolicyService,
        RobolabServerArgs,
    )

    class OfflinePolicyService(RobolabPolicyService):
        def _build_setup_args(self, server_args):
            setup = super()._build_setup_args(server_args)
            return setup.model_copy(
                update={"use_torch_compile": False, "use_cuda_graphs": False}
            )

    server_args = RobolabServerArgs(
        checkpoint_path=str(args.checkpoint),
        output_dir=args.output_dir / f"runtime_gpu{args.gpu}",
        guardrails=False,
        decode_video=False,
        deterministic_seed=True,
        seed=args.seed,
        num_steps=args.num_steps,
        action_chunk_size=32,
        action_dim=8,
        action_space="joint_pos",
        use_state=True,
        history_length=1,
    )
    return OfflinePolicyService(server_args)


def infer(service, obs: dict, seed: int) -> np.ndarray:
    service.cfg = dataclasses.replace(service.cfg, seed=int(seed))
    result = service.infer(obs)
    action = np.asarray(result["action"], dtype=np.float32)
    if action.shape != (32, 8) or not np.isfinite(action).all():
        raise RuntimeError(f"invalid Nano action output: {action.shape}")
    return action


def supported_flops(torch_module, call) -> tuple[int, dict[str, int]]:
    from torch.utils.flop_counter import FlopCounterMode

    counter = FlopCounterMode(display=False)
    with counter:
        call()
    torch_module.cuda.synchronize()
    counts = {
        str(operation): int(value)
        for operation, value in counter.get_flop_counts().get("Global", {}).items()
    }
    return sum(counts.values()), dict(sorted(counts.items()))


def plan_payload(plan, allocation: dict, total_flops: int | None) -> dict:
    saved_logical = plan.dense_logical_flops - plan.planned_logical_flops
    saved_physical = plan.dense_logical_flops - plan.planned_physical_flops
    return {
        "target_post_warmup_reuse_ratio": plan.spec.target_post_warmup_reuse_ratio,
        "target_full_request_compute_ratio": plan.spec.target_full_request_compute_ratio,
        "dense_target_linear_flops": plan.dense_logical_flops,
        "planned_logical_flops": plan.planned_logical_flops,
        "planned_physical_flops": plan.planned_physical_flops,
        "target_groups": plan.target_groups,
        "target_modules": plan.target_modules,
        "actual_post_warmup_logical_reuse_ratio": allocation[
            "actual_post_warmup_logical_reuse_ratio"
        ],
        "actual_post_warmup_physical_reuse_ratio": allocation[
            "actual_post_warmup_physical_reuse_ratio"
        ],
        "target_linear_logical_flops_saved_ratio": saved_logical
        / plan.dense_logical_flops,
        "target_linear_physical_flops_saved_ratio": saved_physical
        / plan.dense_logical_flops,
        "supported_end_to_end_logical_flops_saved_ratio": (
            saved_logical / total_flops if total_flops else None
        ),
        "supported_end_to_end_physical_flops_saved_ratio": (
            saved_physical / total_flops if total_flops else None
        ),
    }


def save_dense_action(path: Path, action: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        previous = np.load(path)
        np.testing.assert_allclose(previous, action, rtol=0.0, atol=0.0)
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.npy")
    with temporary.open("wb") as handle:
        np.save(handle, action)
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    validate_args(args)
    configure_process(args)

    import torch

    from qi.analysis.cosmos3_nano_granularity_reuse import (
        cosmos3_nano_target_manifest,
        discover_cosmos3_nano_linear_targets,
        validate_cosmos3_nano_target_manifest,
    )
    from qi.analysis.cosmos_granularity_reuse import (
        DenseTraceGranularityController,
        GranularityReuseSpec,
    )

    manifest = json.loads((args.data_root / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("materialized"):
        raise RuntimeError("DROID cache manifest is not fully materialized")
    samples = list(manifest["samples"])[: args.max_samples]
    samples = [
        sample
        for index, sample in enumerate(samples)
        if index % args.shard_count == args.shard_index
    ]
    if not samples:
        raise RuntimeError("worker shard has no samples")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / f"worker_{args.shard_index:02d}.jsonl"
    if args.force and result_path.exists():
        result_path.unlink()
    completed = {
        (row["sample_id"], row["condition"]) for row in read_jsonl(result_path)
    }

    service = make_service(args)
    targets = discover_cosmos3_nano_linear_targets(service.model)
    target_manifest = cosmos3_nano_target_manifest(service.model, targets)
    validate_cosmos3_nano_target_manifest(target_manifest)

    flops_path = args.output_dir / "flops_reference.json"
    total_flops = None
    if flops_path.is_file():
        total_flops = int(json.loads(flops_path.read_text())["supported_total_flops"])
    first_obs, _first_gt = load_request(args.data_root, samples[0])
    first_seed = sample_seed(args.seed, samples[0]["sample_id"])
    if args.measure_flops and args.shard_index == 0:
        infer(service, first_obs, first_seed)
        total_flops, operation_flops = supported_flops(
            torch, lambda: infer(service, first_obs, first_seed)
        )
        write_json_atomic(
            flops_path,
            {
                "supported_total_flops": total_flops,
                "operation_flops": operation_flops,
                "sample_id": samples[0]["sample_id"],
            },
        )
    if args.flops_only:
        if not args.measure_flops or args.shard_index != 0:
            raise ValueError("--flops-only requires --measure-flops on shard 0")
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        return

    run_manifest = {
        "schema_version": 1,
        "protocol": {
            "dataset": manifest["dataset"],
            "dataset_samples_sha256": manifest["samples_sha256"],
            "requested_sample_count": min(args.max_samples, manifest["sample_count"]),
            "worker_sample_count": len(samples),
            "shard_index": args.shard_index,
            "shard_count": args.shard_count,
            "num_denoising_steps": args.num_steps,
            "calls_per_denoising_step": 2,
            "step_zero_dense": True,
            "post_warmup_reuse_ratios": list(args.reuse_ratios),
            "granularities": list(args.granularities),
            "row_tile": args.row_tile,
            "channel_tile": args.channel_tile,
            "torch_compile": False,
            "cuda_graph": False,
            "guardrails": False,
            "decode_video": False,
            "oracle_only": True,
            "measured_sparse_kernel_speedup": False,
        },
        "checkpoint": str(args.checkpoint.resolve()),
        "target_manifest": target_manifest,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
    }
    write_json_atomic(
        args.output_dir / f"worker_{args.shard_index:02d}_manifest.json",
        run_manifest,
    )

    try:
        for granularity in args.granularities:
            specs = tuple(
                GranularityReuseSpec(
                    granularity=granularity,
                    post_warmup_reuse_ratio=float(ratio),
                    row_tile=args.row_tile,
                    channel_tile=args.channel_tile,
                    denoising_steps=args.num_steps,
                    calls_per_denoising_step=2,
                )
                for ratio in args.reuse_ratios
            )
            controller = DenseTraceGranularityController(
                specs[0],
                trace_specs=specs,
                quality_only_dense_replay=True,
                keep_masks_on_device=False,
            )
            installed = controller.install_targets(targets)
            validate_cosmos3_nano_target_manifest(
                {**target_manifest, **installed, "role_counts": target_manifest["role_counts"]}
            )
            try:
                for sample_index, sample in enumerate(samples, start=1):
                    conditions = [
                        condition_id(granularity, ratio)
                        for ratio in args.reuse_ratios
                    ]
                    if all((sample["sample_id"], value) in completed for value in conditions):
                        continue
                    obs, gt_action = load_request(args.data_root, sample)
                    seed = sample_seed(args.seed, sample["sample_id"])
                    rng = capture_rng(torch)
                    controller.begin_trace()
                    started = time.perf_counter()
                    dense_action = infer(service, obs, seed)
                    torch.cuda.synchronize()
                    trace_seconds = time.perf_counter() - started
                    plans = controller.finalize_traces()
                    dense_path = args.output_dir / "dense_actions" / f"{sample['sample_id']}.npy"
                    save_dense_action(dense_path, dense_action)
                    dense_key = (sample["sample_id"], "dense")
                    if dense_key not in completed:
                        append_jsonl(
                            result_path,
                            {
                                "sample_id": sample["sample_id"],
                                "episode_index": sample["episode_index"],
                                "institution": sample["institution"],
                                "condition": "dense",
                                "granularity": "dense",
                                "post_warmup_reuse_ratio": 0.0,
                                "seed": seed,
                                "trace_seconds": trace_seconds,
                                "replay_seconds": 0.0,
                                "dense_delta": action_metrics(dense_action, dense_action),
                                "ground_truth": action_metrics(gt_action, dense_action),
                                "allocation": None,
                                "plan": None,
                            },
                        )
                        completed.add(dense_key)
                    for ratio, plan in zip(args.reuse_ratios, plans):
                        condition = condition_id(granularity, ratio)
                        key = (sample["sample_id"], condition)
                        if key in completed:
                            continue
                        restore_rng(torch, rng)
                        controller.begin_replay(plan)
                        replay_started = time.perf_counter()
                        replay_action = infer(service, obs, seed)
                        torch.cuda.synchronize()
                        replay_seconds = time.perf_counter() - replay_started
                        allocation = controller.replay_summary()
                        append_jsonl(
                            result_path,
                            {
                                "sample_id": sample["sample_id"],
                                "episode_index": sample["episode_index"],
                                "institution": sample["institution"],
                                "condition": condition,
                                "granularity": granularity,
                                "post_warmup_reuse_ratio": ratio,
                                "seed": seed,
                                "trace_seconds": trace_seconds,
                                "replay_seconds": replay_seconds,
                                "dense_delta": action_metrics(
                                    dense_action, replay_action
                                ),
                                "ground_truth": action_metrics(
                                    gt_action, replay_action
                                ),
                                "allocation": allocation,
                                "plan": plan_payload(plan, allocation, total_flops),
                            },
                        )
                        completed.add(key)
                    controller.end_query()
                    print(
                        f"gpu={args.gpu} shard={args.shard_index} "
                        f"granularity={granularity} sample={sample_index}/{len(samples)} "
                        f"id={sample['sample_id']}",
                        flush=True,
                    )
            finally:
                controller.restore()
                torch.cuda.empty_cache()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
