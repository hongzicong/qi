#!/usr/bin/env python3
"""Profile FastWAM FFN hot/cold neurons and run static-set interventions."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import sys
import time
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
import pandas as pd
import torch
from hydra import compose, initialize_config_dir
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from qi.adapters.fastwam import build_fastwam_adapter
from qi.analysis.ffn_hotness import (
    DynamicFFNOracleController,
    DynamicFFNOracleObserver,
    FFNHotnessObserver,
    FFNInterventionController,
    FFNRelativeErrorObserver,
    binarize_gripper,
    gini_coefficient,
    jaccard_index,
    lorenz_curve,
    ratio_key,
)
from qi.contracts import (
    ArtifactModality,
    InferenceMode,
    InferenceOptions,
    ObservationBundle,
    ResourceSpec,
    WAMRequest,
)
from qi.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT


DEFAULT_DATASET_ROOT = Path(
    "/mnt/others/datasets/LIBERO-Cosmos-Policy/success_only/libero_10_regen"
)
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints/fastwam_release/libero_uncond_2cam224.pt"
DEFAULT_STATS = (
    PROJECT_ROOT
    / "checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json"
)
RATIOS = (0.1, 0.2, 0.3, 0.4)
FRAME_FRACTIONS = (0.0, 0.5, 0.9)
DYNAMIC_RATIOS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
DYNAMIC_FRAME_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 0.9)


@dataclass(frozen=True)
class QuerySpec:
    query_id: str
    task: str
    instruction: str
    hdf5_path: str
    demo_id: str
    frame_index: int
    trajectory_length: int
    phase_fraction: float


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="phase", required=True)

    observe = subparsers.add_parser("observe")
    observe.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    observe.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    observe.add_argument("--dataset-stats", type=Path, default=DEFAULT_STATS)
    observe.add_argument("--output", type=Path, required=True)
    observe.add_argument("--device", default="cuda")
    observe.add_argument("--shard-index", type=int, default=0)
    observe.add_argument("--num-shards", type=int, default=1)
    observe.add_argument("--max-queries", type=int, default=0)
    observe.add_argument("--num-inference-steps", type=int, default=10)
    observe.add_argument("--seed", type=int, default=42)

    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--stats", type=Path, nargs="+", required=True)
    summarize.add_argument("--output-dir", type=Path, required=True)
    summarize.add_argument("--random-seeds", type=int, default=5)
    summarize.add_argument("--jaccard-pairs", type=int, default=200)

    fidelity = subparsers.add_parser("fidelity")
    fidelity.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    fidelity.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    fidelity.add_argument("--dataset-stats", type=Path, default=DEFAULT_STATS)
    fidelity.add_argument("--rankings", type=Path, required=True)
    fidelity.add_argument("--output", type=Path, required=True)
    fidelity.add_argument("--device", default="cuda")
    fidelity.add_argument("--queries-per-task", type=int, default=5)
    fidelity.add_argument("--max-queries", type=int, default=0)
    fidelity.add_argument("--num-inference-steps", type=int, default=10)
    fidelity.add_argument("--shard-index", type=int, default=0)
    fidelity.add_argument("--num-shards", type=int, default=1)
    fidelity.add_argument("--methods", nargs="+", default=[
        "random_s0",
        "weight_norm",
        "activation_frequency",
        "contribution_frequency",
        "contribution_mass",
    ])

    ffn_error = subparsers.add_parser("ffn-error")
    ffn_error.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    ffn_error.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ffn_error.add_argument("--dataset-stats", type=Path, default=DEFAULT_STATS)
    ffn_error.add_argument("--rankings", type=Path, required=True)
    ffn_error.add_argument("--output", type=Path, required=True)
    ffn_error.add_argument("--device", default="cuda")
    ffn_error.add_argument("--queries-per-task", type=int, default=1)
    ffn_error.add_argument("--max-queries", type=int, default=0)
    ffn_error.add_argument("--num-inference-steps", type=int, default=10)
    ffn_error.add_argument("--shard-index", type=int, default=0)
    ffn_error.add_argument("--num-shards", type=int, default=1)
    ffn_error.add_argument("--methods", nargs="+", default=[
        "random_s0",
        "weight_norm",
        "activation_frequency",
        "contribution_frequency",
        "contribution_mass",
    ])

    dynamic_observe = subparsers.add_parser("dynamic-observe")
    dynamic_observe.add_argument(
        "--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT
    )
    dynamic_observe.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT
    )
    dynamic_observe.add_argument(
        "--dataset-stats", type=Path, default=DEFAULT_STATS
    )
    dynamic_observe.add_argument("--output", type=Path, required=True)
    dynamic_observe.add_argument("--device", default="cuda")
    dynamic_observe.add_argument(
        "--method",
        choices=("random", "weight_norm", "activation", "contribution"),
        default="contribution",
    )
    dynamic_observe.add_argument(
        "--ratios", type=float, nargs="+", default=list(DYNAMIC_RATIOS)
    )
    dynamic_observe.add_argument(
        "--frame-fractions",
        type=float,
        nargs="+",
        default=list(DYNAMIC_FRAME_FRACTIONS),
    )
    dynamic_observe.add_argument("--shard-index", type=int, default=0)
    dynamic_observe.add_argument("--num-shards", type=int, default=1)
    dynamic_observe.add_argument(
        "--queries-per-task",
        type=int,
        default=0,
        help=(
            "If positive, keep this many episode-disjoint demos per task "
            "before sharding; every requested frame fraction is retained."
        ),
    )
    dynamic_observe.add_argument("--max-queries", type=int, default=0)
    dynamic_observe.add_argument("--num-inference-steps", type=int, default=10)
    dynamic_observe.add_argument("--seed", type=int, default=42)

    dynamic_summarize = subparsers.add_parser("dynamic-summarize")
    dynamic_summarize.add_argument("--stats", type=Path, nargs="+", required=True)
    dynamic_summarize.add_argument("--output-dir", type=Path, required=True)

    dynamic_fidelity = subparsers.add_parser("dynamic-fidelity")
    dynamic_fidelity.add_argument(
        "--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT
    )
    dynamic_fidelity.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT
    )
    dynamic_fidelity.add_argument(
        "--dataset-stats", type=Path, default=DEFAULT_STATS
    )
    dynamic_fidelity.add_argument("--output", type=Path, required=True)
    dynamic_fidelity.add_argument("--device", default="cuda")
    dynamic_fidelity.add_argument(
        "--methods",
        nargs="+",
        default=["random", "weight_norm", "activation", "contribution"],
    )
    dynamic_fidelity.add_argument(
        "--ratios", type=float, nargs="+", default=list(DYNAMIC_RATIOS)
    )
    dynamic_fidelity.add_argument("--layer-ratios", type=Path, nargs="*", default=[])
    dynamic_fidelity.add_argument("--queries-per-task", type=int, default=5)
    dynamic_fidelity.add_argument("--max-queries", type=int, default=0)
    dynamic_fidelity.add_argument("--num-inference-steps", type=int, default=10)
    dynamic_fidelity.add_argument("--shard-index", type=int, default=0)
    dynamic_fidelity.add_argument("--num-shards", type=int, default=1)
    dynamic_fidelity.add_argument("--seed", type=int, default=42)
    dynamic_fidelity.add_argument("--random-seeds", type=int, default=5)

    dynamic_fidelity_aggregate = subparsers.add_parser(
        "dynamic-fidelity-aggregate"
    )
    dynamic_fidelity_aggregate.add_argument(
        "--inputs", type=Path, nargs="+", required=True
    )
    dynamic_fidelity_aggregate.add_argument("--output", type=Path, required=True)

    fidelity_aggregate = subparsers.add_parser("fidelity-aggregate")
    fidelity_aggregate.add_argument("--inputs", type=Path, nargs="+", required=True)
    fidelity_aggregate.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _instruction_from_path(path: Path) -> str:
    stem = path.stem.removesuffix("_demo")
    slug = re.sub(r"^[A-Z_]+SCENE\d+_", "", stem)
    return slug.replace("_", " ")


def _demo_sort_key(name: str) -> int:
    return int(name.rsplit("_", 1)[1])


def _stable_seed(base_seed: int, query_id: str) -> int:
    digest = hashlib.sha256(f"{base_seed}|{query_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def enumerate_queries(
    dataset_root: Path,
    *,
    frame_fractions: Iterable[float] = FRAME_FRACTIONS,
) -> list[QuerySpec]:
    queries: list[QuerySpec] = []
    for path in sorted(dataset_root.glob("*_demo.hdf5")):
        task = path.stem.removesuffix("_demo")
        instruction = _instruction_from_path(path)
        with h5py.File(path, "r") as handle:
            data = handle["data"]
            for demo_id in sorted(data.keys(), key=_demo_sort_key):
                demo = data[demo_id]
                length = int(demo["actions"].shape[0])
                indices: dict[int, float] = {}
                for fraction in frame_fractions:
                    index = int(round(fraction * max(0, length - 1)))
                    indices.setdefault(index, fraction)
                for frame_index, fraction in sorted(indices.items()):
                    query_id = f"{task}/{demo_id}/frame_{frame_index:05d}"
                    queries.append(
                        QuerySpec(
                            query_id=query_id,
                            task=task,
                            instruction=instruction,
                            hdf5_path=str(path),
                            demo_id=demo_id,
                            frame_index=frame_index,
                            trajectory_length=length,
                            phase_fraction=fraction,
                        )
                    )
    return queries


def _decode_jpeg(value: np.ndarray) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(bytes(value))).convert("RGB"), dtype=np.uint8)


def _resize_camera(image: np.ndarray, size: int = 224) -> np.ndarray:
    return np.asarray(
        Image.fromarray(image).resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )


def load_query(spec: QuerySpec) -> tuple[torch.Tensor, np.ndarray]:
    with h5py.File(spec.hdf5_path, "r") as handle:
        demo = handle["data"][spec.demo_id]
        index = spec.frame_index
        agent = _resize_camera(_decode_jpeg(demo["obs/agentview_rgb_jpeg"][index]))
        wrist = _resize_camera(_decode_jpeg(demo["obs/eye_in_hand_rgb_jpeg"][index]))
        rgb = np.concatenate([agent, wrist], axis=1)
        state = np.concatenate(
            [
                np.asarray(demo["obs/ee_pos"][index], dtype=np.float32),
                np.asarray(demo["obs/ee_ori"][index], dtype=np.float32),
                np.asarray(demo["obs/gripper_states"][index], dtype=np.float32),
            ]
        )
    frame = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0)
    return frame, state


def compose_config(
    checkpoint: Path,
    dataset_stats: Path,
    *,
    cuda_graph: bool = False,
    torch_compile: bool = False,
):
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        return compose(
            config_name="sim_libero.yaml",
            overrides=[
                "task=libero_uncond_2cam224_1e-4",
                f"ckpt={checkpoint}",
                f"EVALUATION.dataset_stats_path={dataset_stats}",
                "EVALUATION.expert_cache=false",
                f"EVALUATION.cuda_graph={str(cuda_graph).lower()}",
                f"EVALUATION.torch_compile={str(torch_compile).lower()}",
            ],
        )


def build_adapter(
    checkpoint: Path,
    dataset_stats: Path,
    device: str,
    *,
    cuda_graph: bool = False,
    torch_compile: bool = False,
):
    cfg = compose_config(
        checkpoint,
        dataset_stats,
        cuda_graph=cuda_graph,
        torch_compile=torch_compile,
    )
    resource = ResourceSpec(
        device=device,
        dtype="bf16",
        cuda_graph=cuda_graph,
        torch_compile=torch_compile,
    )
    return build_fastwam_adapter(
        resource_spec=resource,
        ckpt=str(checkpoint),
        dataset_stats=str(dataset_stats),
        cfg=cfg,
        load_text_encoder=True,
    )


def infer_action(
    adapter,
    spec: QuerySpec,
    *,
    num_inference_steps: int,
    base_seed: int,
) -> np.ndarray:
    frame, state = load_query(spec)
    request = WAMRequest(
        observation=ObservationBundle(
            condition_frame=frame,
            state=state,
            prompt=DEFAULT_PROMPT.format(task=spec.instruction),
            source="scripts.analyze_fastwam_ffn",
            sequence_id=spec.query_id,
            frame_index=spec.frame_index,
        ),
        mode=InferenceMode.ACTION,
        options=InferenceOptions(
            action_horizon=32,
            num_video_frames=9,
            num_inference_steps=num_inference_steps,
            seed=_stable_seed(base_seed, spec.query_id),
            rand_device="cpu",
            cuda_graph=False,
            expert_cache=False,
        ),
    )
    artifacts = adapter.infer(request)
    payload = next(
        item.payload for item in artifacts if item.modality is ArtifactModality.ACTION
    )
    if isinstance(payload, torch.Tensor):
        payload = payload.detach().cpu().numpy()
    return np.asarray(payload, dtype=np.float32)


def weight_norm_scores(model) -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    for expert_name, expert in model.mot.mixtures.items():
        for layer_idx, block in enumerate(expert.blocks):
            first = block.ffn[0].weight.detach().float()
            second = block.ffn[2].weight.detach().float()
            score = torch.linalg.vector_norm(first, dim=1)
            score *= torch.linalg.vector_norm(second, dim=0)
            output[f"{expert_name}.{layer_idx:02d}"] = score.cpu()
    return output


def _weight_norm_orders(model) -> dict[tuple[str, int], torch.Tensor]:
    output: dict[tuple[str, int], torch.Tensor] = {}
    for layer_name, scores in weight_norm_scores(model).items():
        expert, layer_text = layer_name.split(".")
        output[(expert, int(layer_text))] = torch.argsort(
            scores, descending=True
        )
    return output


def run_observe(args: argparse.Namespace) -> None:
    dataset_root = args.dataset_root.expanduser().resolve()
    queries = enumerate_queries(dataset_root)
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard configuration.")
    queries = [
        query for index, query in enumerate(queries)
        if index % args.num_shards == args.shard_index
    ]
    if args.max_queries > 0:
        queries = queries[: args.max_queries]
    print(f"Loaded {len(queries)} queries for shard {args.shard_index}/{args.num_shards}")

    adapter = build_adapter(args.checkpoint, args.dataset_stats, args.device)
    static_weight_norm_scores = weight_norm_scores(adapter.model)
    observer = FFNHotnessObserver(RATIOS)
    adapter.set_ffn_observer(observer)
    started = time.perf_counter()
    try:
        for index, spec in enumerate(queries, start=1):
            observer.begin_query(
                query_id=spec.query_id,
                task=spec.task,
                demo_id=spec.demo_id,
                frame_index=spec.frame_index,
                phase_fraction=spec.phase_fraction,
            )
            try:
                infer_action(
                    adapter,
                    spec,
                    num_inference_steps=args.num_inference_steps,
                    base_seed=args.seed,
                )
                observer.end_query()
            except Exception:
                observer._query_meta = None
                raise
            elapsed = time.perf_counter() - started
            print(
                f"[{index}/{len(queries)}] {spec.query_id} elapsed={elapsed:.1f}s",
                flush=True,
            )
    finally:
        adapter.set_ffn_observer(None)
        adapter.close()

    payload = observer.export()
    payload["weight_norm_scores"] = static_weight_norm_scores
    payload["query_specs"] = [asdict(query) for query in queries]
    payload["manifest"] = {
        "dataset_root": str(dataset_root),
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset_stats": str(args.dataset_stats.resolve()),
        "num_inference_steps": args.num_inference_steps,
        "seed": args.seed,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"Saved observer shard to {args.output}")


def run_dynamic_observe(args: argparse.Namespace) -> None:
    dataset_root = args.dataset_root.expanduser().resolve()
    ratios = tuple(float(value) for value in args.ratios)
    frame_fractions = tuple(float(value) for value in args.frame_fractions)
    queries = enumerate_queries(
        dataset_root, frame_fractions=frame_fractions
    )
    if args.queries_per_task > 0:
        queries = _balanced_fidelity_queries(queries, args.queries_per_task)
    queries = _shard_queries(
        queries,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    if args.max_queries > 0:
        queries = queries[: args.max_queries]
    print(
        f"Loaded {len(queries)} dynamic-oracle queries for "
        f"{args.method} shard {args.shard_index}/{args.num_shards}"
    )

    adapter = build_adapter(args.checkpoint, args.dataset_stats, args.device)
    observer = DynamicFFNOracleObserver(
        ratios,
        method=args.method,
        weight_norm_orders=_weight_norm_orders(adapter.model),
        random_seed=args.seed,
        target_experts=("action",),
    )
    adapter.set_ffn_observer(observer)
    started = time.perf_counter()
    try:
        for index, spec in enumerate(queries, start=1):
            observer.begin_query(
                query_id=spec.query_id,
                task=spec.task,
                demo_id=spec.demo_id,
                frame_index=spec.frame_index,
                phase_fraction=spec.phase_fraction,
            )
            try:
                infer_action(
                    adapter,
                    spec,
                    num_inference_steps=args.num_inference_steps,
                    base_seed=args.seed,
                )
                observer.end_query()
            except Exception:
                observer._query_meta = None
                raise
            print(
                f"[{index}/{len(queries)}] dynamic-{args.method} "
                f"{spec.query_id} elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
    finally:
        adapter.set_ffn_observer(None)
        adapter.close()

    payload = observer.export()
    payload["query_specs"] = [asdict(query) for query in queries]
    payload["manifest"] = {
        "dataset_root": str(dataset_root),
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset_stats": str(args.dataset_stats.resolve()),
        "method": args.method,
        "ratios": ratios,
        "frame_fractions": frame_fractions,
        "queries_per_task": args.queries_per_task,
        "num_inference_steps": args.num_inference_steps,
        "seed": args.seed,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "selector": "dense_current_state_dynamic_oracle",
        "target_experts": ["action"],
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"Saved dynamic-oracle shard to {args.output}")


def _merge_tensor_map(payloads: list[dict[str, Any]], name: str) -> dict[str, torch.Tensor]:
    merged: dict[str, torch.Tensor] = {}
    for payload in payloads:
        for key, value in payload.get(name, {}).items():
            value = value.float()
            if key in merged:
                merged[key].add_(value)
            else:
                merged[key] = value.clone()
    return merged


def merge_stats(paths: Iterable[Path]) -> dict[str, Any]:
    payloads = [torch.load(path, map_location="cpu", weights_only=False) for path in paths]
    if not payloads:
        raise ValueError("No stats payloads.")
    merged_layers: dict[str, Any] = {}
    for payload in payloads:
        for name, layer in payload["layers"].items():
            target = merged_layers.get(name)
            if target is None:
                target = {
                    **{key: value for key, value in layer.items()
                       if key not in {"activation_frequency", "contribution_frequency", "contribution_mass"}},
                    "activation_frequency": {
                        key: value.float().clone()
                        for key, value in layer["activation_frequency"].items()
                    },
                    "contribution_frequency": {
                        key: value.float().clone()
                        for key, value in layer["contribution_frequency"].items()
                    },
                    "contribution_mass": layer["contribution_mass"].float().clone(),
                }
                merged_layers[name] = target
            else:
                target["event_count"] += layer["event_count"]
                target["call_count"] += layer["call_count"]
                target["contribution_mass"].add_(layer["contribution_mass"].float())
                for key, value in layer["activation_frequency"].items():
                    target["activation_frequency"][key].add_(value.float())
                for key, value in layer["contribution_frequency"].items():
                    target["contribution_frequency"][key].add_(value.float())
    return {
        "ratios": tuple(payloads[0]["ratios"]),
        "layers": merged_layers,
        "queries": [item for payload in payloads for item in payload["queries"]],
        "query_specs": [item for payload in payloads for item in payload.get("query_specs", [])],
        "task_mass": _merge_tensor_map(payloads, "task_mass"),
        "step_mass": _merge_tensor_map(payloads, "step_mass"),
        "weight_norm_scores": payloads[0]["weight_norm_scores"],
        "manifests": [payload.get("manifest", {}) for payload in payloads],
    }


def build_rankings(merged: dict[str, Any], random_seeds: int) -> dict[str, Any]:
    rankings: dict[str, Any] = {}
    for layer_name, layer in merged["layers"].items():
        width = int(layer["width"])
        layer_rankings: dict[str, dict[str, torch.Tensor]] = {}
        for seed in range(random_seeds):
            digest = hashlib.sha256(
                f"random-ranking|{seed}|{layer_name}".encode("utf-8")
            ).digest()
            layer_seed = int.from_bytes(digest[:4], "little") & 0x7FFFFFFF
            generator = torch.Generator(device="cpu").manual_seed(layer_seed)
            order = torch.randperm(width, generator=generator)
            layer_rankings[f"random_s{seed}"] = {
                ratio_key(ratio): order for ratio in RATIOS
            }
        weight_order = torch.argsort(
            merged["weight_norm_scores"][layer_name], descending=True
        )
        mass_order = torch.argsort(layer["contribution_mass"], descending=True)
        layer_rankings["weight_norm"] = {
            ratio_key(ratio): weight_order for ratio in RATIOS
        }
        layer_rankings["contribution_mass"] = {
            ratio_key(ratio): mass_order for ratio in RATIOS
        }
        layer_rankings["activation_frequency"] = {
            key: torch.argsort(value, descending=True)
            for key, value in layer["activation_frequency"].items()
        }
        layer_rankings["contribution_frequency"] = {
            key: torch.argsort(value, descending=True)
            for key, value in layer["contribution_frequency"].items()
        }
        rankings[layer_name] = layer_rankings
    return rankings


def _top_set(vector: torch.Tensor, ratio: float) -> set[int]:
    count = max(1, math.ceil(vector.numel() * ratio))
    return set(torch.topk(vector, count).indices.tolist())


def _summarize_jaccard(
    merged: dict[str, Any],
    *,
    query_pair_samples: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    task_groups: dict[str, dict[str, torch.Tensor]] = {}
    for key, mass in merged["task_mass"].items():
        task, layer = key.split("|", 1)
        task_groups.setdefault(layer, {})[task] = mass
    for layer, groups in task_groups.items():
        for ratio in RATIOS:
            values = [
                jaccard_index(_top_set(left, ratio), _top_set(right, ratio))
                for (_, left), (_, right) in combinations(sorted(groups.items()), 2)
            ]
            if values:
                rows.append({
                    "axis": "task",
                    "layer": layer,
                    "ratio": ratio,
                    "mean": float(np.mean(values)),
                    "median": float(np.median(values)),
                    "p10": float(np.quantile(values, 0.1)),
                    "p90": float(np.quantile(values, 0.9)),
                    "pairs": len(values),
                })
    step_groups: dict[str, dict[int, torch.Tensor]] = {}
    for key, mass in merged["step_mass"].items():
        step_text, layer = key.split("|", 1)
        step = int(step_text)
        if step >= 0 and layer.startswith("action."):
            step_groups.setdefault(layer, {})[step] = mass
    for layer, groups in step_groups.items():
        for ratio in RATIOS:
            values = [
                jaccard_index(_top_set(left, ratio), _top_set(right, ratio))
                for (_, left), (_, right) in combinations(sorted(groups.items()), 2)
            ]
            if values:
                rows.append({
                    "axis": "denoising_step",
                    "layer": layer,
                    "ratio": ratio,
                    "mean": float(np.mean(values)),
                    "median": float(np.median(values)),
                    "p10": float(np.quantile(values, 0.1)),
                    "p90": float(np.quantile(values, 0.9)),
                    "pairs": len(values),
                })
    query_records = merged["queries"]
    rng = np.random.default_rng(42)
    same_task_pairs: list[tuple[int, int]] = []
    cross_task_pairs: list[tuple[int, int]] = []
    by_task: dict[str, list[int]] = {}
    for index, record in enumerate(query_records):
        by_task.setdefault(str(record["metadata"]["task"]), []).append(index)
    tasks = sorted(by_task)
    for _ in range(query_pair_samples):
        task = tasks[int(rng.integers(0, len(tasks)))]
        indices = by_task[task]
        if len(indices) >= 2:
            left, right = rng.choice(indices, size=2, replace=False)
            same_task_pairs.append((int(left), int(right)))
        left_task, right_task = rng.choice(tasks, size=2, replace=False)
        left = int(rng.choice(by_task[str(left_task)]))
        right = int(rng.choice(by_task[str(right_task)]))
        cross_task_pairs.append((left, right))

    for axis, pairs in (
        ("query_same_task", same_task_pairs),
        ("query_cross_task", cross_task_pairs),
    ):
        for layer in sorted(merged["layers"]):
            for ratio in RATIOS:
                key = ratio_key(ratio)
                values = []
                for left, right in pairs:
                    left_values = query_records[left]["contribution_rankings"][layer][key]
                    right_values = query_records[right]["contribution_rankings"][layer][key]
                    values.append(jaccard_index(left_values.tolist(), right_values.tolist()))
                if values:
                    rows.append({
                        "axis": axis,
                        "layer": layer,
                        "ratio": ratio,
                        "mean": float(np.mean(values)),
                        "median": float(np.median(values)),
                        "p10": float(np.quantile(values, 0.1)),
                        "p90": float(np.quantile(values, 0.9)),
                        "pairs": len(values),
                    })
    return pd.DataFrame(rows)


def run_summarize(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)
    merged = merge_stats(args.stats)
    rankings = build_rankings(merged, args.random_seeds)
    torch.save(
        {
            "ratios": RATIOS,
            "rankings": rankings,
            "layers": {
                name: {
                    "expert": layer["expert"],
                    "layer_idx": layer["layer_idx"],
                    "width": layer["width"],
                }
                for name, layer in merged["layers"].items()
            },
        },
        output_dir / "rankings.pt",
    )

    gini_rows: list[dict[str, Any]] = []
    distribution_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    for layer_name, layer in merged["layers"].items():
        mass = layer["contribution_mass"].double()
        mass_total = float(mass.sum().item())
        gini_rows.append({
            "layer": layer_name,
            "expert": layer["expert"],
            "statistic": "contribution_mass",
            "ratio": np.nan,
            "gini": gini_coefficient(mass.numpy()),
        })
        normalized_mass = mass.numpy() / max(mass_total, 1e-12)
        distribution_rows.append({
            "layer": layer_name,
            "expert": layer["expert"],
            "statistic": "contribution_mass",
            "ratio": np.nan,
            "mean": float(np.mean(normalized_mass)),
            "std": float(np.std(normalized_mass)),
            "p50": float(np.quantile(normalized_mass, 0.5)),
            "p90": float(np.quantile(normalized_mass, 0.9)),
            "p99": float(np.quantile(normalized_mass, 0.99)),
            "max": float(np.max(normalized_mass)),
            "nonzero_ratio": float(np.mean(normalized_mass > 0)),
        })
        for key, values in layer["activation_frequency"].items():
            gini_rows.append({
                "layer": layer_name,
                "expert": layer["expert"],
                "statistic": "activation_frequency",
                "ratio": int(key[1:]) / 100.0,
                "gini": gini_coefficient(values.numpy()),
            })
            frequencies = values.numpy() / max(int(layer["event_count"]), 1)
            distribution_rows.append({
                "layer": layer_name,
                "expert": layer["expert"],
                "statistic": "activation_frequency",
                "ratio": int(key[1:]) / 100.0,
                "mean": float(np.mean(frequencies)),
                "std": float(np.std(frequencies)),
                "p50": float(np.quantile(frequencies, 0.5)),
                "p90": float(np.quantile(frequencies, 0.9)),
                "p99": float(np.quantile(frequencies, 0.99)),
                "max": float(np.max(frequencies)),
                "nonzero_ratio": float(np.mean(frequencies > 0)),
            })
        for key, values in layer["contribution_frequency"].items():
            gini_rows.append({
                "layer": layer_name,
                "expert": layer["expert"],
                "statistic": "contribution_frequency",
                "ratio": int(key[1:]) / 100.0,
                "gini": gini_coefficient(values.numpy()),
            })
            frequencies = values.numpy() / max(int(layer["event_count"]), 1)
            distribution_rows.append({
                "layer": layer_name,
                "expert": layer["expert"],
                "statistic": "contribution_frequency",
                "ratio": int(key[1:]) / 100.0,
                "mean": float(np.mean(frequencies)),
                "std": float(np.std(frequencies)),
                "p50": float(np.quantile(frequencies, 0.5)),
                "p90": float(np.quantile(frequencies, 0.9)),
                "p99": float(np.quantile(frequencies, 0.99)),
                "max": float(np.max(frequencies)),
                "nonzero_ratio": float(np.mean(frequencies > 0)),
            })
        for method, by_ratio in rankings[layer_name].items():
            for ratio in RATIOS:
                key = ratio_key(ratio)
                count = max(1, math.ceil(layer["width"] * ratio))
                selected = by_ratio[key][:count]
                coverage_rows.append({
                    "layer": layer_name,
                    "expert": layer["expert"],
                    "method": method,
                    "ratio": ratio,
                    "coverage": float(mass[selected].sum().item() / max(mass_total, 1e-12)),
                })
    gini_df = pd.DataFrame(gini_rows)
    distribution_df = pd.DataFrame(distribution_rows)
    coverage_df = pd.DataFrame(coverage_rows)
    jaccard_df = _summarize_jaccard(
        merged,
        query_pair_samples=args.jaccard_pairs,
    )

    union_rows: list[dict[str, Any]] = []
    for query in merged["queries"]:
        task = query["metadata"]["task"]
        for expert in ("video", "action"):
            for ratio in RATIOS:
                union_rows.append({
                    "query_id": query["metadata"]["query_id"],
                    "task": task,
                    "scope": "single_token",
                    "expert": expert,
                    "ratio": ratio,
                    "union_ratio": ratio,
                })
        for key, value in query.get("chunk_union_ratio", {}).items():
            parts = key.split(".")
            union_rows.append({
                "query_id": query["metadata"]["query_id"],
                "task": task,
                "scope": "chunk",
                "expert": parts[0],
                "ratio": int(parts[-1][1:]) / 100.0,
                "union_ratio": value,
            })
        for _, by_ratio in query.get("action_step_union_ratio", {}).items():
            for key, value in by_ratio.items():
                union_rows.append({
                    "query_id": query["metadata"]["query_id"],
                    "task": task,
                    "scope": "action_denoising_step",
                    "expert": "action",
                    "ratio": int(key[1:]) / 100.0,
                    "union_ratio": value,
                })
        for key, value in query.get("action_full_inference_union_ratio", {}).items():
            union_rows.append({
                "query_id": query["metadata"]["query_id"],
                "task": task,
                "scope": "action_full_inference",
                "expert": "action",
                "ratio": int(key[1:]) / 100.0,
                "union_ratio": value,
            })
        for key, value in query.get("video_prefill_union_ratio", {}).items():
            union_rows.append({
                "query_id": query["metadata"]["query_id"],
                "task": task,
                "scope": "video_full_prefill",
                "expert": "video",
                "ratio": int(key[1:]) / 100.0,
                "union_ratio": value,
            })
    union_df = pd.DataFrame(union_rows)
    gini_df.to_csv(tables_dir / "gini.csv", index=False)
    distribution_df.to_csv(tables_dir / "frequency_distribution.csv", index=False)
    coverage_df.to_csv(tables_dir / "static_coverage.csv", index=False)
    jaccard_df.to_csv(tables_dir / "jaccard.csv", index=False)
    union_df.to_csv(tables_dir / "union_ratio.csv", index=False)

    try:
        import matplotlib.pyplot as plt

        lorenz_statistics = {
            "contribution_mass": lambda layer: layer["contribution_mass"].numpy(),
            "activation_frequency_p040": lambda layer: layer["activation_frequency"]["p040"].numpy(),
            "contribution_frequency_p040": lambda layer: layer["contribution_frequency"]["p040"].numpy(),
        }
        for expert in ("video", "action"):
            for statistic, extractor in lorenz_statistics.items():
                layer_values = [
                    extractor(layer)
                    for layer in merged["layers"].values()
                    if layer["expert"] == expert
                ]
                if not layer_values:
                    continue
                curves = [lorenz_curve(values)[1] for values in layer_values]
                population = lorenz_curve(layer_values[0])[0]
                mean_curve = np.mean(np.stack(curves), axis=0)
                fig, ax = plt.subplots(figsize=(5.5, 5))
                ax.plot(population, mean_curve, label=f"{expert} mean")
                ax.plot([0, 1], [0, 1], "--", color="gray", label="equality")
                ax.set(
                    xlabel="Neuron population",
                    ylabel=statistic.replace("_", " "),
                    title=f"{expert} {statistic} Lorenz curve",
                )
                ax.legend()
                fig.tight_layout()
                fig.savefig(figures_dir / f"{expert}_{statistic}_lorenz.png", dpi=180)
                plt.close(fig)

        summary_coverage = (
            coverage_df.groupby(["expert", "method", "ratio"], as_index=False)["coverage"]
            .median()
        )
        for expert in ("video", "action"):
            fig, ax = plt.subplots(figsize=(7, 4.5))
            subset = summary_coverage[summary_coverage["expert"] == expert]
            for method, frame in subset.groupby("method"):
                if method.startswith("random_s") and method != "random_s0":
                    continue
                ax.plot(frame["ratio"], frame["coverage"], marker="o", label=method)
            ax.set(xlabel="Static neuron ratio", ylabel="Contribution coverage", title=f"{expert} static coverage")
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(figures_dir / f"{expert}_coverage.png", dpi=180)
            plt.close(fig)
    except ImportError:
        print("matplotlib unavailable; CSV summaries were still generated.")

    summary = {
        "num_queries": len(merged["queries"]),
        "num_layers": len(merged["layers"]),
        "ratios": RATIOS,
        "spearman": "omitted_by_design_no_calibration_test_split",
        "gini_median": (
            gini_df.groupby(["expert", "statistic"], as_index=False)["gini"]
            .median()
            .to_dict(orient="records")
        ),
        "coverage_median": (
            coverage_df.groupby(["expert", "method", "ratio"], as_index=False)["coverage"]
            .median()
            .to_dict(orient="records")
        ),
        "jaccard_mean": (
            jaccard_df.groupby(["axis", "ratio"], as_index=False)["mean"]
            .mean()
            .to_dict(orient="records")
            if not jaccard_df.empty else []
        ),
        "union_median": (
            union_df.groupby(["expert", "scope", "ratio"], as_index=False)["union_ratio"]
            .median()
            .to_dict(orient="records")
            if not union_df.empty else []
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=lambda value: str(value)),
        encoding="utf-8",
    )
    print(f"Wrote summary to {output_dir}")


_DYNAMIC_METRIC_SUM_KEYS = (
    "coverage_sum",
    "error_sum",
    "chunk_union_sum",
    "position_jaccard_sum",
    "adjacent_step_jaccard_sum",
)
_DYNAMIC_METRIC_COUNT_KEYS = (
    "samples",
    "chunk_union_count",
    "position_jaccard_count",
    "adjacent_step_jaccard_count",
)


def _merge_dynamic_metric(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key in _DYNAMIC_METRIC_SUM_KEYS:
        target[key] = float(target.get(key, 0.0)) + float(source.get(key, 0.0))
    for key in _DYNAMIC_METRIC_COUNT_KEYS:
        target[key] = int(target.get(key, 0)) + int(source.get(key, 0))
    for key in ("coverage_histogram", "error_histogram"):
        values = np.asarray(source[key], dtype=np.int64)
        if key not in target:
            target[key] = values.copy()
        else:
            target[key] += values


def merge_dynamic_stats(paths: Iterable[Path]) -> dict[str, Any]:
    payloads = [
        torch.load(path, map_location="cpu", weights_only=False)
        for path in paths
    ]
    if not payloads:
        raise ValueError("No dynamic-oracle stats payloads.")
    schemas = {payload.get("schema") for payload in payloads}
    methods = {payload.get("method") for payload in payloads}
    ratios = {tuple(payload.get("ratios", ())) for payload in payloads}
    if schemas != {"fastwam_dynamic_oracle_v1"}:
        raise ValueError(f"Unexpected dynamic schemas: {schemas}")
    if len(methods) != 1 or len(ratios) != 1:
        raise ValueError("All dynamic shards must use one method and ratio grid.")
    merged_layers: dict[str, Any] = {}
    for payload in payloads:
        for layer_name, layer in payload["layers"].items():
            target = merged_layers.get(layer_name)
            if target is None:
                target = {
                    "expert": layer["expert"],
                    "layer_idx": int(layer["layer_idx"]),
                    "width": int(layer["width"]),
                    "event_count": 0,
                    "contribution_mass": torch.zeros_like(
                        layer["contribution_mass"], dtype=torch.float32
                    ),
                    "selection_frequency": {
                        key: torch.zeros_like(value, dtype=torch.float32)
                        for key, value in layer["selection_frequency"].items()
                    },
                    "metrics": {key: {} for key in layer["metrics"]},
                }
                merged_layers[layer_name] = target
            target["event_count"] += int(layer["event_count"])
            target["contribution_mass"].add_(
                layer["contribution_mass"].float()
            )
            for key, value in layer["selection_frequency"].items():
                target["selection_frequency"][key].add_(value.float())
            for key, values in layer["metrics"].items():
                _merge_dynamic_metric(target["metrics"][key], values)
    return {
        "schema": "fastwam_dynamic_oracle_v1",
        "method": next(iter(methods)),
        "ratios": next(iter(ratios)),
        "error_histogram_edges": np.asarray(
            payloads[0]["error_histogram_edges"], dtype=np.float64
        ),
        "coverage_histogram_edges": np.asarray(
            payloads[0]["coverage_histogram_edges"], dtype=np.float64
        ),
        "layers": merged_layers,
        "queries": [
            query for payload in payloads for query in payload.get("queries", [])
        ],
        "manifests": [payload.get("manifest", {}) for payload in payloads],
    }


def _histogram_quantile_local(
    counts: np.ndarray,
    edges: np.ndarray,
    quantile: float,
) -> float:
    total = int(np.asarray(counts).sum())
    if total <= 0:
        return float("nan")
    index = int(np.searchsorted(
        np.cumsum(counts),
        max(1, math.ceil(float(quantile) * total)),
        side="left",
    ))
    return float(edges[min(index + 1, len(edges) - 2)])


def _dynamic_metric_row(
    metrics: dict[str, Any],
    *,
    error_edges: np.ndarray,
    coverage_edges: np.ndarray,
) -> dict[str, float | int]:
    samples = max(int(metrics["samples"]), 1)
    return {
        "samples": int(metrics["samples"]),
        "coverage_mean": float(metrics["coverage_sum"]) / samples,
        "coverage_p10": _histogram_quantile_local(
            metrics["coverage_histogram"], coverage_edges, 0.10
        ),
        "coverage_p50": _histogram_quantile_local(
            metrics["coverage_histogram"], coverage_edges, 0.50
        ),
        "error_mean": float(metrics["error_sum"]) / samples,
        "error_p50": _histogram_quantile_local(
            metrics["error_histogram"], error_edges, 0.50
        ),
        "error_p90": _histogram_quantile_local(
            metrics["error_histogram"], error_edges, 0.90
        ),
        "error_p95": _histogram_quantile_local(
            metrics["error_histogram"], error_edges, 0.95
        ),
        "chunk_union_mean": float(metrics["chunk_union_sum"]) / max(
            int(metrics["chunk_union_count"]), 1
        ),
        "position_jaccard_mean": float(metrics["position_jaccard_sum"]) / max(
            int(metrics["position_jaccard_count"]), 1
        ),
        "adjacent_step_jaccard_mean": float(
            metrics["adjacent_step_jaccard_sum"]
        ) / max(int(metrics["adjacent_step_jaccard_count"]), 1),
    }


def _smallest_ratio(
    rows: pd.DataFrame,
    *,
    column: str,
    threshold: float,
    comparison: str,
) -> float:
    ordered = rows.sort_values("ratio")
    if comparison == "le":
        valid = ordered[ordered[column] <= threshold]
    elif comparison == "ge":
        valid = ordered[ordered[column] >= threshold]
    else:
        raise ValueError(comparison)
    return float(valid.iloc[0]["ratio"]) if not valid.empty else 1.0


def _dynamic_bootstrap(query_frame: pd.DataFrame) -> pd.DataFrame:
    if query_frame.empty:
        return pd.DataFrame()
    episode_frame = (
        query_frame.groupby(
            ["task", "demo_id", "ratio"], as_index=False
        )[["coverage_mean", "error_p95", "full_inference_union"]]
        .mean()
    )
    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []
    tasks = sorted(episode_frame["task"].unique())
    for ratio, ratio_frame in episode_frame.groupby("ratio"):
        samples = {
            column: [] for column in (
                "coverage_mean", "error_p95", "full_inference_union"
            )
        }
        by_task = {
            task: ratio_frame[ratio_frame["task"] == task]
            for task in tasks
        }
        for _ in range(1000):
            selected_tasks = rng.choice(tasks, size=len(tasks), replace=True)
            selected: list[pd.DataFrame] = []
            for task in selected_tasks:
                task_frame = by_task[str(task)]
                indices = rng.integers(0, len(task_frame), size=len(task_frame))
                selected.append(task_frame.iloc[indices])
            bootstrap = pd.concat(selected, ignore_index=True)
            for column in samples:
                samples[column].append(float(bootstrap[column].mean()))
        for column, values in samples.items():
            rows.append({
                "ratio": float(ratio),
                "metric": column,
                "mean": float(np.mean(values)),
                "ci95_low": float(np.quantile(values, 0.025)),
                "ci95_high": float(np.quantile(values, 0.975)),
                "replicates": 1000,
            })
    return pd.DataFrame(rows)


def run_dynamic_summarize(args: argparse.Namespace) -> None:
    merged = merge_dynamic_stats(args.stats)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    error_edges = merged["error_histogram_edges"]
    coverage_edges = merged["coverage_histogram_edges"]
    layer_rows: list[dict[str, Any]] = []
    gini_rows: list[dict[str, Any]] = []
    lorenz_rows: list[dict[str, Any]] = []
    global_metrics = {
        ratio_key(ratio): {} for ratio in merged["ratios"]
    }
    sample_population = np.linspace(0.0, 1.0, 101)
    for layer_name, layer in merged["layers"].items():
        mass = layer["contribution_mass"].numpy()
        gini_rows.append({
            "layer": layer_name,
            "ratio": np.nan,
            "statistic": "contribution_mass",
            "gini": gini_coefficient(mass),
        })
        population, cumulative = lorenz_curve(mass)
        for x, y in zip(
            sample_population,
            np.interp(sample_population, population, cumulative),
        ):
            lorenz_rows.append({
                "layer": layer_name,
                "ratio": np.nan,
                "statistic": "contribution_mass",
                "population": float(x),
                "cumulative_mass": float(y),
            })
        for ratio in merged["ratios"]:
            key = ratio_key(ratio)
            metrics = layer["metrics"][key]
            layer_rows.append({
                "layer": layer_name,
                "layer_idx": layer["layer_idx"],
                "ratio": float(ratio),
                **_dynamic_metric_row(
                    metrics,
                    error_edges=error_edges,
                    coverage_edges=coverage_edges,
                ),
            })
            _merge_dynamic_metric(global_metrics[key], metrics)
            gini_rows.append({
                "layer": layer_name,
                "ratio": float(ratio),
                "statistic": "selection_frequency",
                "gini": gini_coefficient(
                    layer["selection_frequency"][key].numpy()
                ),
            })
            frequency = layer["selection_frequency"][key].numpy()
            population, cumulative = lorenz_curve(frequency)
            for x, y in zip(
                sample_population,
                np.interp(sample_population, population, cumulative),
            ):
                lorenz_rows.append({
                    "layer": layer_name,
                    "ratio": float(ratio),
                    "statistic": "selection_frequency",
                    "population": float(x),
                    "cumulative_mass": float(y),
                })
    layer_frame = pd.DataFrame(layer_rows)
    global_frame = pd.DataFrame([
        {
            "method": merged["method"],
            "ratio": float(ratio),
            **_dynamic_metric_row(
                global_metrics[ratio_key(ratio)],
                error_edges=error_edges,
                coverage_edges=coverage_edges,
            ),
        }
        for ratio in merged["ratios"]
    ])
    query_rows: list[dict[str, Any]] = []
    for query in merged["queries"]:
        metadata = query["metadata"]
        for row in query["rows"]:
            query_rows.append({
                "query_id": metadata["query_id"],
                "task": metadata["task"],
                "demo_id": metadata["demo_id"],
                "frame_index": metadata["frame_index"],
                "phase_fraction": metadata["phase_fraction"],
                **row,
            })
    query_frame = pd.DataFrame(query_rows)
    bootstrap_frame = _dynamic_bootstrap(query_frame)
    layer_frame.to_csv(output_dir / "layer_metrics.csv", index=False)
    global_frame.to_csv(output_dir / "global_metrics.csv", index=False)
    query_frame.to_csv(output_dir / "query_metrics.csv", index=False)
    pd.DataFrame(gini_rows).to_csv(output_dir / "gini.csv", index=False)
    pd.DataFrame(lorenz_rows).to_csv(output_dir / "lorenz.csv", index=False)
    bootstrap_frame.to_csv(output_dir / "bootstrap_ci.csv", index=False)

    layer_ratio_payloads: dict[str, dict[str, Any]] = {}
    for name, threshold in (("1pct", 0.01), ("5pct", 0.05)):
        ratios = {
            layer: _smallest_ratio(
                frame, column="error_p95", threshold=threshold, comparison="le"
            )
            for layer, frame in layer_frame.groupby("layer")
        }
        payload = {
            "schema": "fastwam_dynamic_layer_ratios_v1",
            "method": merged["method"],
            "criterion": f"per_layer_p95_ffn_error_le_{threshold}",
            "ratios": ratios,
            "effective_ratio": float(np.mean(list(ratios.values()))),
        }
        layer_ratio_payloads[name] = payload
        (output_dir / f"layer_ratios_{name}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    summary = {
        "schema": "fastwam_dynamic_oracle_summary_v1",
        "method": merged["method"],
        "num_queries": len(merged["queries"]),
        "num_layers": len(merged["layers"]),
        "ratios": list(merged["ratios"]),
        "selector": "dense_current_state_dynamic_oracle",
        "uniform_ratio_coverage_70pct": _smallest_ratio(
            global_frame,
            column="coverage_mean",
            threshold=0.70,
            comparison="ge",
        ),
        "uniform_ratio_ffn_error_5pct": _smallest_ratio(
            global_frame,
            column="error_p95",
            threshold=0.05,
            comparison="le",
        ),
        "uniform_ratio_ffn_error_1pct": _smallest_ratio(
            global_frame,
            column="error_p95",
            threshold=0.01,
            comparison="le",
        ),
        "layer_adaptive_5pct": layer_ratio_payloads["5pct"],
        "layer_adaptive_1pct": layer_ratio_payloads["1pct"],
        "manifests": merged["manifests"],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Wrote dynamic-oracle summary to {output_dir}")


def _balanced_fidelity_queries(
    queries: list[QuerySpec],
    queries_per_task: int,
) -> list[QuerySpec]:
    selected: list[QuerySpec] = []
    tasks = sorted({query.task for query in queries})
    for task in tasks:
        task_queries = [query for query in queries if query.task == task]
        demos = sorted({query.demo_id for query in task_queries}, key=_demo_sort_key)
        keep = set(demos[:queries_per_task])
        selected.extend(query for query in task_queries if query.demo_id in keep)
    return selected


def _ranking_mapping(payload: dict[str, Any], method: str, ratio: float) -> dict[tuple[str, int], torch.Tensor]:
    key = ratio_key(ratio)
    output: dict[tuple[str, int], torch.Tensor] = {}
    for layer_name, methods in payload["rankings"].items():
        expert, layer_text = layer_name.split(".")
        output[(expert, int(layer_text))] = methods[method][key]
    return output


def _shard_queries(
    queries: list[QuerySpec],
    *,
    shard_index: int,
    num_shards: int,
) -> list[QuerySpec]:
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError("Invalid shard configuration.")
    return [
        query for index, query in enumerate(queries)
        if index % num_shards == shard_index
    ]


def _full_ranking_mapping(
    payload: dict[str, Any],
    methods: Iterable[str],
) -> dict[str, dict[tuple[str, int], torch.Tensor]]:
    return {
        method: _ranking_mapping(payload, method, RATIOS[-1])
        for method in methods
    }


def _action_metrics(candidate: np.ndarray, baseline: np.ndarray) -> dict[str, float]:
    candidate_cont = candidate[:, :6].reshape(-1)
    baseline_cont = baseline[:, :6].reshape(-1)
    denominator = float(np.linalg.norm(candidate_cont) * np.linalg.norm(baseline_cont))
    cosine = float(np.dot(candidate_cont, baseline_cont) / max(denominator, 1e-12))
    mae = float(np.mean(np.abs(candidate_cont - baseline_cont)))
    candidate_gripper = binarize_gripper(candidate[:, 6])
    baseline_gripper = binarize_gripper(baseline[:, 6])
    return {
        "action_cosine": cosine,
        "action_mae": mae,
        "gripper_agreement": float(np.mean(candidate_gripper == baseline_gripper)),
        "first_gripper_agreement": float(candidate_gripper[0] == baseline_gripper[0]),
    }


def _fidelity_summary(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(["method", "mode", "target_experts", "ratio"])
        .agg(
            action_cosine_mean=("action_cosine", "mean"),
            action_cosine_p10=("action_cosine", lambda values: values.quantile(0.1)),
            action_mae_mean=("action_mae", "mean"),
            gripper_agreement_mean=("gripper_agreement", "mean"),
            first_gripper_agreement_mean=(
                "first_gripper_agreement", "mean"
            ),
            queries=("query_id", "nunique"),
        )
        .reset_index()
    )


def run_fidelity(args: argparse.Namespace) -> None:
    ranking_payload = torch.load(args.rankings, map_location="cpu", weights_only=False)
    queries = _balanced_fidelity_queries(
        enumerate_queries(args.dataset_root.resolve()),
        args.queries_per_task,
    )
    queries = _shard_queries(
        queries,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    if args.max_queries > 0:
        queries = queries[: args.max_queries]
    adapter = build_adapter(args.checkpoint, args.dataset_stats, args.device)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for query_index, spec in enumerate(queries, start=1):
            adapter.set_ffn_observer(None)
            baseline = infer_action(
                adapter,
                spec,
                num_inference_steps=args.num_inference_steps,
                base_seed=42,
            )
            for method in args.methods:
                for ratio in RATIOS:
                    ranking = _ranking_mapping(ranking_payload, method, ratio)
                    controller = FFNInterventionController(
                        ranking,
                        ratio=ratio,
                        mode="hot_only",
                        target_experts=("video", "action"),
                    )
                    adapter.set_ffn_observer(controller)
                    candidate = infer_action(
                        adapter,
                        spec,
                        num_inference_steps=args.num_inference_steps,
                        base_seed=42,
                    )
                    rows.append({
                        "query_id": spec.query_id,
                        "task": spec.task,
                        "method": method,
                        "mode": "hot_only",
                        "target_experts": "video+action",
                        "ratio": ratio,
                        **_action_metrics(candidate, baseline),
                    })
            for ratio in RATIOS:
                ranking = _ranking_mapping(ranking_payload, "contribution_mass", ratio)
                for target_experts in (("video",), ("action",)):
                    controller = FFNInterventionController(
                        ranking,
                        ratio=ratio,
                        mode="hot_only",
                        target_experts=target_experts,
                    )
                    adapter.set_ffn_observer(controller)
                    candidate = infer_action(
                        adapter,
                        spec,
                        num_inference_steps=args.num_inference_steps,
                        base_seed=42,
                    )
                    rows.append({
                        "query_id": spec.query_id,
                        "task": spec.task,
                        "method": "contribution_mass",
                        "mode": "hot_only",
                        "target_experts": "+".join(target_experts),
                        "ratio": ratio,
                        **_action_metrics(candidate, baseline),
                    })
                controller = FFNInterventionController(
                    ranking,
                    ratio=ratio,
                    mode="hot_plus_exact_cold",
                    target_experts=("video", "action"),
                )
                adapter.set_ffn_observer(controller)
                candidate = infer_action(
                    adapter,
                    spec,
                    num_inference_steps=args.num_inference_steps,
                    base_seed=42,
                )
                rows.append({
                    "query_id": spec.query_id,
                    "task": spec.task,
                    "method": "contribution_mass",
                    "mode": "hot_plus_exact_cold",
                    "target_experts": "video+action",
                    "ratio": ratio,
                    **_action_metrics(candidate, baseline),
                })
            print(
                f"[{query_index}/{len(queries)}] fidelity {spec.query_id} "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
    finally:
        adapter.set_ffn_observer(None)
        adapter.close()

    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    summary = _fidelity_summary(frame)
    summary.to_csv(args.output.with_name(f"{args.output.stem}_summary.csv"), index=False)
    print(f"Wrote fidelity results to {args.output}")


def _load_dynamic_layer_ratios(
    path: Path,
) -> tuple[str, str, dict[tuple[str, int], float], float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "fastwam_dynamic_layer_ratios_v1":
        raise ValueError(f"Unexpected layer-ratio schema in {path}")
    ratios: dict[tuple[str, int], float] = {}
    for layer_name, value in payload["ratios"].items():
        expert, layer_text = layer_name.split(".")
        ratios[(expert, int(layer_text))] = float(value)
    return (
        str(payload["method"]),
        path.stem,
        ratios,
        float(payload.get("effective_ratio", np.mean(list(ratios.values())))),
    )


def _dynamic_fidelity_summary(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(["method", "ratio_config", "ratio"])
        .agg(
            action_cosine_mean=("action_cosine", "mean"),
            action_cosine_p10=("action_cosine", lambda values: values.quantile(0.1)),
            action_mae_mean=("action_mae", "mean"),
            gripper_agreement_mean=("gripper_agreement", "mean"),
            first_gripper_agreement_mean=(
                "first_gripper_agreement", "mean"
            ),
            queries=("query_id", "nunique"),
        )
        .reset_index()
    )


def _dynamic_fidelity_bootstrap(frame: pd.DataFrame) -> pd.DataFrame:
    episode_frame = (
        frame.groupby(
            [
                "method",
                "ratio_config",
                "ratio",
                "task",
                "demo_id",
            ],
            as_index=False,
        )[[
            "action_cosine",
            "action_mae",
            "gripper_agreement",
            "first_gripper_agreement",
        ]]
        .mean()
    )
    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []
    for keys, variant in episode_frame.groupby(
        ["method", "ratio_config", "ratio"]
    ):
        method, ratio_config, ratio = keys
        tasks = sorted(variant["task"].unique())
        by_task = {
            task: variant[variant["task"] == task] for task in tasks
        }
        samples = {
            column: [] for column in (
                "action_cosine",
                "action_mae",
                "gripper_agreement",
                "first_gripper_agreement",
            )
        }
        for _ in range(1000):
            selected_tasks = rng.choice(tasks, size=len(tasks), replace=True)
            selected: list[pd.DataFrame] = []
            for task in selected_tasks:
                task_frame = by_task[str(task)]
                indices = rng.integers(0, len(task_frame), size=len(task_frame))
                selected.append(task_frame.iloc[indices])
            bootstrap = pd.concat(selected, ignore_index=True)
            for column in samples:
                samples[column].append(float(bootstrap[column].mean()))
        for column, values in samples.items():
            rows.append({
                "method": method,
                "ratio_config": ratio_config,
                "ratio": float(ratio),
                "metric": column,
                "mean": float(np.mean(values)),
                "ci95_low": float(np.quantile(values, 0.025)),
                "ci95_high": float(np.quantile(values, 0.975)),
                "replicates": 1000,
            })
    return pd.DataFrame(rows)


def _write_dynamic_fidelity_outputs(frame: pd.DataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    summary = _dynamic_fidelity_summary(frame)
    summary_path = output.with_name(f"{output.stem}_summary.csv")
    summary.to_csv(summary_path, index=False)
    bootstrap = _dynamic_fidelity_bootstrap(frame)
    bootstrap.to_csv(
        output.with_name(f"{output.stem}_bootstrap.csv"),
        index=False,
    )
    lower = bootstrap.pivot_table(
        index=["method", "ratio_config", "ratio"],
        columns="metric",
        values="ci95_low",
    ).reset_index()
    contribution = lower[
        (lower["method"] == "contribution")
        & lower["ratio_config"].str.startswith("p")
        & (lower["action_cosine"] >= 0.999)
        & (lower["gripper_agreement"] >= 0.99)
    ].sort_values("ratio")
    action_ratio = (
        float(contribution.iloc[0]["ratio"])
        if not contribution.empty else 1.0
    )
    report = {
        "schema": "fastwam_dynamic_fidelity_summary_v1",
        "queries": int(frame["query_id"].nunique()),
        "uniform_contribution_action_ratio": action_ratio,
        "action_criterion": {
            "action_cosine_ci95_low": 0.999,
            "gripper_agreement_ci95_low": 0.99,
        },
        "selector": "dense_current_state_dynamic_oracle",
        "target_experts": ["action"],
    }
    output.with_name(f"{output.stem}_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


def run_dynamic_fidelity(args: argparse.Namespace) -> None:
    queries = _balanced_fidelity_queries(
        enumerate_queries(
            args.dataset_root.resolve(),
            frame_fractions=DYNAMIC_FRAME_FRACTIONS,
        ),
        args.queries_per_task,
    )
    queries = _shard_queries(
        queries,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    if args.max_queries > 0:
        queries = queries[: args.max_queries]
    adapter = build_adapter(args.checkpoint, args.dataset_stats, args.device)
    weight_orders = _weight_norm_orders(adapter.model)
    variants: list[
        tuple[
            str,
            str,
            float | dict[tuple[str, int], float],
            float,
            int,
        ]
    ] = []
    for method in args.methods:
        seeds = range(args.random_seeds) if method == "random" else range(1)
        for seed_index in seeds:
            display_method = (
                f"random_s{seed_index}" if method == "random" else method
            )
            for ratio in args.ratios:
                if method == "random" and float(ratio) == 1.0 and seed_index > 0:
                    continue
                variants.append((
                    display_method,
                    ratio_key(float(ratio)),
                    float(ratio),
                    float(ratio),
                    args.seed + seed_index,
                ))
    for path in args.layer_ratios:
        method, name, ratios, effective_ratio = _load_dynamic_layer_ratios(path)
        variants.append((method, name, ratios, effective_ratio, args.seed))

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for query_index, spec in enumerate(queries, start=1):
            adapter.set_ffn_observer(None)
            baseline = infer_action(
                adapter,
                spec,
                num_inference_steps=args.num_inference_steps,
                base_seed=args.seed,
            )
            for display_method, config_name, ratio, effective_ratio, seed in variants:
                base_method = (
                    "random" if display_method.startswith("random_s") else display_method
                )
                controller = DynamicFFNOracleController(
                    method=base_method,
                    ratio=ratio,
                    weight_norm_orders=weight_orders,
                    random_seed=seed,
                    target_experts=("action",),
                )
                controller.begin_query(spec.query_id)
                adapter.set_ffn_observer(controller)
                candidate = infer_action(
                    adapter,
                    spec,
                    num_inference_steps=args.num_inference_steps,
                    base_seed=args.seed,
                )
                rows.append({
                    "query_id": spec.query_id,
                    "task": spec.task,
                    "demo_id": spec.demo_id,
                    "frame_index": spec.frame_index,
                    "method": display_method,
                    "mode": "dynamic_hot_only",
                    "target_experts": "action",
                    "ratio_config": config_name,
                    "ratio": effective_ratio,
                    **_action_metrics(candidate, baseline),
                })
            print(
                f"[{query_index}/{len(queries)}] dynamic fidelity "
                f"{spec.query_id} elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
    finally:
        adapter.set_ffn_observer(None)
        adapter.close()

    frame = pd.DataFrame(rows)
    _write_dynamic_fidelity_outputs(frame, args.output)
    print(f"Wrote dynamic fidelity results to {args.output}")


def run_dynamic_fidelity_aggregate(args: argparse.Namespace) -> None:
    frame = pd.concat(
        [pd.read_csv(path) for path in args.inputs],
        ignore_index=True,
    )
    _write_dynamic_fidelity_outputs(frame, args.output)
    print(
        f"Aggregated {frame['query_id'].nunique()} dynamic fidelity queries "
        f"to {args.output}"
    )


def run_fidelity_aggregate(args: argparse.Namespace) -> None:
    frame = pd.concat([pd.read_csv(path) for path in args.inputs], ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    _fidelity_summary(frame).to_csv(
        args.output.with_name(f"{args.output.stem}_summary.csv"), index=False
    )
    print(
        f"Aggregated {frame['query_id'].nunique()} fidelity queries to {args.output}"
    )


def run_ffn_error(args: argparse.Namespace) -> None:
    ranking_payload = torch.load(args.rankings, map_location="cpu", weights_only=False)
    queries = _balanced_fidelity_queries(
        enumerate_queries(args.dataset_root.resolve()),
        args.queries_per_task,
    )
    queries = _shard_queries(
        queries,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    if args.max_queries > 0:
        queries = queries[: args.max_queries]
    observer = FFNRelativeErrorObserver(
        _full_ranking_mapping(ranking_payload, args.methods)
    )
    adapter = build_adapter(args.checkpoint, args.dataset_stats, args.device)
    adapter.set_ffn_observer(observer)
    started = time.perf_counter()
    try:
        for query_index, spec in enumerate(queries, start=1):
            infer_action(
                adapter,
                spec,
                num_inference_steps=args.num_inference_steps,
                base_seed=42,
            )
            print(
                f"[{query_index}/{len(queries)}] FFN error {spec.query_id} "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
    finally:
        adapter.set_ffn_observer(None)
        adapter.close()

    frame = pd.DataFrame(observer.summary_rows())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    summary = (
        frame.groupby(["expert", "method"])
        .agg(
            required_1pct_median=("required_1pct_median", "median"),
            required_1pct_p90=("required_1pct_p90", "median"),
            required_5pct_median=("required_5pct_median", "median"),
            required_5pct_p90=("required_5pct_p90", "median"),
            mean_error_p010=("mean_error_p010", "mean"),
            mean_error_p020=("mean_error_p020", "mean"),
            mean_error_p030=("mean_error_p030", "mean"),
            mean_error_p040=("mean_error_p040", "mean"),
            layers=("layer", "nunique"),
            token_samples=("samples", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(args.output.with_name(f"{args.output.stem}_summary.csv"), index=False)
    try:
        import matplotlib.pyplot as plt

        error_columns = [f"mean_error_p{percent:03d}" for percent in range(1, 101)]
        for expert in ("video", "action"):
            fig, ax = plt.subplots(figsize=(7, 4.5))
            subset = frame[frame["expert"] == expert]
            for method, method_frame in subset.groupby("method"):
                curve = method_frame[error_columns].mean(axis=0).to_numpy()
                ax.plot(range(1, 101), curve, label=method)
            ax.axhline(0.01, linestyle="--", color="gray", linewidth=1)
            ax.axhline(0.05, linestyle=":", color="gray", linewidth=1)
            ax.set(
                xlabel="Static neuron ratio (%)",
                ylabel="FFN residual relative error",
                title=f"{expert} exact FFN truncation error",
                yscale="log",
            )
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(
                args.output.with_name(f"{args.output.stem}_{expert}_curve.png"),
                dpi=180,
            )
            plt.close(fig)
    except ImportError:
        pass
    print(f"Wrote exact FFN relative-error results to {args.output}")


def main() -> None:
    args = _parse_args()
    if args.phase == "observe":
        run_observe(args)
    elif args.phase == "summarize":
        run_summarize(args)
    elif args.phase == "fidelity":
        run_fidelity(args)
    elif args.phase == "ffn-error":
        run_ffn_error(args)
    elif args.phase == "dynamic-observe":
        run_dynamic_observe(args)
    elif args.phase == "dynamic-summarize":
        run_dynamic_summarize(args)
    elif args.phase == "dynamic-fidelity":
        run_dynamic_fidelity(args)
    elif args.phase == "dynamic-fidelity-aggregate":
        run_dynamic_fidelity_aggregate(args)
    elif args.phase == "fidelity-aggregate":
        run_fidelity_aggregate(args)
    else:
        raise AssertionError(args.phase)


if __name__ == "__main__":
    main()
