#!/usr/bin/env python3
"""Dynamic neuron-block FFN v2 capture, construction, and fidelity CLI."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for candidate in (PROJECT_ROOT, SRC_ROOT, Path(__file__).resolve().parent):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import analyze_fastwam_ffn as base
import analyze_fastwam_whole_ffn as whole
from qi.analysis.dynamic_ffn_v2 import (
    DynamicFFNSignatureController,
    PERMUTATION_METHODS,
    build_block_artifact,
    load_block_assignments,
)
from qi.analysis.ffn_granularity import (
    GranularityFrontierConfig,
    GranularityFrontierObserver,
)
from qi.analysis.whole_ffn_sparsity import (
    WHOLE_FFN_ORACLE_METHODS,
    WholeFFNOracleController,
    WholeFFNSelectionConfig,
)


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    whole._add_model_args(parser)
    parser.add_argument(
        "--inference-mode", choices=("action", "joint"), default="action"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="phase", required=True)

    capture = sub.add_parser("capture")
    _add_model_args(capture)
    capture.add_argument(
        "--target-experts",
        nargs="+",
        choices=("action", "video"),
        default=("action",),
    )
    capture.add_argument("--action-token-group", type=int, default=32)
    capture.add_argument("--video-token-group", type=int, default=128)
    capture.add_argument("--signature-dim", type=int, default=16)
    capture.add_argument("--output-sketch-dim", type=int, default=16)
    capture.add_argument("--max-groups-per-layer", type=int, default=256)
    capture.add_argument("--top-ratio", type=float, default=0.8)
    capture.add_argument("--output", type=Path, required=True)

    build = sub.add_parser("build-blocks")
    build.add_argument("--signatures", type=Path, required=True)
    build.add_argument("--block-sizes", type=int, nargs="+", default=(16, 32))
    build.add_argument(
        "--methods",
        nargs="+",
        choices=PERMUTATION_METHODS,
        default=PERMUTATION_METHODS,
    )
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--output", type=Path, required=True)

    fidelity = sub.add_parser("fidelity")
    _add_model_args(fidelity)
    fidelity.add_argument("--block-artifact", type=Path, required=True)
    fidelity.add_argument(
        "--target-expert", choices=("action", "video"), default="action"
    )
    fidelity.add_argument(
        "--method",
        choices=tuple(sorted(WHOLE_FFN_ORACLE_METHODS)),
        default="signed_marginal",
    )
    fidelity.add_argument(
        "--permutations",
        nargs="+",
        choices=PERMUTATION_METHODS,
        default=("original", "cancellation"),
    )
    fidelity.add_argument("--block-sizes", type=int, nargs="+", default=(16,))
    fidelity.add_argument(
        "--ratios", type=float, nargs="+", default=(0.7, 0.8, 0.9)
    )
    fidelity.add_argument("--token-group-size", type=int, default=32)
    fidelity.add_argument("--greedy-batch-ratio", type=float, default=0.01)
    fidelity.add_argument("--swap-refinement-steps", type=int, default=32)
    fidelity.add_argument(
        "--exclude-fidelity-csvs", type=Path, nargs="*", default=()
    )

    frontier = sub.add_parser("frontier")
    _add_model_args(frontier)
    frontier.add_argument(
        "--block-sizes", type=int, nargs="+", default=(1, 2, 4, 8, 16)
    )
    frontier.add_argument(
        "--ratios", type=float, nargs="+", default=(0.75, 0.80, 0.85, 0.90)
    )
    frontier.add_argument(
        "--sample-layers", type=int, nargs="+", default=(0, 7, 14, 21, 29)
    )
    frontier.add_argument(
        "--sample-steps", type=int, nargs="+", default=(0, 4, 9)
    )
    frontier.add_argument("--greedy-batch-ratio", type=float, default=0.01)
    frontier.add_argument("--swap-refinement-steps", type=int, default=0)
    frontier.add_argument("--physical-tile-size", type=int, default=16)
    frontier.add_argument("--exclude-fidelity-csvs", type=Path, nargs="*", default=())
    frontier.add_argument("--output", type=Path, required=True)
    frontier.add_argument("--stats-output", type=Path)
    fidelity.add_argument("--output", type=Path, required=True)
    fidelity.add_argument("--stats-output", type=Path)
    return parser.parse_args()


def _joint_infer(adapter, spec: base.QuerySpec, *, steps: int, seed: int):
    frame, state = base.load_query(spec)
    request = base.WAMRequest(
        observation=base.ObservationBundle(
            condition_frame=frame,
            state=state,
            prompt=base.DEFAULT_PROMPT.format(task=spec.instruction),
            source="scripts.analyze_fastwam_dynamic_ffn_v2",
            sequence_id=spec.query_id,
            frame_index=spec.frame_index,
        ),
        mode=base.InferenceMode.JOINT,
        options=base.InferenceOptions(
            action_horizon=32,
            num_video_frames=9,
            num_inference_steps=steps,
            seed=base._stable_seed(seed, spec.query_id),
            rand_device="cpu",
            cuda_graph=False,
            expert_cache=False,
        ),
    )
    artifacts = adapter.infer(request)
    action = next(
        item.payload
        for item in artifacts
        if item.modality is base.ArtifactModality.ACTION
    )
    video = next(
        item.payload
        for item in artifacts
        if item.modality is base.ArtifactModality.VIDEO
    )
    if isinstance(action, torch.Tensor):
        action = action.detach().cpu().numpy()
    video_array = np.stack([np.asarray(frame) for frame in video])
    return np.asarray(action, dtype=np.float32), video_array


def _run_inference(adapter, spec, args):
    if args.inference_mode == "joint":
        return _joint_infer(
            adapter,
            spec,
            steps=args.num_inference_steps,
            seed=args.seed,
        )
    return base.infer_action(
        adapter,
        spec,
        num_inference_steps=args.num_inference_steps,
        base_seed=args.seed,
    )



def _excluded_episodes(paths: tuple[Path, ...] | list[Path]) -> set[tuple[str, str]]:
    episodes: set[tuple[str, str]] = set()
    for path in paths:
        frame = pd.read_csv(path, usecols=["task", "demo_id"])
        episodes.update(
            (str(task), str(demo_id))
            for task, demo_id in frame.drop_duplicates().itertuples(
                index=False, name=None
            )
        )
    return episodes


def _queries(args: argparse.Namespace) -> list[base.QuerySpec]:
    requested = int(args.max_queries)
    shard_index = int(args.shard_index)
    num_shards = int(args.num_shards)
    args.max_queries = 0
    args.shard_index = 0
    args.num_shards = 1
    try:
        values = whole._queries(args)
    finally:
        args.max_queries = requested
        args.shard_index = shard_index
        args.num_shards = num_shards
    excluded = _excluded_episodes(
        list(getattr(args, "exclude_fidelity_csvs", ()))
    )
    if excluded:
        values = [q for q in values if (q.task, q.demo_id) not in excluded]
    args.excluded_episode_count = len(excluded)
    if requested <= 0 or requested >= len(values):
        output = values
    else:
        by_task: dict[str, list[base.QuerySpec]] = {}
        for value in values:
            by_task.setdefault(value.task, []).append(value)
        output = []
        depth = 0
        tasks = sorted(by_task)
        while len(output) < requested:
            added = False
            for task in tasks:
                rows = by_task[task]
                if depth < len(rows):
                    output.append(rows[depth])
                    added = True
                    if len(output) == requested:
                        break
            if not added:
                break
            depth += 1
    return base._shard_queries(
        output, shard_index=shard_index, num_shards=num_shards
    )


def run_capture(args: argparse.Namespace) -> None:
    queries = _queries(args)
    adapter = base.build_adapter(args.checkpoint, args.dataset_stats, args.device)
    controller = DynamicFFNSignatureController(
        target_experts=args.target_experts,
        token_group_sizes={
            "action": args.action_token_group,
            "video": args.video_token_group,
        },
        signature_dim=args.signature_dim,
        output_sketch_dim=args.output_sketch_dim,
        max_groups_per_layer=args.max_groups_per_layer,
        top_ratio=args.top_ratio,
        seed=args.seed,
    )
    adapter.set_ffn_observer(controller)
    started = time.perf_counter()
    try:
        for index, spec in enumerate(queries, start=1):
            controller.begin_query(
                spec.query_id,
                task=spec.task,
                demo_id=spec.demo_id,
                frame_index=spec.frame_index,
                phase_fraction=spec.phase_fraction,
            )
            _run_inference(adapter, spec, args)
            controller.end_query()
            print(
                f"[{index}/{len(queries)}] signature capture "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
    finally:
        adapter.set_ffn_observer(None)
        adapter.close()
    payload = controller.export()
    payload["query_specs"] = [asdict(query) for query in queries]
    payload["manifest"] = {
        "dataset_root": str(args.dataset_root.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset_stats": str(args.dataset_stats.resolve()),
        "split": args.split,
        "inference_mode": args.inference_mode,
        "target_experts": list(args.target_experts),
        "num_inference_steps": args.num_inference_steps,
        "seed": args.seed,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"Saved signatures to {args.output}")


def run_build_blocks(args: argparse.Namespace) -> None:
    signatures = torch.load(
        args.signatures, map_location="cpu", weights_only=False
    )
    artifact = build_block_artifact(
        signatures,
        block_sizes=args.block_sizes,
        methods=args.methods,
        seed=args.seed,
    )
    artifact["source"] = str(args.signatures.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)
    summary = {
        name: {
            size: sorted(methods)
            for size, methods in layer["blocks"].items()
        }
        for name, layer in artifact["layers"].items()
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Saved block artifact to {args.output}")


def _video_metrics(candidate: np.ndarray, baseline: np.ndarray) -> dict[str, float]:
    candidate_f = candidate.astype(np.float32) / 255.0
    baseline_f = baseline.astype(np.float32) / 255.0
    delta = candidate_f - baseline_f
    mse = float(np.mean(delta * delta))
    relative = float(
        np.linalg.norm(delta.reshape(-1))
        / max(np.linalg.norm(baseline_f.reshape(-1)), 1e-12)
    )
    return {
        "video_pixel_mae": float(np.mean(np.abs(delta))),
        "video_pixel_relative_l2": relative,
        "video_psnr": float(-10.0 * math.log10(max(mse, 1e-12))),
    }


def _variant_id(
    permutation: str,
    block_size: int,
    ratio: float,
    group_size: int,
    method: str,
) -> str:
    return (
        f"{method}_{permutation}_g{group_size}_b{block_size}_"
        f"r{int(round(ratio * 100)):02d}"
    )


def _frontier_tables(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = ["method", "block_size", "requested_keep_ratio"]
    summary = frame.groupby(groups).agg(
        logical_keep_ratio_mean=("logical_keep_ratio", "mean"),
        physical_tile_active_ratio_mean=(
            "physical_tile_active_ratio", "mean"
        ),
        call_unique_block_ratio_mean=("call_unique_block_ratio", "mean"),
        call_summed_block_read_ratio_mean=(
            "call_summed_block_read_ratio", "mean"
        ),
        coverage_mean=("coverage_mean", "mean"),
        ffn_relative_error_mean=("ffn_relative_error_mean", "mean"),
        ffn_relative_error_p95=(
            "ffn_relative_error_mean", lambda x: x.quantile(0.95)
        ),
        token_p95_error_mean=("ffn_relative_error_p95", "mean"),
        ffn_output_cosine_mean=("ffn_output_cosine", "mean"),
        events=("query_id", "size"),
        queries=("query_id", "nunique"),
    ).reset_index()
    keys = [
        "query_id", "layer", "denoising_step", "block_size",
        "requested_keep_ratio",
    ]
    pivot = frame.pivot_table(
        index=keys,
        columns="method",
        values="ffn_relative_error_mean",
        aggfunc="first",
    ).reset_index()
    if {"signed_marginal", "residual_drop_greedy"}.issubset(pivot.columns):
        pivot["error_reduction_vs_signed"] = (
            pivot["signed_marginal"] - pivot["residual_drop_greedy"]
        )
        selector = pivot.groupby(
            ["block_size", "requested_keep_ratio"]
        ).agg(
            error_reduction_mean=("error_reduction_vs_signed", "mean"),
            error_reduction_p10=(
                "error_reduction_vs_signed", lambda x: x.quantile(0.1)
            ),
            events=("query_id", "size"),
        ).reset_index()
    else:
        selector = pd.DataFrame()
    return summary, selector


def run_frontier(args: argparse.Namespace) -> None:
    if args.inference_mode != "action":
        raise ValueError("The granularity frontier is action-expert only")
    queries = _queries(args)
    controller = GranularityFrontierObserver(
        GranularityFrontierConfig(
            block_sizes=tuple(args.block_sizes),
            keep_ratios=tuple(args.ratios),
            sample_layers=tuple(args.sample_layers),
            sample_steps=tuple(args.sample_steps),
            greedy_batch_ratio=args.greedy_batch_ratio,
            swap_refinement_steps=args.swap_refinement_steps,
            physical_tile_size=args.physical_tile_size,
        )
    )
    adapter = base.build_adapter(args.checkpoint, args.dataset_stats, args.device)
    adapter.set_ffn_observer(controller)
    started = time.perf_counter()
    try:
        for index, spec in enumerate(queries, start=1):
            controller.begin_query(
                spec.query_id,
                task=spec.task,
                demo_id=spec.demo_id,
                frame_index=spec.frame_index,
                phase_fraction=spec.phase_fraction,
            )
            base.infer_action(
                adapter,
                spec,
                num_inference_steps=args.num_inference_steps,
                base_seed=args.seed,
            )
            controller.end_query()
            print(
                f"[{index}/{len(queries)}] granularity frontier "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
    finally:
        adapter.set_ffn_observer(None)
        adapter.close()

    payload = controller.export()
    payload["manifest"] = {
        "dataset_root": str(args.dataset_root.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset_stats": str(args.dataset_stats.resolve()),
        "split": args.split,
        "num_inference_steps": args.num_inference_steps,
        "seed": args.seed,
        "excluded_episode_count": int(args.excluded_episode_count),
        "elapsed_seconds": time.perf_counter() - started,
    }
    frame = pd.DataFrame(payload["rows"])
    if frame.empty:
        raise RuntimeError("Frontier capture produced no sampled FFN events")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    summary, selector = _frontier_tables(frame)
    summary.to_csv(
        args.output.with_name(f"{args.output.stem}_summary.csv"), index=False
    )
    selector.to_csv(
        args.output.with_name(f"{args.output.stem}_selector_gap.csv"),
        index=False,
    )
    stats_output = args.stats_output or args.output.with_suffix(".pt")
    torch.save(payload, stats_output)
    print(f"Wrote granularity frontier to {args.output}")


def _bootstrap_mean_lower(
    values: pd.Series, *, seed: int, resamples: int = 2000
) -> float:
    array = values.to_numpy(dtype=np.float64)
    if array.size == 0:
        return float("nan")
    if array.size == 1:
        return float(array[0])
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, array.size, size=(resamples, array.size))
    means = array[indices].mean(axis=1)
    return float(np.quantile(means, 0.025))


def run_fidelity(args: argparse.Namespace) -> None:
    queries = _queries(args)
    variants: list[tuple[dict[str, Any], WholeFFNOracleController]] = []
    for permutation in args.permutations:
        for block_size in args.block_sizes:
            assignments = load_block_assignments(
                args.block_artifact,
                method=permutation,
                block_size=block_size,
                target_experts=(args.target_expert,),
            )
            for ratio in args.ratios:
                meta = {
                    "variant": _variant_id(
                        permutation,
                        block_size,
                        ratio,
                        args.token_group_size,
                        args.method,
                    ),
                    "method": args.method,
                    "permutation": permutation,
                    "keep_ratio": float(ratio),
                    "token_group_size": int(args.token_group_size),
                    "neuron_block_size": int(block_size),
                    "target_expert": args.target_expert,
                    "greedy_batch_ratio": float(args.greedy_batch_ratio),
                    "swap_refinement_steps": int(args.swap_refinement_steps),
                }
                variants.append((
                    meta,
                    WholeFFNOracleController(
                        WholeFFNSelectionConfig(
                            method=args.method,
                            keep_ratio=ratio,
                            token_group_size=args.token_group_size,
                            neuron_block_size=block_size,
                            greedy_batch_ratio=args.greedy_batch_ratio,
                            swap_refinement_steps=args.swap_refinement_steps,
                        ),
                        target_experts=(args.target_expert,),
                        preserve_dense=False,
                        collect_metrics=True,
                        block_assignments=assignments,
                    ),
                ))
    adapter = base.build_adapter(args.checkpoint, args.dataset_stats, args.device)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for index, spec in enumerate(queries, start=1):
            adapter.set_ffn_observer(None)
            baseline = _run_inference(adapter, spec, args)
            for meta, controller in variants:
                controller.begin_query(
                    spec.query_id,
                    task=spec.task,
                    demo_id=spec.demo_id,
                    frame_index=spec.frame_index,
                    phase_fraction=spec.phase_fraction,
                )
                adapter.set_ffn_observer(controller)
                candidate = _run_inference(adapter, spec, args)
                union_rows = controller.end_query()
                if args.inference_mode == "joint":
                    candidate_action, candidate_video = candidate
                    baseline_action, baseline_video = baseline
                    metrics = {
                        **base._action_metrics(candidate_action, baseline_action),
                        **_video_metrics(candidate_video, baseline_video),
                    }
                else:
                    metrics = base._action_metrics(candidate, baseline)
                rows.append({
                    "query_id": spec.query_id,
                    "task": spec.task,
                    "demo_id": spec.demo_id,
                    "frame_index": spec.frame_index,
                    **meta,
                    "full_union": float(np.mean([
                        row["full_union"] for row in union_rows
                    ])),
                    **metrics,
                })
            print(
                f"[{index}/{len(queries)}] v2 fidelity "
                f"variants={len(variants)} "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
    finally:
        adapter.set_ffn_observer(None)
        adapter.close()

    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    groups = [
        "variant", "method", "permutation", "keep_ratio",
        "token_group_size", "neuron_block_size", "target_expert",
        "greedy_batch_ratio", "swap_refinement_steps",
    ]
    aggregations: dict[str, tuple[str, Any]] = {
        "action_cosine_mean": ("action_cosine", "mean"),
        "action_cosine_p10": ("action_cosine", lambda x: x.quantile(0.1)),
        "action_mae_mean": ("action_mae", "mean"),
        "gripper_agreement_mean": ("gripper_agreement", "mean"),
        "full_union_mean": ("full_union", "mean"),
        "queries": ("query_id", "nunique"),
    }
    if "video_pixel_mae" in frame:
        aggregations.update({
            "video_pixel_mae_mean": ("video_pixel_mae", "mean"),
            "video_pixel_relative_l2_mean": (
                "video_pixel_relative_l2", "mean"
            ),
            "video_psnr_mean": ("video_psnr", "mean"),
        })
    summary = frame.groupby(groups).agg(**aggregations).reset_index()
    ci_rows: list[dict[str, Any]] = []
    for group_index, (key, values) in enumerate(
        frame.groupby(groups, sort=True)
    ):
        key_values = key if isinstance(key, tuple) else (key,)
        ci_rows.append({
            **dict(zip(groups, key_values)),
            "action_cosine_ci95_low": _bootstrap_mean_lower(
                values["action_cosine"], seed=args.seed + group_index
            ),
            "gripper_agreement_ci95_low": _bootstrap_mean_lower(
                values["gripper_agreement"],
                seed=args.seed + 10000 + group_index,
            ),
        })
    summary = summary.merge(pd.DataFrame(ci_rows), on=groups, how="left")
    summary["passes_action_quality_gate"] = (
        (summary["action_cosine_ci95_low"] >= 0.995)
        & (summary["action_mae_mean"] <= 0.01)
        & (summary["gripper_agreement_ci95_low"] >= 0.98)
    )
    summary["passes_structural_gate"] = (
        summary["neuron_block_size"].isin([4, 8])
        & (summary["keep_ratio"] <= 0.8 + 1e-12)
        & summary["passes_action_quality_gate"]
    )
    summary.to_csv(
        args.output.with_name(f"{args.output.stem}_summary.csv"), index=False
    )
    if args.stats_output is not None:
        stats = {
            meta["variant"]: controller.export()
            for meta, controller in variants
        }
        args.stats_output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(stats, args.stats_output)
    print(f"Wrote fidelity results to {args.output}")


def main() -> None:
    args = _parse_args()
    if args.phase == "capture":
        run_capture(args)
    elif args.phase == "build-blocks":
        run_build_blocks(args)
    elif args.phase == "frontier":
        run_frontier(args)
    elif args.phase == "fidelity":
        run_fidelity(args)
    else:
        raise ValueError(f"Unknown phase {args.phase!r}")


if __name__ == "__main__":
    main()
