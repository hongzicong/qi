#!/usr/bin/env python3
"""Run FastWAM dynamic-hot plus sparse-cold residual oracle experiments."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for candidate in (PROJECT_ROOT, SRC_ROOT, Path(__file__).resolve().parent):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import analyze_fastwam_ffn as base
from qi.analysis import ffn_hotness as hotness
from qi.analysis.ffn_hotness import (
    COLD_SELECTION_METHODS,
    DYNAMIC_METHODS,
    DynamicFFNHotColdController,
)


HOT_RATIOS = (0.1, 0.2, 0.3, 0.4)
COLD_RATIOS = (0.05, 0.1, 0.2, 0.3, 0.4)


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset-root", type=Path, default=base.DEFAULT_DATASET_ROOT
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=base.DEFAULT_CHECKPOINT
    )
    parser.add_argument(
        "--dataset-stats", type=Path, default=base.DEFAULT_STATS
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--queries-per-task", type=int, default=5)
    parser.add_argument(
        "--frame-fractions",
        type=float,
        nargs="+",
        default=list(base.DYNAMIC_FRAME_FRACTIONS),
    )
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="phase", required=True)

    observe = subparsers.add_parser("observe")
    _add_model_args(observe)
    observe.add_argument("--output", type=Path, required=True)
    observe.add_argument(
        "--hot-method",
        choices=tuple(sorted(DYNAMIC_METHODS)),
        required=True,
    )
    observe.add_argument("--hot-ratio", type=float, required=True)
    observe.add_argument(
        "--cold-method",
        choices=tuple(sorted(COLD_SELECTION_METHODS)),
        required=True,
    )
    observe.add_argument("--cold-ratio", type=float, required=True)
    observe.add_argument("--greedy-block-ratio", type=float, default=0.01)

    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--stats", type=Path, nargs="+", required=True)
    summarize.add_argument("--output-dir", type=Path, required=True)

    fidelity = subparsers.add_parser("fidelity")
    _add_model_args(fidelity)
    fidelity.add_argument("--variants", type=Path, required=True)
    fidelity.add_argument("--output", type=Path, required=True)

    aggregate = subparsers.add_parser("fidelity-aggregate")
    aggregate.add_argument("--inputs", type=Path, nargs="+", required=True)
    aggregate.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _queries(args: argparse.Namespace) -> list[base.QuerySpec]:
    values = base._balanced_fidelity_queries(
        base.enumerate_queries(
            args.dataset_root.expanduser().resolve(),
            frame_fractions=tuple(float(value) for value in args.frame_fractions),
        ),
        args.queries_per_task,
    )
    values = base._shard_queries(
        values,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    return values[: args.max_queries] if args.max_queries > 0 else values


def _weight_orders(adapter: Any) -> dict[tuple[str, int], torch.Tensor]:
    return base._weight_norm_orders(adapter.model)


def _controller(
    variant: dict[str, Any],
    *,
    weight_orders: dict[tuple[str, int], torch.Tensor],
    preserve_dense: bool,
    collect_metrics: bool,
) -> DynamicFFNHotColdController:
    return DynamicFFNHotColdController(
        hot_method=str(variant["hot_method"]),
        hot_ratio=float(variant["hot_ratio"]),
        cold_method=str(variant["cold_method"]),
        cold_ratio=float(variant["cold_ratio"]),
        greedy_block_ratio=float(variant.get("greedy_block_ratio", 0.01)),
        random_seed=int(variant.get("seed", 42)),
        weight_norm_orders=weight_orders,
        target_experts=("action",),
        preserve_dense=preserve_dense,
        collect_metrics=collect_metrics,
    )


def _variant_id(variant: dict[str, Any]) -> str:
    if "id" in variant:
        return str(variant["id"])
    hot = int(round(float(variant["hot_ratio"]) * 100))
    cold = int(round(float(variant["cold_ratio"]) * 100))
    block = int(round(float(variant.get("greedy_block_ratio", 0.01)) * 100))
    return (
        f"{variant['hot_method']}_h{hot:02d}_"
        f"{variant['cold_method']}_c{cold:02d}_b{block:02d}"
    )


def run_observe(args: argparse.Namespace) -> None:
    queries = _queries(args)
    variant = {
        "hot_method": args.hot_method,
        "hot_ratio": args.hot_ratio,
        "cold_method": args.cold_method,
        "cold_ratio": args.cold_ratio,
        "greedy_block_ratio": args.greedy_block_ratio,
        "seed": args.seed,
    }
    adapter = base.build_adapter(args.checkpoint, args.dataset_stats, args.device)
    controller = _controller(
        variant,
        weight_orders=_weight_orders(adapter),
        preserve_dense=True,
        collect_metrics=True,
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
            try:
                base.infer_action(
                    adapter,
                    spec,
                    num_inference_steps=args.num_inference_steps,
                    base_seed=args.seed,
                )
                controller.end_query()
            except Exception:
                controller._query_meta = None
                raise
            print(
                f"[{index}/{len(queries)}] observe {_variant_id(variant)} "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
    finally:
        adapter.set_ffn_observer(None)
        adapter.close()

    payload = controller.export()
    payload["variant_id"] = _variant_id(variant)
    payload["query_specs"] = [asdict(query) for query in queries]
    payload["manifest"] = {
        "dataset_root": str(args.dataset_root.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset_stats": str(args.dataset_stats.resolve()),
        "queries_per_task": args.queries_per_task,
        "num_inference_steps": args.num_inference_steps,
        "seed": args.seed,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "elapsed_seconds": time.perf_counter() - started,
        "selector": "dense_current_state_hot_plus_sparse_cold_oracle",
        "target_experts": ["action"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"Saved hot+cold observer shard to {args.output}")


def _config_tuple(payload: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(payload["hot_method"]),
        float(payload["hot_ratio"]),
        str(payload["cold_method"]),
        float(payload["cold_ratio"]),
        float(payload["total_ratio"]),
        float(payload["greedy_block_ratio"]),
    )


def _empty_aggregate() -> dict[str, Any]:
    return {
        "samples": 0,
        "error_sum": 0.0,
        "coverage_sum": 0.0,
        "hot_coverage_sum": 0.0,
        "error_histogram": np.zeros(
            len(hotness._ERROR_HISTOGRAM_EDGES) - 1, dtype=np.int64
        ),
        "chunk_union_sum": 0.0,
        "chunk_union_count": 0,
        "position_jaccard_sum": 0.0,
        "position_jaccard_count": 0,
        "adjacent_step_jaccard_sum": 0.0,
        "adjacent_step_jaccard_count": 0,
        "hot_chunk_union_sum": 0.0,
        "cold_chunk_union_sum": 0.0,
        "total_chunk_union_sum": 0.0,
        "cold_position_jaccard_sum": 0.0,
        "cold_position_jaccard_count": 0.0,
        "cold_step_jaccard_sum": 0.0,
        "cold_step_jaccard_count": 0.0,
    }


def _merge_layer(target: dict[str, Any], layer: dict[str, Any]) -> None:
    for key in (
        "samples",
        "chunk_union_count",
        "position_jaccard_count",
        "adjacent_step_jaccard_count",
    ):
        target[key] += int(layer[key])
    for key in (
        "error_sum",
        "coverage_sum",
        "hot_coverage_sum",
        "chunk_union_sum",
        "position_jaccard_sum",
        "adjacent_step_jaccard_sum",
        "hot_chunk_union_sum",
        "cold_chunk_union_sum",
        "total_chunk_union_sum",
        "cold_position_jaccard_sum",
        "cold_position_jaccard_count",
        "cold_step_jaccard_sum",
        "cold_step_jaccard_count",
    ):
        target[key] += float(layer[key])
    target["error_histogram"] += np.asarray(layer["error_histogram"])


def _summary_row(
    config: tuple[Any, ...],
    aggregate: dict[str, Any],
    *,
    layer: int | str,
) -> dict[str, Any]:
    (
        hot_method,
        hot_ratio,
        cold_method,
        cold_ratio,
        total_ratio,
        greedy_block_ratio,
    ) = config
    samples = max(int(aggregate["samples"]), 1)
    calls = max(int(aggregate["chunk_union_count"]), 1)
    return {
        "hot_method": hot_method,
        "hot_ratio": hot_ratio,
        "cold_method": cold_method,
        "cold_ratio": cold_ratio,
        "total_ratio": total_ratio,
        "greedy_block_ratio": greedy_block_ratio,
        "layer": layer,
        "samples": int(aggregate["samples"]),
        "error_mean": aggregate["error_sum"] / samples,
        "error_p50": hotness._histogram_quantile(
            aggregate["error_histogram"],
            hotness._ERROR_HISTOGRAM_EDGES,
            0.50,
        ),
        "error_p90": hotness._histogram_quantile(
            aggregate["error_histogram"],
            hotness._ERROR_HISTOGRAM_EDGES,
            0.90,
        ),
        "error_p95": hotness._histogram_quantile(
            aggregate["error_histogram"],
            hotness._ERROR_HISTOGRAM_EDGES,
            0.95,
        ),
        "hot_coverage_mean": aggregate["hot_coverage_sum"] / samples,
        "total_coverage_mean": aggregate["coverage_sum"] / samples,
        "hot_chunk_union_mean": aggregate["hot_chunk_union_sum"] / calls,
        "cold_chunk_union_mean": aggregate["cold_chunk_union_sum"] / calls,
        "total_chunk_union_mean": aggregate["total_chunk_union_sum"] / calls,
        "total_position_jaccard_mean": aggregate["position_jaccard_sum"]
        / max(int(aggregate["position_jaccard_count"]), 1),
        "total_step_jaccard_mean": aggregate["adjacent_step_jaccard_sum"]
        / max(int(aggregate["adjacent_step_jaccard_count"]), 1),
        "cold_position_jaccard_mean": aggregate["cold_position_jaccard_sum"]
        / max(float(aggregate["cold_position_jaccard_count"]), 1.0),
        "cold_step_jaccard_mean": aggregate["cold_step_jaccard_sum"]
        / max(float(aggregate["cold_step_jaccard_count"]), 1.0),
    }


def run_summarize(args: argparse.Namespace) -> None:
    payloads = [
        torch.load(path, map_location="cpu", weights_only=False)
        for path in args.stats
    ]
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for payload in payloads:
        if payload.get("schema") != "fastwam_dynamic_hot_cold_v1":
            raise ValueError("Unexpected observer schema")
        grouped.setdefault(_config_tuple(payload), []).append(payload)

    layer_rows: list[dict[str, Any]] = []
    global_rows: list[dict[str, Any]] = []
    query_rows: list[dict[str, Any]] = []
    for config, values in sorted(grouped.items()):
        layer_names = sorted({
            name for payload in values for name in payload["layers"]
        })
        global_aggregate = _empty_aggregate()
        for name in layer_names:
            aggregate = _empty_aggregate()
            for payload in values:
                if name in payload["layers"]:
                    _merge_layer(aggregate, payload["layers"][name])
            _merge_layer(global_aggregate, aggregate)
            layer_rows.append(
                _summary_row(
                    config,
                    aggregate,
                    layer=int(name.rsplit(".", 1)[1]),
                )
            )
        global_rows.append(_summary_row(config, global_aggregate, layer="all"))
        for payload in values:
            for query in payload["queries"]:
                metadata = query["metadata"]
                for row in query["rows"]:
                    query_rows.append({
                        "hot_method": config[0],
                        "hot_ratio": config[1],
                        "cold_method": config[2],
                        "cold_ratio": config[3],
                        "total_ratio": config[4],
                        "greedy_block_ratio": config[5],
                        **metadata,
                        **row,
                    })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(layer_rows).to_csv(
        args.output_dir / "layer_metrics.csv", index=False
    )
    pd.DataFrame(global_rows).to_csv(
        args.output_dir / "global_metrics.csv", index=False
    )
    pd.DataFrame(query_rows).to_csv(
        args.output_dir / "query_metrics.csv", index=False
    )
    report = {
        "schema": "fastwam_dynamic_hot_cold_summary_v1",
        "input_shards": len(payloads),
        "configurations": len(grouped),
        "queries_per_configuration": {
            "|".join(map(str, config)): len({
                query["metadata"]["query_id"]
                for payload in values for query in payload["queries"]
            })
            for config, values in grouped.items()
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(grouped)} hot+cold structural summaries")


def _load_variants(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "fastwam_dynamic_hot_cold_variants_v1":
        raise ValueError(f"Unexpected variant schema in {path}")
    variants = list(payload["variants"])
    identifiers = [_variant_id(variant) for variant in variants]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Variant ids must be unique")
    for variant in variants:
        hot_ratio = float(variant["hot_ratio"])
        cold_ratio = float(variant["cold_ratio"])
        if hot_ratio + cold_ratio > 1.0 + 1e-9:
            raise ValueError(f"Invalid total ratio in {_variant_id(variant)}")
    return variants


def _fidelity_summary(frame: pd.DataFrame) -> pd.DataFrame:
    group = [
        "variant",
        "hot_method",
        "hot_ratio",
        "cold_method",
        "cold_ratio",
        "total_ratio",
        "greedy_block_ratio",
    ]
    return (
        frame.groupby(group)
        .agg(
            action_cosine_mean=("action_cosine", "mean"),
            action_cosine_p10=("action_cosine", lambda values: values.quantile(0.1)),
            action_mae_mean=("action_mae", "mean"),
            gripper_agreement_mean=("gripper_agreement", "mean"),
            first_gripper_agreement_mean=("first_gripper_agreement", "mean"),
            hot_full_union_mean=("hot_full_union", "mean"),
            cold_full_union_mean=("cold_full_union", "mean"),
            total_full_union_mean=("total_full_union", "mean"),
            queries=("query_id", "nunique"),
        )
        .reset_index()
    )


def _fidelity_bootstrap(frame: pd.DataFrame) -> pd.DataFrame:
    temporary = frame.copy()
    temporary["method"] = temporary["variant"]
    temporary["ratio_config"] = temporary["variant"]
    temporary["ratio"] = temporary["total_ratio"]
    result = base._dynamic_fidelity_bootstrap(temporary)
    result = result.rename(columns={"method": "variant"}).drop(
        columns=["ratio_config"]
    )
    metadata = frame[[
        "variant",
        "hot_method",
        "hot_ratio",
        "cold_method",
        "cold_ratio",
        "total_ratio",
        "greedy_block_ratio",
    ]].drop_duplicates()
    return result.merge(
        metadata,
        left_on=["variant", "ratio"],
        right_on=["variant", "total_ratio"],
        how="left",
    ).drop(columns=["ratio"])


def _write_fidelity(frame: pd.DataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    _fidelity_summary(frame).to_csv(
        output.with_name(f"{output.stem}_summary.csv"), index=False
    )
    _fidelity_bootstrap(frame).to_csv(
        output.with_name(f"{output.stem}_bootstrap.csv"), index=False
    )


def run_fidelity(args: argparse.Namespace) -> None:
    variants = _load_variants(args.variants)
    queries = _queries(args)
    adapter = base.build_adapter(args.checkpoint, args.dataset_stats, args.device)
    weight_orders = _weight_orders(adapter)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for query_index, spec in enumerate(queries, start=1):
            adapter.set_ffn_observer(None)
            baseline = base.infer_action(
                adapter,
                spec,
                num_inference_steps=args.num_inference_steps,
                base_seed=args.seed,
            )
            for variant in variants:
                controller = _controller(
                    variant,
                    weight_orders=weight_orders,
                    preserve_dense=False,
                    collect_metrics=False,
                )
                controller.begin_query(
                    spec.query_id,
                    task=spec.task,
                    demo_id=spec.demo_id,
                    frame_index=spec.frame_index,
                    phase_fraction=spec.phase_fraction,
                )
                adapter.set_ffn_observer(controller)
                candidate = base.infer_action(
                    adapter,
                    spec,
                    num_inference_steps=args.num_inference_steps,
                    base_seed=args.seed,
                )
                union_rows = controller.end_query()
                rows.append({
                    "query_id": spec.query_id,
                    "task": spec.task,
                    "demo_id": spec.demo_id,
                    "frame_index": spec.frame_index,
                    "variant": _variant_id(variant),
                    "mode": "dynamic_hot_plus_sparse_cold",
                    "target_experts": "action",
                    "hot_method": variant["hot_method"],
                    "hot_ratio": float(variant["hot_ratio"]),
                    "cold_method": variant["cold_method"],
                    "cold_ratio": float(variant["cold_ratio"]),
                    "total_ratio": float(variant["hot_ratio"])
                    + float(variant["cold_ratio"]),
                    "greedy_block_ratio": float(
                        variant.get("greedy_block_ratio", 0.01)
                    ),
                    "hot_full_union": float(np.mean([
                        row["hot_full_union"] for row in union_rows
                    ])),
                    "cold_full_union": float(np.mean([
                        row["cold_full_union"] for row in union_rows
                    ])),
                    "total_full_union": float(np.mean([
                        row["total_full_union"] for row in union_rows
                    ])),
                    **base._action_metrics(candidate, baseline),
                })
            print(
                f"[{query_index}/{len(queries)}] hot+cold fidelity "
                f"variants={len(variants)} "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
    finally:
        adapter.set_ffn_observer(None)
        adapter.close()

    _write_fidelity(pd.DataFrame(rows), args.output)
    print(f"Wrote hot+cold fidelity to {args.output}")


def run_fidelity_aggregate(args: argparse.Namespace) -> None:
    frame = pd.concat(
        [pd.read_csv(path) for path in args.inputs],
        ignore_index=True,
    )
    duplicates = frame.duplicated(["query_id", "variant"])
    if duplicates.any():
        raise ValueError(f"Found {int(duplicates.sum())} duplicate query variants")
    _write_fidelity(frame, args.output)
    print(
        f"Aggregated {frame['query_id'].nunique()} queries and "
        f"{frame['variant'].nunique()} variants"
    )


def main() -> None:
    args = _parse_args()
    if args.phase == "observe":
        run_observe(args)
    elif args.phase == "summarize":
        run_summarize(args)
    elif args.phase == "fidelity":
        run_fidelity(args)
    elif args.phase == "fidelity-aggregate":
        run_fidelity_aggregate(args)
    else:
        raise AssertionError(args.phase)


if __name__ == "__main__":
    main()
