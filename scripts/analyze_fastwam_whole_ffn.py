#!/usr/bin/env python3
"""Whole-FFN block-oracle, pre-W1 router, fidelity, and upper-bound benchmark."""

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
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for candidate in (PROJECT_ROOT, SRC_ROOT, Path(__file__).resolve().parent):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import analyze_fastwam_ffn as base
from qi.analysis.ffn_hotness import (
    _COVERAGE_HISTOGRAM_EDGES,
    _ERROR_HISTOGRAM_EDGES,
    _histogram_quantile,
)
from qi.analysis.whole_ffn_sparsity import (
    WHOLE_FFN_ORACLE_METHODS,
    WHOLE_FFN_ROUTER_KINDS,
    WholeFFNOracleController,
    WholeFFNRouter,
    WholeFFNRouterController,
    WholeFFNSelectionConfig,
)

SPLITS = ("pilot", "calibration", "heldout", "all")


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-root", type=Path, default=base.DEFAULT_DATASET_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=base.DEFAULT_CHECKPOINT)
    parser.add_argument("--dataset-stats", type=Path, default=base.DEFAULT_STATS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--split", choices=SPLITS, default="pilot")
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)


def _add_selection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--method", choices=tuple(sorted(WHOLE_FFN_ORACLE_METHODS)), required=True
    )
    parser.add_argument("--keep-ratio", type=float, required=True)
    parser.add_argument("--token-group-size", type=int, default=32)
    parser.add_argument("--neuron-block-size", type=int, default=64)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="phase", required=True)

    observe = sub.add_parser("observe")
    _add_model_args(observe)
    _add_selection_args(observe)
    observe.add_argument("--capture-router-data", action="store_true")
    observe.add_argument("--output", type=Path, required=True)

    summarize = sub.add_parser("summarize")
    summarize.add_argument("--stats", type=Path, nargs="+", required=True)
    summarize.add_argument("--output-dir", type=Path, required=True)

    train = sub.add_parser("train-router")
    train.add_argument("--stats", type=Path, nargs="+", required=True)
    train.add_argument(
        "--kind", choices=tuple(sorted(WHOLE_FFN_ROUTER_KINDS)), default="mlp"
    )
    train.add_argument("--router-hidden-dim", type=int, default=128)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=256)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--ranking-weight", type=float, default=0.1)
    train.add_argument("--device", default="cuda")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--output", type=Path, required=True)

    fidelity = sub.add_parser("fidelity")
    _add_model_args(fidelity)
    fidelity.add_argument("--variants", type=Path, required=True)
    fidelity.add_argument("--output", type=Path, required=True)

    aggregate = sub.add_parser("fidelity-aggregate")
    aggregate.add_argument("--inputs", type=Path, nargs="+", required=True)
    aggregate.add_argument("--output", type=Path, required=True)

    benchmark = sub.add_parser("benchmark")
    benchmark.add_argument("--checkpoint", type=Path, default=base.DEFAULT_CHECKPOINT)
    benchmark.add_argument("--dataset-stats", type=Path, default=base.DEFAULT_STATS)
    benchmark.add_argument("--device", default="cuda")
    benchmark.add_argument("--layer", type=int, default=0)
    benchmark.add_argument(
        "--ratios", type=float, nargs="+", default=(0.5, 0.6, 0.7, 0.8)
    )
    benchmark.add_argument("--warmup", type=int, default=100)
    benchmark.add_argument("--iterations", type=int, default=1000)
    benchmark.add_argument("--repeats", type=int, default=5)
    benchmark.add_argument("--denoising-steps", type=int, default=10)
    benchmark.add_argument(
        "--action-latency-ms",
        type=float,
        default=328.3,
        help="Measured dense action-only latency used for the end-to-end projection.",
    )
    benchmark.add_argument("--seed", type=int, default=42)
    benchmark.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _demo_number(demo_id: str) -> int:
    return int(str(demo_id).split("_")[-1])


def _queries(args: argparse.Namespace) -> list[base.QuerySpec]:
    values = base.enumerate_queries(
        args.dataset_root.expanduser().resolve(),
        frame_fractions=base.DYNAMIC_FRAME_FRACTIONS,
    )
    demos_by_task: dict[str, list[str]] = {}
    for query in values:
        demos_by_task.setdefault(query.task, []).append(query.demo_id)
    demos_by_task = {
        task: sorted(set(demos), key=_demo_number)
        for task, demos in demos_by_task.items()
    }
    if args.split == "pilot":
        selected = {task: demos[:1] for task, demos in demos_by_task.items()}
        values = [
            q for q in values
            if q.demo_id in selected[q.task]
            and math.isclose(float(q.phase_fraction), 0.5)
        ]
    elif args.split == "calibration":
        selected = {task: demos[:2] for task, demos in demos_by_task.items()}
        values = [q for q in values if q.demo_id in selected[q.task]]
    elif args.split == "heldout":
        selected = {task: demos[2:5] for task, demos in demos_by_task.items()}
        values = [q for q in values if q.demo_id in selected[q.task]]
    values = base._shard_queries(
        values, shard_index=args.shard_index, num_shards=args.num_shards
    )
    return values[: args.max_queries] if args.max_queries > 0 else values


def _config_from_mapping(value: dict[str, Any]) -> WholeFFNSelectionConfig:
    return WholeFFNSelectionConfig(
        method=str(value["method"]),
        keep_ratio=float(value["keep_ratio"]),
        token_group_size=int(value.get("token_group_size", 32)),
        neuron_block_size=int(value.get("neuron_block_size", 64)),
    )


def _variant_id(value: dict[str, Any]) -> str:
    if "id" in value:
        return str(value["id"])
    config = _config_from_mapping(value)
    return (
        f"{value.get('type', 'oracle')}_{config.method}_"
        f"g{config.token_group_size}_b{config.neuron_block_size}_"
        f"r{int(round(config.keep_ratio * 100)):02d}"
    )


def run_observe(args: argparse.Namespace) -> None:
    queries = _queries(args)
    config = WholeFFNSelectionConfig(
        method=args.method,
        keep_ratio=args.keep_ratio,
        token_group_size=args.token_group_size,
        neuron_block_size=args.neuron_block_size,
    )
    adapter = base.build_adapter(args.checkpoint, args.dataset_stats, args.device)
    controller = WholeFFNOracleController(
        config,
        preserve_dense=True,
        collect_metrics=True,
        capture_router_data=args.capture_router_data,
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
            base.infer_action(
                adapter,
                spec,
                num_inference_steps=args.num_inference_steps,
                base_seed=args.seed,
            )
            controller.end_query()
            print(
                f"[{index}/{len(queries)}] whole-FFN observe "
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
        "num_inference_steps": args.num_inference_steps,
        "seed": args.seed,
        "elapsed_seconds": time.perf_counter() - started,
        "selector": "dense_state_whole_ffn_oracle",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"Saved whole-FFN observer payload to {args.output}")


def _aggregate_layers(payloads: Iterable[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for payload in payloads:
        config = payload["config"]
        for name, layer in payload["layers"].items():
            rows.append({
                **config,
                "layer_name": name,
                "expert": layer["expert"],
                "layer": int(layer["layer_idx"]),
                "samples": int(layer["samples"]),
                "coverage_mean": float(layer["coverage_mean"]),
                "error_mean": float(layer["error_mean"]),
                "error_p50": float(layer["error_p50"]),
                "error_p90": float(layer["error_p90"]),
                "error_p95": float(layer["error_p95"]),
                "chunk_union_mean": float(layer["chunk_union_mean"]),
                **{
                    f"tile_{tile}_active_mean": float(value)
                    for tile, value in layer["tile_active_mean"].items()
                },
            })
    return pd.DataFrame(rows)


def run_summarize(args: argparse.Namespace) -> None:
    payloads = [
        torch.load(path, map_location="cpu", weights_only=False)
        for path in args.stats
    ]
    layer = _aggregate_layers(payloads)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    layer.to_csv(args.output_dir / "layer_metrics.csv", index=False)
    group = ["method", "keep_ratio", "token_group_size", "neuron_block_size"]
    metrics = [
        c for c in layer.columns
        if c.endswith("_mean") or c in {"error_p50", "error_p90", "error_p95"}
    ]
    global_frame = layer.groupby(group, as_index=False)[metrics].mean()
    global_frame["layers_p95_le_5pct"] = layer.groupby(group)["error_p95"].apply(
        lambda values: int((values <= 0.05).sum())
    ).to_numpy()
    global_frame.to_csv(args.output_dir / "global_metrics.csv", index=False)
    records = sum((payload.get("router_records", []) for payload in payloads), [])
    torch.save(records, args.output_dir / "router_records.pt")
    (args.output_dir / "summary.json").write_text(
        json.dumps({
            "schema": "fastwam_whole_ffn_summary_v1",
            "payloads": len(payloads),
            "layer_rows": len(layer),
            "router_records": len(records),
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote whole-FFN summaries to {args.output_dir}")


def _load_router_records(paths: Iterable[Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    config: dict[str, Any] | None = None
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "router_records" in payload:
            current = payload["router_records"]
            current_config = payload["config"]
        elif isinstance(payload, list):
            current = payload
            current_config = None
        else:
            raise ValueError(f"Unsupported router record payload {path}")
        records.extend(current)
        if current_config is not None:
            if config is None:
                config = dict(current_config)
            elif config != current_config:
                raise ValueError("Router training inputs must use one selection config")
    if not records:
        raise ValueError("No router records found")
    if config is None:
        first = records[0]
        block_count = int(first["target_blocks"].numel())
        config = {
            "method": "unknown",
            "keep_ratio": float(first["target_blocks"].float().mean().item()),
            "token_group_size": int(first["group_end"] - first["group_start"]),
            "neuron_block_size": 4096 // block_count,
        }
    return records, config


def _router_metrics(logits: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    k = int(target[0].sum().item())
    indices = torch.topk(logits, k=k, dim=1).indices
    predicted = torch.zeros_like(target, dtype=torch.bool)
    predicted.scatter_(1, indices, True)
    truth = target.bool()
    intersection = (predicted & truth).sum(dim=1).float()
    union = (predicted | truth).sum(dim=1).float()
    return {
        "recall": float((intersection / truth.sum(dim=1).clamp_min(1)).mean().item()),
        "precision": float((intersection / predicted.sum(dim=1).clamp_min(1)).mean().item()),
        "jaccard": float((intersection / union.clamp_min(1)).mean().item()),
    }


def run_train_router(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    records, config = _load_router_records(args.stats)
    by_layer: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for record in records:
        key = (str(record["expert"]), int(record["layer"]))
        by_layer.setdefault(key, []).append(record)
    output: dict[str, Any] = {
        "schema": "fastwam_whole_ffn_router_checkpoint_v1",
        "config": config,
        "kind": args.kind,
        "router_hidden_dim": args.router_hidden_dim,
        "routers": {},
        "metrics": {},
    }
    device = torch.device(args.device)
    for key, values in sorted(by_layer.items()):
        x = torch.stack([row["pooled_input"].float() for row in values])
        y = torch.stack([row["target_blocks"].float() for row in values])
        router = WholeFFNRouter(
            x.shape[1],
            y.shape[1],
            kind=args.kind,
            router_hidden_dim=args.router_hidden_dim,
        ).to(device)
        optimizer = torch.optim.AdamW(router.parameters(), lr=args.learning_rate)
        generator = torch.Generator().manual_seed(args.seed + key[1])
        for _ in range(args.epochs):
            order = torch.randperm(len(x), generator=generator)
            router.train()
            for start in range(0, len(x), args.batch_size):
                idx = order[start:start + args.batch_size]
                xb, yb = x[idx].to(device), y[idx].to(device)
                logits = router(xb)
                bce = F.binary_cross_entropy_with_logits(logits, yb)
                pos_min = logits.masked_fill(~yb.bool(), torch.inf).min(dim=1).values
                neg_max = logits.masked_fill(yb.bool(), -torch.inf).max(dim=1).values
                ranking = F.relu(1.0 - pos_min + neg_max).mean()
                loss = bce + args.ranking_weight * ranking
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        router.eval()
        with torch.no_grad():
            logits = router(x.to(device)).cpu()
        name = f"{key[0]}.{key[1]:02d}"
        output["routers"][name] = {
            "hidden_dim": int(x.shape[1]),
            "block_count": int(y.shape[1]),
            "state_dict": {
                k: v.detach().cpu() for k, v in router.state_dict().items()
            },
        }
        output["metrics"][name] = _router_metrics(logits, y)
        print(name, output["metrics"][name], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)
    print(f"Saved router checkpoint to {args.output}")


def _routers_from_checkpoint(path: Path) -> tuple[dict[tuple[str, int], WholeFFNRouter], dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    routers: dict[tuple[str, int], WholeFFNRouter] = {}
    for name, record in payload["routers"].items():
        expert, layer_text = name.split(".")
        router = WholeFFNRouter(
            record["hidden_dim"],
            record["block_count"],
            kind=payload["kind"],
            router_hidden_dim=payload["router_hidden_dim"],
        )
        router.load_state_dict(record["state_dict"])
        router.eval()
        routers[(expert, int(layer_text))] = router
    return routers, payload


def _load_variants(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "fastwam_whole_ffn_variants_v1":
        raise ValueError("Unsupported whole-FFN variant schema")
    values = payload.get("variants")
    if not isinstance(values, list) or not values:
        raise ValueError("variants must be a non-empty list")
    return [dict(value) for value in values]


def _controller_from_variant(value: dict[str, Any]):
    config = _config_from_mapping(value)
    if value.get("type", "oracle") == "oracle":
        return WholeFFNOracleController(
            config, preserve_dense=False, collect_metrics=False
        )
    if value.get("type") != "router":
        raise ValueError(f"Unsupported variant type {value.get('type')!r}")
    routers, payload = _routers_from_checkpoint(Path(value["router_checkpoint"]))
    trained = payload["config"]
    if int(trained["neuron_block_size"]) != config.neuron_block_size:
        raise ValueError("Router checkpoint block size does not match variant")
    return WholeFFNRouterController(
        routers,
        keep_ratio=config.keep_ratio,
        token_group_size=config.token_group_size,
        neuron_block_size=config.neuron_block_size,
    )


def _write_fidelity(frame: pd.DataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    group = [
        "variant", "type", "method", "keep_ratio",
        "token_group_size", "neuron_block_size",
    ]
    summary = frame.groupby(group).agg(
        action_cosine_mean=("action_cosine", "mean"),
        action_cosine_p10=("action_cosine", lambda x: x.quantile(0.1)),
        action_mae_mean=("action_mae", "mean"),
        gripper_agreement_mean=("gripper_agreement", "mean"),
        first_gripper_agreement_mean=("first_gripper_agreement", "mean"),
        full_union_mean=("full_union", "mean"),
        queries=("query_id", "nunique"),
    ).reset_index()
    summary.to_csv(output.with_name(f"{output.stem}_summary.csv"), index=False)
    temp = frame.copy()
    temp["method"] = temp["variant"]
    temp["ratio_config"] = temp["variant"]
    temp["ratio"] = temp["keep_ratio"]
    bootstrap = base._dynamic_fidelity_bootstrap(temp)
    bootstrap.to_csv(
        output.with_name(f"{output.stem}_bootstrap.csv"), index=False
    )


def run_fidelity(args: argparse.Namespace) -> None:
    variants = _load_variants(args.variants)
    queries = _queries(args)
    adapter = base.build_adapter(args.checkpoint, args.dataset_stats, args.device)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for index, spec in enumerate(queries, start=1):
            adapter.set_ffn_observer(None)
            baseline = base.infer_action(
                adapter, spec,
                num_inference_steps=args.num_inference_steps,
                base_seed=args.seed,
            )
            for variant in variants:
                controller = _controller_from_variant(variant)
                controller.begin_query(
                    spec.query_id,
                    task=spec.task,
                    demo_id=spec.demo_id,
                    frame_index=spec.frame_index,
                    phase_fraction=spec.phase_fraction,
                )
                adapter.set_ffn_observer(controller)
                candidate = base.infer_action(
                    adapter, spec,
                    num_inference_steps=args.num_inference_steps,
                    base_seed=args.seed,
                )
                union_rows = controller.end_query()
                config = _config_from_mapping(variant)
                rows.append({
                    "query_id": spec.query_id,
                    "task": spec.task,
                    "demo_id": spec.demo_id,
                    "frame_index": spec.frame_index,
                    "variant": _variant_id(variant),
                    "type": variant.get("type", "oracle"),
                    "method": config.method,
                    "keep_ratio": config.keep_ratio,
                    "token_group_size": config.token_group_size,
                    "neuron_block_size": config.neuron_block_size,
                    "full_union": float(np.mean([
                        row["full_union"] for row in union_rows
                    ])),
                    **base._action_metrics(candidate, baseline),
                })
            print(
                f"[{index}/{len(queries)}] whole-FFN fidelity "
                f"variants={len(variants)} elapsed={time.perf_counter()-started:.1f}s",
                flush=True,
            )
    finally:
        adapter.set_ffn_observer(None)
        adapter.close()
    _write_fidelity(pd.DataFrame(rows), args.output)
    print(f"Wrote whole-FFN fidelity to {args.output}")


def run_fidelity_aggregate(args: argparse.Namespace) -> None:
    frame = pd.concat([pd.read_csv(path) for path in args.inputs], ignore_index=True)
    duplicates = frame.duplicated(["query_id", "variant"])
    if duplicates.any():
        raise ValueError(f"Found {int(duplicates.sum())} duplicate rows")
    _write_fidelity(frame, args.output)


def _measure(fn, *, warmup: int, iterations: int, repeats: int) -> np.ndarray:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end) * 1000.0 / iterations))
    return np.asarray(samples)


def run_benchmark(args: argparse.Namespace) -> None:
    if not str(args.device).startswith("cuda"):
        raise ValueError("Whole-FFN benchmark requires CUDA")
    torch.manual_seed(args.seed)
    adapter = base.build_adapter(args.checkpoint, args.dataset_stats, args.device)
    try:
        block = adapter.model.mot.mixtures["action"].blocks[args.layer]
        w1, activation_fn, w2 = block.ffn
        x = torch.randn(
            1, 32, w1.in_features,
            device=w1.weight.device,
            dtype=w1.weight.dtype,
        )
        dense_reference = w2(activation_fn(w1(x)))
        rows: list[dict[str, Any]] = []
        dense_samples = _measure(
            lambda: w2(activation_fn(w1(x))),
            warmup=args.warmup,
            iterations=args.iterations,
            repeats=args.repeats,
        )
        dense_median = float(np.median(dense_samples))
        rows.append({
            "mode": "dense", "ratio": 1.0,
            "median_us": dense_median,
            "p10_us": float(np.quantile(dense_samples, 0.1)),
            "p90_us": float(np.quantile(dense_samples, 0.9)),
            "speedup": 1.0, "ideal_weight_bytes_ratio": 1.0,
        })
        width = int(w1.out_features)
        block_count = width // 64
        pooled = x.mean(dim=1)
        linear_router = WholeFFNRouter(
            w1.in_features, block_count, kind="linear"
        ).to(device=x.device, dtype=x.dtype).eval()
        mlp_router = WholeFFNRouter(
            w1.in_features, block_count, kind="mlp", router_hidden_dim=128
        ).to(device=x.device, dtype=x.dtype).eval()
        for ratio in args.ratios:
            count = min(width, max(1, math.ceil(width * ratio)))
            indices = torch.arange(count, device=w1.weight.device)
            packed_w1 = w1.weight.index_select(0, indices).contiguous()
            packed_b1 = (
                w1.bias.index_select(0, indices).contiguous()
                if w1.bias is not None else None
            )
            packed_w2 = w2.weight.index_select(1, indices).contiguous()
            mask = torch.zeros(width, device=x.device, dtype=x.dtype)
            mask[:count] = 1

            def compact():
                hidden = activation_fn(F.linear(x, packed_w1, packed_b1))
                return F.linear(hidden, packed_w2, w2.bias)

            def runtime_gather():
                rw1 = w1.weight.index_select(0, indices)
                rb1 = w1.bias.index_select(0, indices) if w1.bias is not None else None
                rw2 = w2.weight.index_select(1, indices)
                return F.linear(activation_fn(F.linear(x, rw1, rb1)), rw2, w2.bias)

            def masked_dense():
                return w2(activation_fn(w1(x)) * mask)

            kept_blocks = min(
                block_count, max(1, math.ceil(block_count * ratio))
            )

            def ideal_linear_router_plus_compact():
                torch.topk(linear_router(pooled), k=kept_blocks, dim=-1)
                return compact()

            def ideal_mlp_router_plus_compact():
                torch.topk(mlp_router(pooled), k=kept_blocks, dim=-1)
                return compact()

            torch.testing.assert_close(compact(), masked_dense(), rtol=2e-2, atol=2e-2)
            for mode, fn in (
                ("prepacked_compact", compact),
                ("ideal_linear_router_plus_compact", ideal_linear_router_plus_compact),
                ("ideal_mlp_router_plus_compact", ideal_mlp_router_plus_compact),
                ("runtime_gather", runtime_gather),
                ("masked_dense", masked_dense),
            ):
                samples = _measure(
                    fn,
                    warmup=args.warmup,
                    iterations=args.iterations,
                    repeats=args.repeats,
                )
                median = float(np.median(samples))
                rows.append({
                    "mode": mode,
                    "ratio": float(count / width),
                    "median_us": median,
                    "p10_us": float(np.quantile(samples, 0.1)),
                    "p90_us": float(np.quantile(samples, 0.9)),
                    "speedup": dense_median / median,
                    "ideal_weight_bytes_ratio": float(count / width),
                })
        frame = pd.DataFrame(rows)
        action_layers = len(adapter.model.mot.mixtures["action"].blocks)
        calls_per_action = action_layers * int(args.denoising_steps)
        frame["ffn_latency_reduction"] = (
            1.0 - frame["median_us"] / dense_median
        )
        frame["projected_action_reduction_pct"] = (
            (dense_median - frame["median_us"])
            * calls_per_action
            / 1000.0
            / float(args.action_latency_ms)
            * 100.0
        )
        frame["action_layers"] = action_layers
        frame["denoising_steps"] = int(args.denoising_steps)
        frame["action_latency_ms"] = float(args.action_latency_ms)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.output, index=False)
        print(frame.to_string(index=False))
    finally:
        adapter.close()


def main() -> None:
    args = _parse_args()
    handlers = {
        "observe": run_observe,
        "summarize": run_summarize,
        "train-router": run_train_router,
        "fidelity": run_fidelity,
        "fidelity-aggregate": run_fidelity_aggregate,
        "benchmark": run_benchmark,
    }
    handlers[args.phase](args)


if __name__ == "__main__":
    main()
