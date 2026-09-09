#!/usr/bin/env python3
"""Benchmark Cosmos reuse-mask hardware proxies from measured dense traces."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--block-m", type=int, default=128)
    parser.add_argument("--block-n", type=int, default=64)
    parser.add_argument("--reuse-bk", type=int, default=128)
    parser.add_argument("--mma-bk", type=int, default=32)
    parser.add_argument("--sample-rows", type=int, default=16)
    parser.add_argument("--reuse-ratios", type=float, nargs="+", default=(0.25, 0.5))
    return parser.parse_args()


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    import torch.nn.functional as F
    import triton
    import triton.language as tl

    globals()["triton"] = triton
    globals()["tl"] = tl
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.block_m != 128 or args.reuse_bk != 128:
        raise ValueError("the measured masks require BM128 and BK128")
    if args.reuse_bk % args.mma_bk:
        raise ValueError("reuse BK must be divisible by MMA BK")

    analysis_dir = Path(args.analysis_dir)
    summary = json.loads((analysis_dir / "summary.json").read_text(encoding="utf-8"))
    artifacts = torch.load(
        analysis_dir / "representative_masks.pt",
        map_location="cpu",
        weights_only=False,
    )
    trace = torch.load(
        analysis_dir / "motivation_trace.pt",
        map_location="cpu",
        weights_only=False,
    )
    if artifacts["bk"] != args.reuse_bk:
        raise ValueError("representative-mask BK does not match benchmark BK")

    torch.manual_seed(195)
    device = torch.device("cuda")
    dtype = torch.bfloat16

    @triton.jit
    def static_delta_gemm(
        current_ptr,
        cache_ptr,
        weight_ptr,
        previous_output_ptr,
        active_tiles_ptr,
        output_ptr,
        m_size: tl.constexpr,
        n_size: tl.constexpr,
        k_size: tl.constexpr,
        active_k_tiles: tl.constexpr,
        reuse_bk: tl.constexpr,
        block_m: tl.constexpr,
        block_n: tl.constexpr,
        block_k: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * block_m + tl.arange(0, block_m)
        offs_n = pid_n * block_n + tl.arange(0, block_n)
        accumulator = tl.zeros((block_m, block_n), dtype=tl.float32)
        subtiles: tl.constexpr = reuse_bk // block_k
        for active_index in range(0, active_k_tiles):
            tile_id = tl.load(
                active_tiles_ptr + pid_m * active_k_tiles + active_index
            )
            for subtile in range(0, subtiles):
                offs_k = (
                    tile_id * reuse_bk
                    + subtile * block_k
                    + tl.arange(0, block_k)
                )
                current = tl.load(
                    current_ptr + offs_m[:, None] * k_size + offs_k[None, :],
                    mask=(offs_m[:, None] < m_size) & (offs_k[None, :] < k_size),
                    other=0.0,
                )
                cached = tl.load(
                    cache_ptr + offs_m[:, None] * k_size + offs_k[None, :],
                    mask=(offs_m[:, None] < m_size) & (offs_k[None, :] < k_size),
                    other=0.0,
                )
                weight = tl.load(
                    weight_ptr + offs_n[:, None] * k_size + offs_k[None, :],
                    mask=(offs_n[:, None] < n_size) & (offs_k[None, :] < k_size),
                    other=0.0,
                )
                accumulator += tl.dot(current - cached, tl.trans(weight))
        previous = tl.load(
            previous_output_ptr + offs_m[:, None] * n_size + offs_n[None, :],
            mask=(offs_m[:, None] < m_size) & (offs_n[None, :] < n_size),
            other=0.0,
        )
        tl.store(
            output_ptr + offs_m[:, None] * n_size + offs_n[None, :],
            previous + accumulator,
            mask=(offs_m[:, None] < m_size) & (offs_n[None, :] < n_size),
        )

    @triton.jit
    def masked_cache_update(
        current_ptr,
        cache_ptr,
        active_tiles_ptr,
        m_size: tl.constexpr,
        k_size: tl.constexpr,
        active_k_tiles: tl.constexpr,
        reuse_bk: tl.constexpr,
        block_m: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        active_index = tl.program_id(1)
        tile_id = tl.load(
            active_tiles_ptr + pid_m * active_k_tiles + active_index
        )
        linear = tl.arange(0, block_m * reuse_bk)
        local_m = linear // reuse_bk
        local_k = linear % reuse_bk
        offs_m = pid_m * block_m + local_m
        offs_k = tile_id * reuse_bk + local_k
        mask = (offs_m < m_size) & (offs_k < k_size)
        value = tl.load(
            current_ptr + offs_m * k_size + offs_k,
            mask=mask,
            other=0.0,
        )
        tl.store(cache_ptr + offs_m * k_size + offs_k, value, mask=mask)

    def benchmark(fn):
        for _ in range(args.warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(args.repetitions):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(args.iterations):
                fn()
            end.record()
            end.synchronize()
            times.append(begin.elapsed_time(end) / args.iterations)
        return {
            "times_ms": times,
            "median_ms": float(np.median(times)),
            "p25_ms": float(np.quantile(times, 0.25)),
            "p75_ms": float(np.quantile(times, 0.75)),
        }

    def graph_benchmark(fn):
        fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        torch.cuda.synchronize()
        return benchmark(graph.replay)

    def active_ids_from_reuse_mask(reuse_mask):
        reuse_mask = reuse_mask.to(device=device, dtype=torch.bool)
        m_tiles, k_tiles = reuse_mask.shape
        active_count = int((~reuse_mask[0]).sum().item())
        if not torch.all((~reuse_mask).sum(dim=1) == active_count):
            raise ValueError("every BM row must have an equal number of active K tiles")
        tile_ids = torch.arange(k_tiles, device=device).expand(m_tiles, -1)
        packed = torch.where(~reuse_mask, tile_ids, k_tiles)
        return torch.sort(packed, dim=1).values[:, :active_count].to(torch.int32)

    def contiguous_active_ids(m_tiles, k_tiles, active_count):
        return (
            torch.arange(k_tiles - active_count, k_tiles, device=device, dtype=torch.int32)
            .expand(m_tiles, -1)
            .contiguous()
        )

    hardware_rows = []
    correctness_rows = []
    predictor_results = {}
    for shape, entry in artifacts["entries"].items():
        m_size = int(entry["rows"])
        k_size = int(entry["width"])
        n_size = int(entry["out_features"])
        if shape != f"{m_size}x{k_size}x{n_size}":
            raise ValueError("shape key and representative entry disagree")
        if k_size % args.reuse_bk:
            raise ValueError("K must be divisible by BK")
        m_tiles = math.ceil(m_size / args.block_m)
        k_tiles = k_size // args.reuse_bk
        current = torch.randn((m_size, k_size), device=device, dtype=dtype)
        cache_base = torch.randn((m_size, k_size), device=device, dtype=dtype)
        cache = cache_base.clone()
        weight = torch.randn((n_size, k_size), device=device, dtype=dtype)
        previous_output = F.linear(cache_base, weight)
        output = torch.empty_like(previous_output)

        dense_fn = lambda: F.linear(current, weight)
        dense_eager = benchmark(dense_fn)
        dense_graph = graph_benchmark(dense_fn)
        hardware_rows.append(
            {
                "shape": shape,
                "role": entry["role"],
                "reuse_ratio": 0.0,
                "path": "dense",
                "eager_ms": dense_eager["median_ms"],
                "cuda_graph_ms": dense_graph["median_ms"],
                "relative_l2": 0.0,
            }
        )

        weight_energy = weight.float().square().sum(dim=0)
        row_groups = math.ceil(m_size / args.block_m)
        padded_rows = row_groups * args.block_m
        delta = current - cache_base
        padded_delta = F.pad(delta, (0, 0, 0, padded_rows - m_size))
        valid_rows = torch.tensor(
            [
                max(0, min(args.block_m, m_size - group * args.block_m))
                for group in range(row_groups)
            ],
            device=device,
            dtype=torch.float32,
        )
        sample_indices = torch.linspace(
            0,
            args.block_m - 1,
            steps=args.sample_rows,
            device=device,
        ).round().long()
        sampled_valid = torch.stack(
            [(sample_indices < int(count.item())).sum() for count in valid_rows]
        ).float().clamp_min(1.0)
        sample_scale = (valid_rows / sampled_valid).reshape(-1, 1)
        prior_scores = torch.rand((row_groups, k_tiles), device=device)
        previous_scores = torch.rand_like(prior_scores)
        hybrid_weights = summary["hybrid_weights"]

        def full_score_predictor():
            channels = (
                padded_delta.reshape(row_groups, args.block_m, k_size)
                .float()
                .square()
                .sum(dim=1)
                * weight_energy.reshape(1, -1)
            )
            scores = channels.reshape(
                row_groups, k_tiles, args.reuse_bk
            ).sum(dim=2)
            return torch.argsort(scores, dim=1, stable=True)

        def sampled_predictor():
            channels = (
                padded_delta.reshape(row_groups, args.block_m, k_size)
                .index_select(1, sample_indices)
                .float()
                .square()
                .sum(dim=1)
                * sample_scale
                * weight_energy.reshape(1, -1)
            )
            scores = channels.reshape(
                row_groups, k_tiles, args.reuse_bk
            ).sum(dim=2)
            return torch.argsort(scores, dim=1, stable=True)

        def previous_predictor():
            return torch.argsort(previous_scores, dim=1, stable=True)

        def hybrid_predictor():
            channels = (
                padded_delta.reshape(row_groups, args.block_m, k_size)
                .index_select(1, sample_indices)
                .float()
                .square()
                .sum(dim=1)
                * sample_scale
                * weight_energy.reshape(1, -1)
            )
            sampled_scores = channels.reshape(
                row_groups, k_tiles, args.reuse_bk
            ).sum(dim=2)
            scores = (
                hybrid_weights["prior"] * prior_scores
                + hybrid_weights["previous"] * previous_scores
                + hybrid_weights["sampled"] * sampled_scores
            )
            return torch.argsort(scores, dim=1, stable=True)

        predictor_results[shape] = {}
        for name, fn in (
            ("full_score", full_score_predictor),
            ("sampled_current", sampled_predictor),
            ("previous_order_only", previous_predictor),
            ("hybrid_current", hybrid_predictor),
        ):
            predictor_results[shape][name] = {
                "eager": benchmark(fn),
                "cuda_graph": graph_benchmark(fn),
            }

        for ratio in args.reuse_ratios:
            suffix = f"r{int(ratio * 10000):04d}"
            mask_sources = {
                "identity_oracle_scatter": entry["masks"][
                    f"identity_oracle_{suffix}"
                ],
                "identity_step_static_scatter": entry["masks"][
                    f"identity_step_static_{suffix}"
                ],
            }
            reuse_count = math.floor(k_tiles * ratio + 1e-12)
            active_count = k_tiles - reuse_count
            mask_sources["contiguous_suffix"] = torch.zeros(
                (m_tiles, k_tiles), dtype=torch.bool
            )
            if reuse_count:
                mask_sources["contiguous_suffix"][:, :reuse_count] = True

            for source, reuse_mask in mask_sources.items():
                active_ids = active_ids_from_reuse_mask(reuse_mask)
                if active_ids.shape[1] != active_count:
                    raise ValueError("active tile count mismatch")
                if source == "contiguous_suffix":
                    active_ids = contiguous_active_ids(
                        m_tiles, k_tiles, active_count
                    )
                grid = (m_tiles, triton.cdiv(n_size, args.block_n))
                update_grid = (m_tiles, active_count)

                def sparse_path():
                    static_delta_gemm[grid](
                        current,
                        cache,
                        weight,
                        previous_output,
                        active_ids,
                        output,
                        m_size,
                        n_size,
                        k_size,
                        active_k_tiles=active_count,
                        reuse_bk=args.reuse_bk,
                        block_m=args.block_m,
                        block_n=args.block_n,
                        block_k=args.mma_bk,
                        num_warps=4,
                        num_stages=3,
                    )
                    masked_cache_update[update_grid](
                        current,
                        cache,
                        active_ids,
                        m_size,
                        k_size,
                        active_k_tiles=active_count,
                        reuse_bk=args.reuse_bk,
                        block_m=args.block_m,
                        num_warps=4,
                    )
                    return output

                expanded_mask = torch.zeros(
                    (m_tiles, k_tiles), device=device, dtype=torch.bool
                )
                expanded_mask.scatter_(1, active_ids.long(), True)
                expanded = (
                    expanded_mask[:, :, None, None]
                    .expand(-1, -1, args.block_m, args.reuse_bk)
                    .permute(0, 2, 1, 3)
                    .reshape(m_tiles * args.block_m, k_size)[:m_size]
                )
                reference = previous_output + F.linear(
                    (current - cache_base) * expanded,
                    weight,
                )
                cache.copy_(cache_base)
                actual = sparse_path().clone()
                torch.cuda.synchronize()
                error = actual.float() - reference.float()
                relative_l2 = float(
                    (
                        error.square().sum().sqrt()
                        / reference.float().square().sum().sqrt().clamp_min(1e-12)
                    ).item()
                )
                correctness_rows.append(
                    {
                        "shape": shape,
                        "reuse_ratio": ratio,
                        "path": source,
                        "relative_l2": relative_l2,
                        "pass": relative_l2 <= 0.005,
                    }
                )
                cache.copy_(cache_base)
                eager = benchmark(sparse_path)
                cache.copy_(cache_base)
                graph = graph_benchmark(sparse_path)
                hardware_rows.append(
                    {
                        "shape": shape,
                        "role": entry["role"],
                        "reuse_ratio": ratio,
                        "path": source,
                        "eager_ms": eager["median_ms"],
                        "cuda_graph_ms": graph["median_ms"],
                        "relative_l2": relative_l2,
                    }
                )

            start_channel = reuse_count * args.reuse_bk

            def compact_prefix():
                result = previous_output + F.linear(
                    current[:, start_channel:] - cache[:, start_channel:],
                    weight[:, start_channel:],
                )
                cache[:, start_channel:].copy_(current[:, start_channel:])
                return result

            cache.copy_(cache_base)
            compact_eager = benchmark(compact_prefix)
            cache.copy_(cache_base)
            compact_graph = graph_benchmark(compact_prefix)
            hardware_rows.append(
                {
                    "shape": shape,
                    "role": entry["role"],
                    "reuse_ratio": ratio,
                    "path": "producer_native_compact_prefix",
                    "eager_ms": compact_eager["median_ms"],
                    "cuda_graph_ms": compact_graph["median_ms"],
                    "relative_l2": 0.0,
                }
            )

            compact_delta = current[:, start_channel:] - cache_base[:, start_channel:]

            def compact_gemm_only():
                return F.linear(
                    compact_delta,
                    weight[:, start_channel:],
                )

            compact_only_eager = benchmark(compact_gemm_only)
            compact_only_graph = graph_benchmark(compact_gemm_only)
            hardware_rows.append(
                {
                    "shape": shape,
                    "role": entry["role"],
                    "reuse_ratio": ratio,
                    "path": "compact_delta_gemm_only",
                    "eager_ms": compact_only_eager["median_ms"],
                    "cuda_graph_ms": compact_only_graph["median_ms"],
                    "relative_l2": 0.0,
                }
            )

        del current, cache_base, cache, weight, previous_output, output
        torch.cuda.empty_cache()

    first_sample = trace["heldout"][0]["sample_id"]
    group_shapes = Counter()
    for row in trace["heldout"]:
        if row["sample_id"] == first_sample and row["transition"] == 0:
            shape = "{}x{}x{}".format(
                row["rows"], row["width"], row["out_features"]
            )
            group_shapes[shape] += 1
    if sum(group_shapes.values()) != 168:
        raise RuntimeError("expected 168 unique shared groups in request timing model")

    predictor_request_ms = {}
    for strategy in (
        "oracle_dynamic",
        "global_static",
        "step_static",
        "previous_score",
        "sampled_current",
        "hybrid",
    ):
        total = 0.0
        for shape, count in group_shapes.items():
            timings = predictor_results[shape]
            if strategy == "oracle_dynamic":
                per_group = 4 * timings["full_score"]["cuda_graph"]["median_ms"]
            elif strategy in ("global_static", "step_static"):
                per_group = 0.0
            elif strategy == "previous_score":
                per_group = 3 * timings["full_score"]["cuda_graph"]["median_ms"]
            elif strategy == "sampled_current":
                per_group = 4 * timings["sampled_current"]["cuda_graph"]["median_ms"]
            else:
                per_group = (
                    3 * timings["full_score"]["cuda_graph"]["median_ms"]
                    + 4 * timings["hybrid_current"]["cuda_graph"]["median_ms"]
                )
            total += count * per_group
        predictor_request_ms[strategy] = total

    def median_path_ratio(numerator, denominator, ratio):
        values = []
        for shape in artifacts["entries"]:
            left = next(
                row
                for row in hardware_rows
                if row["shape"] == shape
                and row["path"] == numerator
                and (
                    row["reuse_ratio"] == ratio
                    or (numerator == "dense" and row["reuse_ratio"] == 0.0)
                )
            )
            right = next(
                row
                for row in hardware_rows
                if row["shape"] == shape
                and row["path"] == denominator
                and (
                    row["reuse_ratio"] == ratio
                    or (denominator == "dense" and row["reuse_ratio"] == 0.0)
                )
            )
            values.append(left["cuda_graph_ms"] / right["cuda_graph_ms"])
        return float(np.median(values))

    scatter_penalty = {}
    compact_speedup = {}
    compact_gemm_only_speedup = {}
    onchip_speedup = {}
    for ratio in args.reuse_ratios:
        key = str(ratio)
        scatter_penalty[key] = median_path_ratio(
            "identity_oracle_scatter", "contiguous_suffix", ratio
        )
        compact_speedup[key] = median_path_ratio(
            "dense", "producer_native_compact_prefix", ratio
        )
        compact_gemm_only_speedup[key] = median_path_ratio(
            "dense", "compact_delta_gemm_only", ratio
        )
        onchip_speedup[key] = median_path_ratio(
            "dense", "identity_oracle_scatter", ratio
        )

    fragmentation_rows = list(
        csv.DictReader((analysis_dir / "mask_fragmentation.csv").open())
    )
    run_reduction = {}
    for ratio in args.reuse_ratios:
        identity = [
            float(row["active_runs_mean"])
            for row in fragmentation_rows
            if row["strategy"] == "identity_oracle_scatter"
            and math.isclose(float(row["reuse_ratio"]), ratio)
        ]
        prefix = [
            float(row["active_runs_mean"])
            for row in fragmentation_rows
            if row["strategy"] == "local4_microblock16_prefix"
            and math.isclose(float(row["reuse_ratio"]), ratio)
        ]
        run_reduction[str(ratio)] = 1.0 - float(np.mean(prefix)) / float(
            np.mean(identity)
        )

    best_causal = summary["best_causal_strategy"]
    saved_ms = summary["time_projections"][best_causal][
        "linear_time_ceiling_saved_ms"
    ]
    predictor_ms = predictor_request_ms[best_causal]
    overhead_fraction = predictor_ms / max(saved_ms, 1e-30)
    all_correct = all(row["pass"] for row in correctness_rows)
    question_4 = {
        "all_analysis_kernels_correct": all_correct,
        "scatter_over_contiguous_cuda_graph_median": scatter_penalty,
        "active_run_reduction_local4_vs_identity": run_reduction,
        "producer_native_compact_speedup_over_dense": compact_speedup,
        "compact_gemm_only_speedup_over_dense": compact_gemm_only_speedup,
        "current_onchip_scatter_speedup_over_dense": onchip_speedup,
        "best_causal_strategy": best_causal,
        "predictor_cuda_graph_ms_per_request": predictor_ms,
        "pre_overhead_saved_ms_per_request": saved_ms,
        "predictor_overhead_fraction_of_savings": overhead_fraction,
        "scatter_penalty_gate_15pct": scatter_penalty.get("0.25", 0.0) >= 1.15,
        "two_x_fewer_runs_gate": run_reduction.get("0.25", 0.0) >= 0.5,
        "predictor_overhead_gate_20pct": overhead_fraction <= 0.20,
    }
    action_replay = summary.get("action_replay", {}).get(best_causal, {})
    strict_quality = bool(action_replay.get("strict_quality_pass", False))
    net_ceiling_pct = summary["time_projections"][best_causal][
        "graph_compile_wall_ceiling_pct"
    ] * (1.0 - overhead_fraction)
    promotion = {
        "promote_to_production_kernel": bool(
            all_correct
            and strict_quality
            and question_4["predictor_overhead_gate_20pct"]
            and net_ceiling_pct >= 2.0
            and onchip_speedup.get("0.25", 0.0) > 1.0
        ),
        "strict_action_quality_pass": strict_quality,
        "estimated_net_graph_compile_wall_ceiling_pct": net_ceiling_pct,
        "requires_integrated_kernel_measurement": True,
        "reasons": [
            "The compute-only compact GEMM is the upper bound; the fuller compact-prefix proxy remains slower than dense.",
            "The Triton scatter path is an analysis kernel, not a tuned production kernel.",
            "Promotion requires measured integrated end-to-end graph latency.",
        ],
    }
    payload = {
        "schema_version": 1,
        "experiment": "cosmos_measured_reuse_mask_hardware_proxy",
        "gpu": {
            "requested_physical_index": str(args.gpu),
            "name": torch.cuda.get_device_name(0),
            "uuid": str(torch.cuda.get_device_properties(0).uuid),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
        },
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": triton.__version__,
        "dtype": str(dtype),
        "args": vars(args),
        "group_shape_counts": dict(group_shapes),
        "predictor_results": predictor_results,
        "predictor_request_ms": predictor_request_ms,
        "hardware_rows": hardware_rows,
        "correctness": correctness_rows,
        "question_4_hardware": question_4,
        "promotion_decision": promotion,
        "notes": [
            "Weight movement and offline weight reorder are outside timed regions.",
            "Scatter and contiguous paths use the identical Triton delta GEMM and cache-update kernels.",
            "Producer-native compact prefix is an optimistic single-GEMM integration proxy that still includes output addition and cache update.",
            "Compact delta GEMM only excludes output addition and cache update and is the arithmetic-only timing ceiling.",
            "Predictor request time scales isolated per-shape CUDA-Graph medians by 168 shared groups and four transitions.",
        ],
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_csv(target.with_suffix(".csv"), hardware_rows)
    combined = dict(summary)
    combined["question_3_online_prediction"] = {
        **summary["question_3_online_prediction"],
        "overhead_gate_pending_hardware_benchmark": False,
        "predictor_cuda_graph_ms_per_request": predictor_ms,
        "pre_overhead_saved_ms_per_request": saved_ms,
        "predictor_overhead_fraction_of_savings": overhead_fraction,
        "overhead_gate_pass": overhead_fraction <= 0.20,
    }
    combined["question_4_hardware"] = question_4
    combined["promotion_decision"] = promotion
    (analysis_dir / "combined_summary.json").write_text(
        json.dumps(combined, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (analysis_dir / "promotion_decision.json").write_text(
        json.dumps(promotion, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(target),
                "all_correct": all_correct,
                "question_4_hardware": question_4,
                "promotion_decision": promotion,
            },
            indent=2,
        )
    )
    if not all_correct:
        raise RuntimeError("at least one analysis kernel correctness case failed")


if __name__ == "__main__":
    main()
