#!/usr/bin/env python3
"""Benchmark materialized and on-chip activation reorder on Cosmos GEMMs."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np


SHAPES = (
    (1764, 2048, 2048),
    (1764, 2048, 6144),
    (1764, 2048, 8192),
    (1764, 8192, 2048),
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument(
        "--reuse-ratios",
        type=float,
        nargs="+",
        default=(0.25, 0.375, 0.5),
    )
    parser.add_argument("--block-m", type=int, default=64)
    parser.add_argument("--block-n", type=int, default=64)
    parser.add_argument("--reuse-bk", type=int, default=128)
    parser.add_argument("--mma-bk", type=int, default=32)
    return parser.parse_args()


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
    if args.reuse_bk % args.mma_bk:
        raise ValueError("reuse BK must be divisible by MMA BK")
    if any(not 0.0 <= ratio < 1.0 for ratio in args.reuse_ratios):
        raise ValueError("reuse ratios must be in [0, 1)")
    torch.manual_seed(195)
    device = torch.device("cuda")
    dtype = torch.bfloat16

    @triton.jit
    def onchip_permuted_gemm(
        a_ptr,
        w_ptr,
        permutation_ptr,
        output_ptr,
        m_size: tl.constexpr,
        n_size: tl.constexpr,
        k_size: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(0, k_size, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            source_k = tl.load(
                permutation_ptr + offs_k,
                mask=offs_k < k_size,
                other=0,
            )
            a = tl.load(
                a_ptr + offs_m[:, None] * k_size + source_k[None, :],
                mask=(offs_m[:, None] < m_size) & (offs_k[None, :] < k_size),
                other=0.0,
            )
            w = tl.load(
                w_ptr + offs_n[:, None] * k_size + offs_k[None, :],
                mask=(offs_n[:, None] < n_size) & (offs_k[None, :] < k_size),
                other=0.0,
            )
            accumulator += tl.dot(a, tl.trans(w))
        tl.store(
            output_ptr + offs_m[:, None] * n_size + offs_n[None, :],
            accumulator,
            mask=(offs_m[:, None] < m_size) & (offs_n[None, :] < n_size),
        )

    @triton.jit
    def onchip_static_delta_gemm(
        a_ptr,
        cache_ptr,
        w_ptr,
        previous_output_ptr,
        permutation_ptr,
        active_tiles_ptr,
        output_ptr,
        m_size: tl.constexpr,
        n_size: tl.constexpr,
        k_size: tl.constexpr,
        ACTIVE_K_TILES: tl.constexpr,
        REUSE_BK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        subtiles: tl.constexpr = REUSE_BK // BLOCK_K
        for active_index in range(0, ACTIVE_K_TILES):
            tile_id = tl.load(
                active_tiles_ptr + pid_m * ACTIVE_K_TILES + active_index
            )
            for subtile in range(0, subtiles):
                offs_k = (
                    tile_id * REUSE_BK
                    + subtile * BLOCK_K
                    + tl.arange(0, BLOCK_K)
                )
                source_k = tl.load(
                    permutation_ptr + offs_k,
                    mask=offs_k < k_size,
                    other=0,
                )
                current = tl.load(
                    a_ptr + offs_m[:, None] * k_size + source_k[None, :],
                    mask=(offs_m[:, None] < m_size)
                    & (offs_k[None, :] < k_size),
                    other=0.0,
                )
                cached = tl.load(
                    cache_ptr + offs_m[:, None] * k_size + offs_k[None, :],
                    mask=(offs_m[:, None] < m_size)
                    & (offs_k[None, :] < k_size),
                    other=0.0,
                )
                weight = tl.load(
                    w_ptr + offs_n[:, None] * k_size + offs_k[None, :],
                    mask=(offs_n[:, None] < n_size)
                    & (offs_k[None, :] < k_size),
                    other=0.0,
                )
                accumulator += tl.dot(current - cached, tl.trans(weight))
        previous = tl.load(
            previous_output_ptr
            + offs_m[:, None] * n_size
            + offs_n[None, :],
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
        a_ptr,
        cache_ptr,
        permutation_ptr,
        active_tiles_ptr,
        m_size: tl.constexpr,
        k_size: tl.constexpr,
        ACTIVE_K_TILES: tl.constexpr,
        REUSE_BK: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        active_index = tl.program_id(1)
        tile_id = tl.load(
            active_tiles_ptr + pid_m * ACTIVE_K_TILES + active_index
        )
        linear = tl.arange(0, BLOCK_M * REUSE_BK)
        local_m = linear // REUSE_BK
        local_k = linear % REUSE_BK
        offs_m = pid_m * BLOCK_M + local_m
        offs_k = tile_id * REUSE_BK + local_k
        source_k = tl.load(
            permutation_ptr + offs_k,
            mask=offs_k < k_size,
            other=0,
        )
        mask = (offs_m < m_size) & (offs_k < k_size)
        value = tl.load(
            a_ptr + offs_m * k_size + source_k,
            mask=mask,
            other=0.0,
        )
        tl.store(
            cache_ptr + offs_m * k_size + offs_k,
            value,
            mask=mask,
        )

    def benchmark(fn):
        for _ in range(args.warmup):
            fn()
        torch.cuda.synchronize()
        values = []
        for _ in range(args.repetitions):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.iterations):
                fn()
            end.record()
            end.synchronize()
            values.append(start.elapsed_time(end) / args.iterations)
        return {
            "times_ms": values,
            "median_ms": float(np.median(values)),
            "p25_ms": float(np.quantile(values, 0.25)),
            "p75_ms": float(np.quantile(values, 0.75)),
        }

    def graph_benchmark(fn):
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        torch.cuda.synchronize()
        return benchmark(graph.replay)

    def microblock_permutation(width, block):
        blocks = torch.randperm(width // block, device=device)
        offsets = torch.arange(block, device=device)
        return (blocks[:, None] * block + offsets).reshape(-1)

    results = []
    correctness = []
    for m_size, k_size, n_size in SHAPES:
        if k_size % args.reuse_bk:
            raise ValueError("all K sizes must divide reuse BK")
        current = torch.randn((m_size, k_size), device=device, dtype=dtype)
        cached_original = torch.randn(
            (m_size, k_size),
            device=device,
            dtype=dtype,
        )
        weight = torch.randn((n_size, k_size), device=device, dtype=dtype)
        dense_output = torch.empty((m_size, n_size), device=device, dtype=dtype)
        permutations = {
            "identity": torch.arange(k_size, device=device),
            "arbitrary": torch.randperm(k_size, device=device),
            "microblock16": microblock_permutation(k_size, 16),
            "microblock32": microblock_permutation(k_size, 32),
        }
        dense_fn = lambda: F.linear(current, weight)
        dense = benchmark(dense_fn)
        dense_graph = graph_benchmark(dense_fn)
        for layout, permutation in permutations.items():
            permuted_weight = weight.index_select(1, permutation)
            gathered = current.index_select(1, permutation)
            reference = F.linear(gathered, permuted_weight)

            def materialized():
                return F.linear(
                    current.index_select(1, permutation),
                    permuted_weight,
                )

            grid = (
                triton.cdiv(m_size, args.block_m),
                triton.cdiv(n_size, args.block_n),
            )

            def onchip():
                onchip_permuted_gemm[grid](
                    current,
                    permuted_weight,
                    permutation,
                    dense_output,
                    m_size,
                    n_size,
                    k_size,
                    BLOCK_M=args.block_m,
                    BLOCK_N=args.block_n,
                    BLOCK_K=args.mma_bk,
                    num_warps=4,
                    num_stages=3,
                )
                return dense_output

            actual = onchip().clone()
            torch.cuda.synchronize()
            error = (actual.float() - reference.float()).abs()
            relative_l2 = float(
                (
                    error.square().sum().sqrt()
                    / reference.float().square().sum().sqrt().clamp_min(1e-12)
                ).item()
            )
            correctness.append(
                {
                    "m": m_size,
                    "k": k_size,
                    "n": n_size,
                    "layout": layout,
                    "path": "onchip_dense",
                    "mae": float(error.mean().item()),
                    "max_abs": float(error.max().item()),
                    "relative_l2": relative_l2,
                    "relative_l2_le_0_005": relative_l2 <= 0.005,
                }
            )
            layout_result = {
                "m": m_size,
                "k": k_size,
                "n": n_size,
                "layout": layout,
                "dense": dense,
                "dense_cuda_graph": dense_graph,
                "materialized_gather_gemm": benchmark(materialized),
                "materialized_gather_gemm_cuda_graph": graph_benchmark(
                    materialized
                ),
                "onchip_permuted_gemm": benchmark(onchip),
                "onchip_permuted_gemm_cuda_graph": graph_benchmark(onchip),
                "sparse": [],
            }
            cache = cached_original.index_select(1, permutation).clone()
            previous_output = F.linear(cache, permuted_weight)
            k_tiles = k_size // args.reuse_bk
            m_tiles = triton.cdiv(m_size, args.block_m)
            for reuse_ratio in args.reuse_ratios:
                active_count = math.ceil(k_tiles * (1.0 - reuse_ratio))
                active = torch.arange(
                    k_tiles - active_count,
                    k_tiles,
                    device=device,
                    dtype=torch.int32,
                ).expand(m_tiles, -1).contiguous()
                sparse_output = torch.empty_like(previous_output)
                sparse_grid = (
                    m_tiles,
                    triton.cdiv(n_size, args.block_n),
                )
                update_grid = (m_tiles, active_count)

                def sparse_path():
                    onchip_static_delta_gemm[sparse_grid](
                        current,
                        cache,
                        permuted_weight,
                        previous_output,
                        permutation,
                        active,
                        sparse_output,
                        m_size,
                        n_size,
                        k_size,
                        ACTIVE_K_TILES=active_count,
                        REUSE_BK=args.reuse_bk,
                        BLOCK_M=args.block_m,
                        BLOCK_N=args.block_n,
                        BLOCK_K=args.mma_bk,
                        num_warps=4,
                        num_stages=3,
                    )
                    masked_cache_update[update_grid](
                        current,
                        cache,
                        permutation,
                        active,
                        m_size,
                        k_size,
                        ACTIVE_K_TILES=active_count,
                        REUSE_BK=args.reuse_bk,
                        BLOCK_M=args.block_m,
                        num_warps=4,
                    )
                    return sparse_output

                cache_reference = cached_original.index_select(
                    1,
                    permutation,
                ).clone()
                active_mask = torch.zeros(
                    (m_tiles, k_tiles),
                    device=device,
                    dtype=torch.bool,
                )
                active_mask.scatter_(1, active.to(torch.long), True)
                expanded = (
                    active_mask[:, :, None, None]
                    .expand(-1, -1, args.block_m, args.reuse_bk)
                    .permute(0, 2, 1, 3)
                    .reshape(m_tiles * args.block_m, k_size)[:m_size]
                )
                current_permuted = current.index_select(1, permutation)
                delta = (current_permuted - cache_reference) * expanded
                sparse_reference = previous_output + F.linear(
                    delta,
                    permuted_weight,
                )
                cache.copy_(cache_reference)
                sparse_actual = sparse_path().clone()
                torch.cuda.synchronize()
                sparse_error = (
                    sparse_actual.float() - sparse_reference.float()
                ).abs()
                sparse_relative_l2 = float(
                    (
                        sparse_error.square().sum().sqrt()
                        / sparse_reference.float()
                        .square()
                        .sum()
                        .sqrt()
                        .clamp_min(1e-12)
                    ).item()
                )
                correctness.append(
                    {
                        "m": m_size,
                        "k": k_size,
                        "n": n_size,
                        "layout": layout,
                        "path": f"static_delta_r{reuse_ratio}",
                        "mae": float(sparse_error.mean().item()),
                        "max_abs": float(sparse_error.max().item()),
                        "relative_l2": sparse_relative_l2,
                        "relative_l2_le_0_005": sparse_relative_l2 <= 0.005,
                    }
                )
                cache.copy_(cache_reference)
                sparse_eager = benchmark(sparse_path)
                cache.copy_(cache_reference)
                sparse_graph = graph_benchmark(sparse_path)
                layout_result["sparse"].append(
                    {
                        "reuse_ratio": reuse_ratio,
                        "active_k_tiles": active_count,
                        "total_k_tiles": k_tiles,
                        "eager": sparse_eager,
                        "cuda_graph": sparse_graph,
                    }
                )
            results.append(layout_result)
            del permuted_weight, gathered, reference, cache, previous_output
        del current, cached_original, weight, dense_output
        torch.cuda.empty_cache()

    all_correct = all(
        row["relative_l2_le_0_005"] for row in correctness
    )
    payload = {
        "schema_version": 1,
        "experiment": "cosmos_onchip_activation_reorder",
        "gpu": {
            "requested_physical_index": str(args.gpu),
            "name": torch.cuda.get_device_name(0),
            "uuid": str(torch.cuda.get_device_properties(0).uuid),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        },
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": triton.__version__,
        "dtype": str(dtype),
        "warmup": args.warmup,
        "iterations": args.iterations,
        "repetitions": args.repetitions,
        "block_m": args.block_m,
        "block_n": args.block_n,
        "reuse_bk": args.reuse_bk,
        "mma_bk": args.mma_bk,
        "all_correct": all_correct,
        "correctness": correctness,
        "results": results,
        "notes": [
            "Weight columns are pre-permuted outside the timed region.",
            "On-chip paths never materialize a globally reordered activation.",
            "Static delta timing includes the delta GEMM and masked cache update.",
            "This is an isolated analysis kernel, not a production integration.",
        ],
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(target),
                "rows": len(results),
                "correctness_rows": len(correctness),
                "all_correct": all_correct,
                "gpu": payload["gpu"],
            },
            indent=2,
        )
    )
    if not all_correct:
        raise RuntimeError("at least one Triton correctness case failed")


if __name__ == "__main__":
    main()
