#!/usr/bin/env python3
"""Benchmark L20X dense GEMM, online gather, and temporal selector primitives."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


SHAPES = (
    (1764, 2048, 2048),
    (1764, 2048, 8192),
    (1764, 8192, 2048),
    (512, 1024, 2048),
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--row-tiles", type=int, nargs="+", default=(16, 32, 64, 128))
    parser.add_argument(
        "--channel-tiles",
        type=int,
        nargs="+",
        default=(16, 32, 64, 128),
    )
    parser.add_argument(
        "--reuse-ratios",
        type=float,
        nargs="+",
        default=(0.125, 0.25, 0.5, 0.75),
    )
    parser.add_argument("--bn-tiles", type=int, nargs="+", default=(64, 128))
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.manual_seed(195)
    device = torch.device("cuda")
    dtype = torch.bfloat16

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
            output = fn()
        torch.cuda.synchronize()
        result = benchmark(graph.replay)
        result["captured_output_shape"] = list(output.shape)
        return result

    def selector(current, cached, bm, bk, reuse, weight_scores):
        rows, width = current.shape
        m_groups = (rows + bm - 1) // bm
        k_groups = (width + bk - 1) // bk
        padded_rows = m_groups * bm
        padded_width = k_groups * bk
        delta = F.pad(
            current - cached,
            (0, padded_width - width, 0, padded_rows - rows),
        )
        tiles = (
            delta.reshape(m_groups, bm, k_groups, bk)
            .permute(0, 2, 1, 3)
            .reshape(m_groups, k_groups, -1)
        )
        scores = tiles.float().square().sum(-1) * weight_scores.reshape(1, -1)
        refresh = max(0, min(k_groups, int(np.ceil(k_groups * (1.0 - reuse)))))
        if refresh == 0:
            mask = torch.zeros_like(scores, dtype=torch.bool)
        elif refresh == k_groups:
            mask = torch.ones_like(scores, dtype=torch.bool)
        else:
            indices = torch.topk(scores, refresh, dim=1, sorted=False).indices
            mask = torch.zeros_like(scores, dtype=torch.bool)
            mask.scatter_(1, indices, True)
        expanded = (
            mask[:, :, None, None]
            .expand(-1, -1, bm, bk)
            .permute(0, 2, 1, 3)
            .reshape(padded_rows, padded_width)
        )
        return (delta * expanded)[:rows, :width]

    results = []
    for m, k, n in SHAPES:
        current = torch.randn((m, k), device=device, dtype=dtype)
        cached = torch.randn((m, k), device=device, dtype=dtype)
        weight = torch.randn((n, k), device=device, dtype=dtype)
        previous_output = torch.randn((m, n), device=device, dtype=dtype)
        permutation = torch.randperm(k, device=device)
        dense = benchmark(lambda: F.linear(current, weight))
        dense_graph = graph_benchmark(lambda: F.linear(current, weight))
        gather = benchmark(lambda: current.index_select(1, permutation))
        gather_graph = graph_benchmark(lambda: current.index_select(1, permutation))
        base = {
            "m": m,
            "k": k,
            "n": n,
            "dense": dense,
            "dense_cuda_graph": dense_graph,
            "online_gather": gather,
            "online_gather_cuda_graph": gather_graph,
        }
        for bm in args.row_tiles:
            for bk in args.channel_tiles:
                padded_k = ((k + bk - 1) // bk) * bk
                channel_energy = weight.float().square().sum(0)
                weight_scores = F.pad(channel_energy, (0, padded_k - k)).reshape(
                    -1, bk
                ).sum(1)
                for reuse in args.reuse_ratios:
                    selector_fn = lambda bm=bm, bk=bk, reuse=reuse, ws=weight_scores: selector(
                        current,
                        cached,
                        bm,
                        bk,
                        reuse,
                        ws,
                    )
                    selector_time = benchmark(selector_fn)
                    selector_graph_time = graph_benchmark(selector_fn)

                    def delta_oracle(
                        bm=bm,
                        bk=bk,
                        reuse=reuse,
                        ws=weight_scores,
                    ):
                        delta = selector(current, cached, bm, bk, reuse, ws)
                        return previous_output + F.linear(delta, weight)

                    delta_time = benchmark(delta_oracle)
                    delta_graph_time = graph_benchmark(delta_oracle)
                    m_groups = (m + bm - 1) // bm
                    k_groups = (k + bk - 1) // bk
                    refreshed = int(np.ceil(k_groups * (1.0 - reuse)))
                    results.append(
                        {
                            **base,
                            "bm": bm,
                            "bn_candidates": list(args.bn_tiles),
                            "bk": bk,
                            "reuse_ratio": reuse,
                            "m_padded": m_groups * bm,
                            "k_padded": k_groups * bk,
                            "m_padding_ratio": (m_groups * bm - m) / m,
                            "physical_tiles": m_groups * k_groups,
                            "refreshed_tiles": m_groups * refreshed,
                            "selector": selector_time,
                            "selector_cuda_graph": selector_graph_time,
                            "dense_delta_oracle": delta_time,
                            "dense_delta_oracle_cuda_graph": delta_graph_time,
                        }
                    )
        del current, cached, weight, previous_output, permutation
        torch.cuda.empty_cache()

    payload = {
        "schema_version": 1,
        "gpu": {
            "requested_physical_index": str(args.gpu),
            "name": torch.cuda.get_device_name(0),
            "uuid": str(torch.cuda.get_device_properties(0).uuid),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        },
        "dtype": str(dtype),
        "warmup": args.warmup,
        "iterations": args.iterations,
        "repetitions": args.repetitions,
        "note": (
            "The selector and delta paths use ordinary dense PyTorch kernels. "
            "They measure gather/selection/reference overhead and CUDA Graph "
            "launch effects, not a block-sparse GEMM speedup."
        ),
        "results": results,
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(target), "rows": len(results), "gpu": payload["gpu"]}))


if __name__ == "__main__":
    main()

