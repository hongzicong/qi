#!/usr/bin/env python3
"""Measure local BF16 GEMM throughput and device-copy bandwidth on one GPU."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--copy-mib", type=int, default=512)
    return parser.parse_args()


def event_time_ms(torch, operation, warmup, iterations, repetitions):
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    values = []
    for _ in range(repetitions):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            operation()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) / iterations)
    return values


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = torch.device("cuda:0")
    shapes = [
        (1764, 2048, 2048),
        (1764, 2048, 8192),
        (1764, 8192, 2048),
        (512, 1024, 2048),
        (9, 2048, 8192),
    ]
    gemms = []
    for m, k, n in shapes:
        left = torch.randn((m, k), device=device, dtype=torch.bfloat16)
        right = torch.randn((k, n), device=device, dtype=torch.bfloat16)
        operation = lambda left=left, right=right: torch.mm(left, right)
        times = event_time_ms(
            torch, operation, args.warmup, args.iterations, args.repetitions
        )
        median_ms = statistics.median(times)
        gemms.append(
            {
                "m": m,
                "k": k,
                "n": n,
                "times_ms": times,
                "median_ms": median_ms,
                "effective_tflops": 2.0 * m * k * n / (median_ms * 1e9),
            }
        )
        del left, right

    elements = args.copy_mib * 1024 * 1024 // 2
    source = torch.empty(elements, device=device, dtype=torch.bfloat16)
    destination = torch.empty_like(source)
    copy_times = event_time_ms(
        torch,
        lambda: destination.copy_(source),
        args.warmup,
        args.iterations,
        args.repetitions,
    )
    copy_median_ms = statistics.median(copy_times)
    transferred_bytes = 2 * elements * source.element_size()
    copy_gbps = transferred_bytes / (copy_median_ms * 1e6)
    properties = torch.cuda.get_device_properties(0)
    payload = {
        "schema_version": 1,
        "gpu": {
            "requested_physical_index": str(args.gpu),
            "name": torch.cuda.get_device_name(0),
            "uuid": str(properties.uuid),
            "total_memory_bytes": properties.total_memory,
        },
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "dtype": "torch.bfloat16",
        "warmup": args.warmup,
        "iterations": args.iterations,
        "repetitions": args.repetitions,
        "gemms": gemms,
        "effective_compute_ceiling_tflops": max(
            result["effective_tflops"] for result in gemms
        ),
        "device_copy": {
            "payload_mib": args.copy_mib,
            "traffic_convention": "source read plus destination write",
            "times_ms": copy_times,
            "median_ms": copy_median_ms,
            "effective_bandwidth_gbps": copy_gbps,
        },
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
