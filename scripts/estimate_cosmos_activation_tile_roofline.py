#!/usr/bin/env python3
"""Estimate shape-aware Cosmos activation-tile roofline savings."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-summary", required=True)
    parser.add_argument("--linear-shapes", required=True)
    parser.add_argument("--roofline", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def classify(name: str) -> str:
    if name.endswith(".mlp.layer1"):
        return "ffn_w1"
    if name.endswith(".mlp.layer2"):
        return "ffn_w2"
    if ".self_attn." in name:
        return "self_o" if name.endswith(".output_proj") else "self_qkv"
    if ".cross_attn." in name:
        if name.endswith(".q_proj"):
            return "cross_q"
        if name.endswith(".output_proj"):
            return "cross_o"
        return "cross_kv"
    if ".adaln_modulation_" in name:
        return "adaln_in" if name.endswith(".1") else "adaln_out"
    if ".t_embedder." in name:
        return "time_mlp"
    if ".x_embedder." in name:
        return "x_embed"
    if ".final_layer." in name:
        if ".adaln_modulation." in name:
            return "adaln_in" if name.endswith(".1") else "adaln_out"
        return "final_linear"
    return "other"


def nearest_throughput(shape, measured):
    m, k, n = shape
    exact = measured.get(shape)
    if exact is not None:
        return exact
    key = min(
        measured,
        key=lambda candidate: sum(
            abs(a - b) / max(a, b) for a, b in zip(shape, candidate)
        ),
    )
    return measured[key]


def main():
    args = parse_args()
    with Path(args.candidate_summary).open("r", encoding="utf-8") as handle:
        report = json.load(handle)
    with Path(args.roofline).open("r", encoding="utf-8") as handle:
        roofline = json.load(handle)
    measured = {
        (row["m"], row["k"], row["n"]): row["effective_tflops"] * 1e12
        for row in roofline["gemms"]
    }
    bandwidth = roofline["device_copy"]["effective_bandwidth_gbps"] * 1e9
    shape_rows = []
    with Path(args.linear_shapes).open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            dims = [int(value) for value in row["input_shape"].split("x")]
            rows = 1
            for value in dims[:-1]:
                rows *= value
            k = dims[-1]
            calls = float(row["calls_per_request"])
            flops = float(row["flops_per_request"])
            n = round(flops / (2.0 * rows * k * calls))
            shape_rows.append(
                {
                    "role": classify(row["module"]),
                    "m": rows,
                    "k": k,
                    "n": n,
                    "calls": calls,
                    "flops": flops,
                }
            )

    results = []
    wall_ms = report["theory_inputs"]["wall_ms"]
    for candidate in report["candidates"]:
        role_ratios = {
            role: values["active_tile_ratio"]
            for role, values in candidate["activation_tiles"]["by_role"].items()
        }
        dense_seconds = 0.0
        sparse_seconds = 0.0
        dense_compute_seconds = 0.0
        dense_memory_seconds = 0.0
        for row in shape_rows:
            ratio = role_ratios.get(row["role"])
            if ratio is None:
                continue
            throughput = nearest_throughput((row["m"], row["k"], row["n"]), measured)
            element_bytes = 2.0
            dense_bytes = (
                row["m"] * row["k"]
                + row["k"] * row["n"]
                + row["m"] * row["n"]
            ) * element_bytes * row["calls"]
            sparse_bytes = (
                row["m"] * row["k"]
                + ratio * row["k"] * row["n"]
                + row["m"] * row["n"]
            ) * element_bytes * row["calls"]
            dense_compute = row["flops"] / throughput
            dense_memory = dense_bytes / bandwidth
            sparse_compute = ratio * row["flops"] / throughput
            sparse_memory = sparse_bytes / bandwidth
            dense_compute_seconds += dense_compute
            dense_memory_seconds += dense_memory
            dense_seconds += max(dense_compute, dense_memory)
            sparse_seconds += max(sparse_compute, sparse_memory)
        metadata_bytes = candidate["activation_tiles"]["bitmask_bytes"]
        metadata_seconds = 2.0 * metadata_bytes / bandwidth
        sparse_seconds += metadata_seconds
        saved_ms = max(0.0, (dense_seconds - sparse_seconds) * 1000.0)
        results.append(
            {
                "candidate_id": candidate["candidate_id"],
                "dense_roofline_ms": dense_seconds * 1000.0,
                "sparse_roofline_ms": sparse_seconds * 1000.0,
                "metadata_read_write_ms": metadata_seconds * 1000.0,
                "ideal_saved_ms": saved_ms,
                "shape_aware_roofline_e2e_pct": 100.0 * saved_ms / wall_ms,
                "dense_compute_bound": dense_compute_seconds >= dense_memory_seconds,
                "assumptions": (
                    "Uses measured effective throughput for each exact representative GEMM "
                    "shape; sparse scoring reads the full activation, weight traffic scales "
                    "with active tiles, output traffic stays dense, bitmask is written and "
                    "read once, scoring arithmetic and scheduling overhead are omitted."
                ),
            }
        )
    payload = {
        "schema_version": 1,
        "candidate_summary": str(Path(args.candidate_summary)),
        "linear_shapes": str(Path(args.linear_shapes)),
        "roofline": str(Path(args.roofline)),
        "bandwidth_bytes_per_second": bandwidth,
        "wall_ms": wall_ms,
        "candidates": results,
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
