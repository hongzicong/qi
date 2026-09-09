#!/usr/bin/env python3
"""Combine Cosmos concentration and on-chip microbenchmark evidence."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structural-summary", required=True)
    parser.add_argument("--curves", required=True)
    parser.add_argument("--microbenchmark", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def bootstrap_lower(values, *, seed=195, resamples=10_000):
    array = np.asarray(values, dtype=np.float64)
    if array.size == 1:
        return float(array[0])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(resamples, array.size))
    return float(np.quantile(array[indices].mean(axis=1), 0.05))


def percentile_summary(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def load_curves(path):
    curves = defaultdict(dict)
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (
                row["candidate_id"],
                int(row["channel_tile"]),
                int(row["task_id"]),
            )
            curves[key][float(row["reuse_ratio"])] = float(
                row["reused_energy_fraction"]
            )
    return curves


def matched_reuse(curve, limit):
    return max(
        (ratio for ratio, loss in curve.items() if loss <= limit + 1e-15),
        default=0.0,
    )


def structural_sensitivity(structural, curves):
    candidate_ids = [
        row["candidate_id"] for row in structural["candidate_summaries"]
    ]
    channel_tiles = sorted({key[1] for key in curves})
    task_ids = sorted({key[2] for key in curves})
    rows = []
    for channel_tile in channel_tiles:
        limits = {
            task_id: curves[("CTC0_identity", channel_tile, task_id)][0.25]
            for task_id in task_ids
        }
        identity_matched = {
            task_id: matched_reuse(
                curves[("CTC0_identity", channel_tile, task_id)],
                limits[task_id],
            )
            for task_id in task_ids
        }
        fullsort_matched = {
            task_id: matched_reuse(
                curves[("CTC1_weighted_fullsort", channel_tile, task_id)],
                limits[task_id],
            )
            for task_id in task_ids
        }
        fullsort_gain = np.mean(
            [
                fullsort_matched[task_id] / identity_matched[task_id] - 1.0
                for task_id in task_ids
            ]
        )
        for candidate_id in candidate_ids:
            matched = [
                matched_reuse(
                    curves[(candidate_id, channel_tile, task_id)],
                    limits[task_id],
                )
                for task_id in task_ids
            ]
            gains = [
                value / identity_matched[task_id] - 1.0
                for value, task_id in zip(matched, task_ids)
            ]
            mean_gain = float(np.mean(gains))
            rows.append(
                {
                    "candidate_id": candidate_id,
                    "channel_tile": channel_tile,
                    "matched_reuse": percentile_summary(matched),
                    "reuse_gain": {
                        **percentile_summary(gains),
                        "bootstrap95_lower": bootstrap_lower(gains),
                    },
                    "fullsort_gain_recovery": (
                        mean_gain / fullsort_gain if fullsort_gain > 0 else 0.0
                    ),
                }
            )
    return rows


def hardware_summary(structural, microbenchmark):
    best = structural["best_microblock"]
    layout = f"microblock{best['microblock']}"
    matched_ratio = float(best["matched_reuse"]["mean"])
    selected = [
        row for row in microbenchmark["results"] if row["layout"] == layout
    ]
    ratios = sorted(
        {float(row["reuse_ratio"]) for item in selected for row in item["sparse"]}
    )
    lower = max((ratio for ratio in ratios if ratio <= matched_ratio), default=None)
    upper = min((ratio for ratio in ratios if ratio >= matched_ratio), default=None)
    per_shape = []
    for item in selected:
        dense = float(item["dense_cuda_graph"]["median_ms"])
        materialized = float(
            item["materialized_gather_gemm_cuda_graph"]["median_ms"]
        )
        onchip = float(item["onchip_permuted_gemm_cuda_graph"]["median_ms"])
        sparse = {}
        for row in item["sparse"]:
            ratio = float(row["reuse_ratio"])
            elapsed = float(row["cuda_graph"]["median_ms"])
            sparse[str(ratio)] = {
                "median_ms": elapsed,
                "speedup_vs_dense": dense / elapsed,
                "slowdown_vs_dense": elapsed / dense,
            }
        per_shape.append(
            {
                "m": item["m"],
                "k": item["k"],
                "n": item["n"],
                "dense_cuda_graph_ms": dense,
                "materialized_cuda_graph_ms": materialized,
                "materialized_slowdown": materialized / dense,
                "onchip_dense_cuda_graph_ms": onchip,
                "onchip_dense_slowdown": onchip / dense,
                "static_delta": sparse,
            }
        )

    def median_field(field):
        return float(np.median([row[field] for row in per_shape]))

    aggregate = {
        "materialized_slowdown_median": median_field("materialized_slowdown"),
        "onchip_dense_slowdown_median": median_field("onchip_dense_slowdown"),
        "static_delta_slowdown_median": {},
    }
    for ratio in ratios:
        aggregate["static_delta_slowdown_median"][str(ratio)] = float(
            np.median(
                [row["static_delta"][str(ratio)]["slowdown_vs_dense"] for row in per_shape]
            )
        )

    upper_speedups = (
        [row["static_delta"][str(upper)]["speedup_vs_dense"] for row in per_shape]
        if upper is not None
        else []
    )
    hardware_economic = bool(
        microbenchmark["all_correct"]
        and upper_speedups
        and min(upper_speedups) > 1.0
    )
    max_static_relative_l2 = max(
        row["relative_l2"]
        for row in microbenchmark["correctness"]
        if row["layout"] == layout and row["path"].startswith("static_delta")
    )
    return {
        "layout": layout,
        "matched_reuse_ratio": matched_ratio,
        "bracketing_measured_reuse_ratios": [lower, upper],
        "correctness_all_pass": bool(microbenchmark["all_correct"]),
        "max_static_relative_l2": float(max_static_relative_l2),
        "per_shape": per_shape,
        "aggregate": aggregate,
        "hardware_economic": hardware_economic,
        "criterion": (
            "At the first measured reuse ratio not below matched reuse, every "
            "representative shape must beat its dense CUDA-Graph baseline."
        ),
        "scope": (
            "Diagnostic for this analysis kernel only; failure does not prove "
            "that a production CUTLASS/TMA kernel is impossible."
        ),
    }


def write_sensitivity_csv(path, rows):
    fields = [
        "candidate_id",
        "channel_tile",
        "matched_reuse_mean",
        "reuse_gain_mean",
        "reuse_gain_bootstrap95_lower",
        "fullsort_gain_recovery",
    ]
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "candidate_id": row["candidate_id"],
                    "channel_tile": row["channel_tile"],
                    "matched_reuse_mean": row["matched_reuse"]["mean"],
                    "reuse_gain_mean": row["reuse_gain"]["mean"],
                    "reuse_gain_bootstrap95_lower": row["reuse_gain"][
                        "bootstrap95_lower"
                    ],
                    "fullsort_gain_recovery": row["fullsort_gain_recovery"],
                }
            )


def main():
    args = parse_args()
    structural = json.loads(Path(args.structural_summary).read_text())
    microbenchmark = json.loads(Path(args.microbenchmark).read_text())
    curves = load_curves(args.curves)
    sensitivity = structural_sensitivity(structural, curves)
    hardware = hardware_summary(structural, microbenchmark)
    decision = {
        "structural_pass": bool(structural["promotion_decision"]["structural_pass"]),
        "hardware_economic": hardware["hardware_economic"],
        "action_quality_is_diagnostic": True,
        "production_kernel_promoted": False,
        "ncu_profile_run": False,
        "ncu_skip_reason": (
            "The preregistered structural gate failed, so CTC5 and its "
            "representative Nsight Compute promotion profile were not started."
        ),
    }
    payload = {
        "schema_version": 1,
        "experiment": "cosmos_temporal_concentration_combined_summary",
        "structural": {
            "best_microblock": structural["best_microblock"],
            "weighted_fullsort": next(
                row
                for row in structural["candidate_summaries"]
                if row["candidate_id"] == "CTC1_weighted_fullsort"
            ),
            "time_projection": structural["time_projection"],
            "action_replay": structural["action_replay"],
            "sensitivity": sensitivity,
        },
        "hardware": hardware,
        "decision": decision,
        "sources": {
            "structural_summary": str(Path(args.structural_summary)),
            "curves": str(Path(args.curves)),
            "microbenchmark": str(Path(args.microbenchmark)),
        },
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_path = output_dir / "combined_summary.json"
    decision_path = output_dir / "combined_promotion_decision.json"
    sensitivity_path = output_dir / "bk_sensitivity.csv"
    combined_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    decision_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    write_sensitivity_csv(sensitivity_path, sensitivity)
    print(
        json.dumps(
            {
                "combined_summary": str(combined_path),
                "promotion_decision": str(decision_path),
                "bk_sensitivity": str(sensitivity_path),
                "decision": decision,
                "hardware_aggregate": hardware["aggregate"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
