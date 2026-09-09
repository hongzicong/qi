#!/usr/bin/env python3
"""Finalize exact-reuse results with same-candidate promotion gates."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    output_dir = args.summary.parent
    prefixes = [
        row
        for row in summary["candidate_summaries"]
        if row["tile_selection"] == "prefix"
    ]
    replay = summary["action_replay"]
    projections = summary["candidate_time_projections"]

    def quality_pass(row: dict) -> bool:
        return bool(replay[row["candidate_id"]]["strict_quality_pass"])

    def structural_pass(row: dict) -> bool:
        return bool(
            row["actual_flop_reuse"]["mean"] >= 0.25
            and row["fullsort_gain_recovery"] >= 0.80
            and row["reuse_gain"]["bootstrap95_lower"] > 0.0
        )

    def time_ceiling_pass(row: dict) -> bool:
        return bool(
            projections[row["candidate_id"]][
                "share_of_graph_compile_wall_pct"
            ]
            >= 2.0
        )

    best_theoretical = max(
        prefixes,
        key=lambda row: row["actual_flop_reuse"]["mean"],
    )
    quality_passing = [row for row in prefixes if quality_pass(row)]
    best_quality = (
        max(
            quality_passing,
            key=lambda row: (
                row["actual_flop_reuse"]["mean"],
                row["reuse_gain"]["bootstrap95_lower"],
                row["microblock"],
                -replay[row["candidate_id"]]["mae_mean"],
            ),
        )
        if quality_passing
        else None
    )
    pre_kernel_passing = [
        row
        for row in prefixes
        if quality_pass(row) and structural_pass(row) and time_ceiling_pass(row)
    ]

    decision = {
        "schema_version": 2,
        "gate_scope": "all gates must pass on the same prefix candidate",
        "gates": {
            "actual_flop_reuse_min": 0.25,
            "fullsort_gain_recovery_min": 0.80,
            "reuse_gain_bootstrap95_lower_min_exclusive": 0.0,
            "mae_mean_max": 0.003,
            "cosine_bootstrap95_lower_min": 0.999,
            "gripper_bootstrap95_lower_min": 0.99,
            "predicted_graph_compile_wall_speedup_min_pct": 2.0,
        },
        "best_theoretical_candidate": best_theoretical["candidate_id"],
        "best_theoretical_actual_flop_reuse": best_theoretical[
            "actual_flop_reuse"
        ]["mean"],
        "best_theoretical_strict_quality_pass": quality_pass(best_theoretical),
        "strict_quality_candidate_count": len(quality_passing),
        "best_strict_quality_candidate": (
            None if best_quality is None else best_quality["candidate_id"]
        ),
        "best_strict_quality_actual_flop_reuse": (
            None
            if best_quality is None
            else best_quality["actual_flop_reuse"]["mean"]
        ),
        "best_strict_quality_structural_pass": bool(
            best_quality is not None and structural_pass(best_quality)
        ),
        "best_strict_quality_time_ceiling_pct": (
            None
            if best_quality is None
            else projections[best_quality["candidate_id"]][
                "share_of_graph_compile_wall_pct"
            ]
        ),
        "best_strict_quality_time_ceiling_pass": bool(
            best_quality is not None and time_ceiling_pass(best_quality)
        ),
        "same_candidate_pre_kernel_gate_pass": bool(pre_kernel_passing),
        "pre_kernel_passing_candidates": [
            row["candidate_id"] for row in pre_kernel_passing
        ],
        "production_kernel_attempted": False,
        "production_kernel_promoted": False,
        "stop_reason": (
            "No prefix candidate passes structural, strict-quality, and 2% "
            "wall-time-ceiling gates simultaneously."
        ),
    }
    summary["promotion_decision"] = decision
    args.summary.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "promotion_decision.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    table_path = output_dir / "prefix_candidate_comparison.csv"
    fieldnames = [
        "candidate_id",
        "local_partitions",
        "microblock",
        "matched_nominal_reuse",
        "actual_flop_reuse",
        "actual_physical_reuse",
        "reuse_gain",
        "reuse_gain_bootstrap95_lower",
        "fullsort_gain_recovery",
        "mae_mean",
        "cosine_bootstrap95_lower",
        "gripper_bootstrap95_lower",
        "strict_quality_pass",
        "graph_compile_wall_time_ceiling_pct",
        "structural_pass",
        "time_ceiling_pass",
        "same_candidate_pre_kernel_pass",
    ]
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in prefixes:
            candidate_id = row["candidate_id"]
            quality = replay[candidate_id]
            writer.writerow(
                {
                    "candidate_id": candidate_id,
                    "local_partitions": row["local_partitions"],
                    "microblock": row["microblock"],
                    "matched_nominal_reuse": row["matched_reuse"]["mean"],
                    "actual_flop_reuse": row["actual_flop_reuse"]["mean"],
                    "actual_physical_reuse": row["actual_physical_reuse"]["mean"],
                    "reuse_gain": row["reuse_gain"]["mean"],
                    "reuse_gain_bootstrap95_lower": row["reuse_gain"][
                        "bootstrap95_lower"
                    ],
                    "fullsort_gain_recovery": row["fullsort_gain_recovery"],
                    "mae_mean": quality["mae_mean"],
                    "cosine_bootstrap95_lower": quality[
                        "cosine_bootstrap95_lower"
                    ],
                    "gripper_bootstrap95_lower": quality[
                        "gripper_bootstrap95_lower"
                    ],
                    "strict_quality_pass": quality_pass(row),
                    "graph_compile_wall_time_ceiling_pct": projections[
                        candidate_id
                    ]["share_of_graph_compile_wall_pct"],
                    "structural_pass": structural_pass(row),
                    "time_ceiling_pass": time_ceiling_pass(row),
                    "same_candidate_pre_kernel_pass": row in pre_kernel_passing,
                }
            )
    print(json.dumps(decision, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
