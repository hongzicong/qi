#!/usr/bin/env python3
"""Freeze layer-specific Cosmos temporal-reuse policies from calibration rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


DELTA_ROLES = {
    "ffn_w1",
    "ffn_w2",
    "self_qkv",
    "self_o",
    "cross_q",
    "cross_o",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-candidate", required=True)
    parser.add_argument(
        "--target-average-reuse",
        type=float,
        nargs="+",
        default=(0.25, 0.35, 0.45),
    )
    parser.add_argument("--selected-layer-reuse", type=float, default=0.5)
    parser.add_argument("--row-tile", type=int, default=128)
    parser.add_argument("--channel-tile", type=int, default=128)
    parser.add_argument("--scorer", default="weighted_delta_l2")
    parser.add_argument(
        "--exact-cross-kv",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def load_groups(path: Path, source_candidate: str) -> list[dict]:
    grouped: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if (
                row["candidate_id"] != source_candidate
                or row["permutation"] != "none"
                or row["role"] not in DELTA_ROLES
                or row["denoise_step"] == 0
            ):
                continue
            group_name = row.get("shared_group") or row["module"]
            group = grouped.setdefault(
                group_name,
                {
                    "group": group_name,
                    "modules": set(),
                    "roles": set(),
                    "logical_flops": 0.0,
                    "saved_flops": 0.0,
                    "weighted_error": 0.0,
                },
            )
            group["modules"].add(row["module"])
            group["roles"].add(row["role"])
            logical = float(row["logical_flops"])
            group["logical_flops"] += logical
            group["saved_flops"] += float(row["ideal_saved_flops"])
            group["weighted_error"] += float(row["output_relative_l2"]) * logical

    result = []
    for group in grouped.values():
        if group["saved_flops"] <= 0:
            continue
        group["modules"] = sorted(group["modules"])
        group["roles"] = sorted(group["roles"])
        group["mean_output_relative_l2"] = (
            group["weighted_error"] / group["logical_flops"]
        )
        # The score is a calibration-only quality cost per saved FLOP.  It is
        # used for ordering, not interpreted as an end-to-end error model.
        group["score"] = group["weighted_error"] / group["saved_flops"]
        result.append(group)
    if not result:
        raise RuntimeError(
            f"no post-warmup rows found for calibration candidate {source_candidate}"
        )
    return sorted(result, key=lambda row: (row["score"], row["group"]))


def choose_groups(groups: list[dict], target_average_reuse: float) -> list[dict]:
    total_post_flops = sum(group["logical_flops"] for group in groups)
    target_saved = target_average_reuse * total_post_flops
    chosen = []
    saved = 0.0
    for group in groups:
        if saved >= target_saved:
            break
        chosen.append(group)
        saved += group["saved_flops"]
    return chosen


def main() -> None:
    args = parse_args()
    if not 0.0 < args.selected_layer_reuse <= 1.0:
        raise ValueError("selected-layer-reuse must be in (0, 1]")
    for ratio in args.target_average_reuse:
        if not 0.0 < ratio <= args.selected_layer_reuse:
            raise ValueError(
                "each target-average-reuse must be in (0, selected-layer-reuse]"
            )

    calibration_dir = Path(args.calibration_dir)
    layer_path = calibration_dir / "layer_step_metrics.jsonl"
    summary_path = calibration_dir / "summary.json"
    groups = load_groups(layer_path, args.source_candidate)
    with summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    theory = summary["theory_inputs"]
    calibration_sample_count = len(summary["sample_manifest"])
    if calibration_sample_count < 1:
        raise RuntimeError("calibration summary has no samples")
    source_sha256 = hashlib.sha256(layer_path.read_bytes()).hexdigest()
    total_post_flops = sum(group["logical_flops"] for group in groups)
    exact_saved = 0.0
    if args.exact_cross_kv:
        exact_saved = 0.8 * float(theory["role_flops"]["cross_kv"])

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for target in args.target_average_reuse:
        chosen = choose_groups(groups, target)
        module_ratios = {
            module: args.selected_layer_reuse
            for group in chosen
            for module in group["modules"]
        }
        selected_saved = sum(group["saved_flops"] for group in chosen)
        selected_saved_per_request = selected_saved / calibration_sample_count
        realized_average = selected_saved / total_post_flops
        role_counts = Counter(
            role for group in chosen for role in group["roles"]
        )
        candidate_id = (
            f"CTR4_adaptive_r{int(round(target * 10000)):04d}"
            f"_sel{int(round(args.selected_layer_reuse * 10000)):04d}"
            f"_b{args.row_tile}k{args.channel_tile}"
        )
        payload = {
            "schema_version": 1,
            "candidate_id": candidate_id,
            "policy_type": "calibration_local_error_grouped_layer_selection",
            "source_candidate": args.source_candidate,
            "source_layer_metrics": str(layer_path),
            "source_layer_metrics_sha256": source_sha256,
            "target_average_reuse": target,
            "realized_average_reuse": realized_average,
            "selected_layer_reuse": args.selected_layer_reuse,
            "selected_group_count": len(chosen),
            "total_group_count": len(groups),
            "selected_module_count": len(module_ratios),
            "selected_group_role_counts": dict(sorted(role_counts.items())),
            "calibration_sample_count": calibration_sample_count,
            "predicted_delta_saved_flops_per_request": selected_saved_per_request,
            "predicted_exact_cross_kv_saved_flops": exact_saved,
            "predicted_arithmetic_ceiling_pct": 100.0
            * (selected_saved_per_request + exact_saved)
            / float(theory["supported_total_flops"]),
            "row_tile": args.row_tile,
            "channel_tile": args.channel_tile,
            "scorer": args.scorer,
            "exact_cross_kv": args.exact_cross_kv,
            "module_reuse_ratios": module_ratios,
        }
        path = output_dir / f"{candidate_id}.json"
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        manifest.append({**payload, "module_reuse_ratios": None, "path": str(path)})
        print(
            json.dumps(
                {
                    "candidate_id": candidate_id,
                    "realized_average_reuse": realized_average,
                    "selected_groups": len(chosen),
                    "selected_modules": len(module_ratios),
                    "predicted_arithmetic_ceiling_pct": payload[
                        "predicted_arithmetic_ceiling_pct"
                    ],
                    "path": str(path),
                },
                ensure_ascii=False,
            )
        )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
