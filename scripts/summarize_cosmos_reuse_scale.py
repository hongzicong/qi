#!/usr/bin/env python3
"""Summarize focused 500/1500-episode Cosmos3 reuse scaling runs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from summarize_cosmos_reuse_granularity import (
    episode_allocation_means,
    episode_query_means,
    exact_binomial_ci,
    load_condition,
)


CONDITIONS = ("dense", "linear_call_r95", "tile_r95", "element_r95")
LABELS = {
    "dense": "Dense",
    "linear_call_r95": "Linear call 95%",
    "tile_r95": "BM128×BK128 tile 95%",
    "element_r95": "Element 95%",
}
COLORS = {
    "dense": "#666666",
    "linear_call_r95": "#D55E00",
    "tile_r95": "#009E73",
    "element_r95": "#CC79A7",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Repeat for each seed, for example seed195=/path/to/run.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-episodes-per-run", type=int, default=500)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=195)
    parser.add_argument(
        "--flops-metadata",
        type=Path,
        default=Path(
            "evaluate_results/inference_flops/20260814_l20x_task0/"
            "cosmos_policy/flops_metadata.json"
        ),
    )
    return parser.parse_args()


def parse_run_spec(value: str) -> tuple[str, Path]:
    label, separator, raw_path = value.partition("=")
    if not separator or not label.strip() or not raw_path.strip():
        raise ValueError(f"invalid --run {value!r}; expected LABEL=PATH")
    return label.strip(), Path(raw_path).expanduser().resolve()


def hierarchical_bootstrap_ci(
    values: dict[str, float],
    strata: dict[str, tuple[str, int]],
    *,
    samples: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    if set(values) != set(strata):
        raise ValueError("values and strata keys do not match")
    by_seed: defaultdict[str, defaultdict[int, list[str]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for key in sorted(values):
        seed, task = strata[key]
        by_seed[str(seed)][int(task)].append(key)
    seeds = sorted(by_seed)
    if not seeds:
        raise ValueError("cannot bootstrap empty values")
    estimates = np.empty(samples, dtype=np.float64)
    for iteration in range(samples):
        sampled = []
        for seed_index in rng.integers(0, len(seeds), size=len(seeds)):
            seed = seeds[int(seed_index)]
            tasks = sorted(by_seed[seed])
            for task_index in rng.integers(0, len(tasks), size=len(tasks)):
                task = tasks[int(task_index)]
                keys = by_seed[seed][task]
                indices = rng.integers(0, len(keys), size=len(keys))
                sampled.extend(values[keys[int(index)]] for index in indices)
        estimates[iteration] = float(np.mean(sampled))
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


def paired_comparison(
    left_name: str,
    left: dict[str, bool],
    right_name: str,
    right: dict[str, bool],
    strata: dict[str, tuple[str, int]],
    *,
    samples: int,
    rng: np.random.Generator,
) -> dict:
    if set(left) != set(right):
        raise ValueError(f"{left_name} and {right_name} episode keys do not match")
    values = {
        key: float(bool(right[key])) - float(bool(left[key])) for key in left
    }
    low, high = hierarchical_bootstrap_ci(
        values, strata, samples=samples, rng=rng
    )
    left_only = sum(bool(left[key]) and not bool(right[key]) for key in left)
    right_only = sum(not bool(left[key]) and bool(right[key]) for key in left)
    discordant = left_only + right_only
    pvalue = (
        1.0
        if discordant == 0
        else float(
            binomtest(
                min(left_only, right_only),
                discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
    )
    return {
        "comparison": f"{right_name}-minus-{left_name}",
        "left": left_name,
        "right": right_name,
        "episodes": len(left),
        "success_delta": float(np.mean(list(values.values()))),
        "success_delta_ci_low": low,
        "success_delta_ci_high": high,
        "left_only_successes": int(left_only),
        "right_only_successes": int(right_only),
        "mcnemar_exact_pvalue": pvalue,
        "ci_contains_zero": bool(low <= 0.0 <= high),
    }


def stage_decision(pairwise: list[dict], run_count: int) -> dict:
    primary_names = {
        "linear_call_r95-minus-tile_r95",
        "linear_call_r95-minus-element_r95",
    }
    primary = [row for row in pairwise if row["comparison"] in primary_names]
    if len(primary) != 2:
        raise ValueError("missing primary Linear-vs-Tile/Element comparisons")
    uncertain = [row["comparison"] for row in primary if row["ci_contains_zero"]]
    dense = next(
        row
        for row in pairwise
        if row["comparison"] == "linear_call_r95-minus-dense"
    )
    superiority = (
        all(row["success_delta_ci_low"] > 0.0 for row in primary)
        and dense["success_delta_ci_low"] >= -0.05
    )
    return {
        "run_count": int(run_count),
        "stage": "A" if run_count == 1 else "B",
        "additional_seeds_required": bool(run_count == 1 and uncertain),
        "trigger_comparisons": uncertain,
        "linear_superiority_supported": bool(superiority),
        "stop_after_current_stage": bool(run_count > 1 or not uncertain),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _condition_vectors(loaded: dict, run_labels: list[str], condition: str):
    success = {}
    metrics: defaultdict[str, dict[str, float]] = defaultdict(dict)
    strata = {}
    for run_label in run_labels:
        data = loaded[run_label][condition]
        for episode_key, episode in data["episodes"].items():
            key = f"{run_label}:{episode_key}"
            success[key] = bool(episode["success"])
            strata[key] = (run_label, int(episode["task_id"]))
        if condition != "dense":
            for metric in ("continuous_mae", "continuous_rmse", "continuous_cosine"):
                values = episode_query_means(data, metric)
                for episode_key, value in values.items():
                    metrics[metric][f"{run_label}:{episode_key}"] = value
    return success, dict(metrics), strata


def _allocation_mean(loaded: dict, run_labels: list[str], condition: str, field: str) -> float:
    values = []
    for label in run_labels:
        values.extend(episode_allocation_means(loaded[label][condition], field).values())
    return float(np.mean(values))


def _markdown(rows: list[dict], pairwise: list[dict], decision: dict) -> str:
    result = [
        "# Cosmos3 Linear-95 sample scaling",
        "",
        "## Condition results",
        "",
        "| Condition | Episodes | Success | 95% CI | Action MAE | Physical supported-FLOPs saving |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        result.append(
            f"| {LABELS[row['condition']]} | {row['episodes']} | "
            f"{row['success_rate']:.2%} | "
            f"[{row['success_ci_low']:.2%}, {row['success_ci_high']:.2%}] | "
            f"{row['continuous_mae']:.6f} | "
            f"{row['estimated_full_supported_physical_flops_saving']:.2%} |"
        )
    result.extend(
        [
            "",
            "## Paired success comparisons",
            "",
            "| Comparison | Delta | 95% CI | Left only | Right only | McNemar p | CI contains 0 |",
            "|---|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for row in pairwise:
        result.append(
            f"| {row['comparison']} | {row['success_delta']:+.2%} | "
            f"[{row['success_delta_ci_low']:+.2%}, "
            f"{row['success_delta_ci_high']:+.2%}] | "
            f"{row['left_only_successes']} | {row['right_only_successes']} | "
            f"{row['mcnemar_exact_pvalue']:.6f} | "
            f"{'yes' if row['ci_contains_zero'] else 'no'} |"
        )
    result.extend(
        [
            "",
            "## Stage decision",
            "",
            "```json",
            json.dumps(decision, indent=2, ensure_ascii=False),
            "```",
            "",
        ]
    )
    return "\n".join(result)


def _plot(path: Path, rows: list[dict]) -> None:
    labels = [LABELS[row["condition"]] for row in rows]
    x = np.arange(len(rows))
    success = np.asarray([row["success_rate"] * 100 for row in rows])
    success_low = np.asarray([row["success_ci_low"] * 100 for row in rows])
    success_high = np.asarray([row["success_ci_high"] * 100 for row in rows])
    mae = np.asarray([row["continuous_mae"] for row in rows])
    mae_low = np.asarray([row["continuous_mae_ci_low"] for row in rows])
    mae_high = np.asarray([row["continuous_mae_ci_high"] for row in rows])
    colors = [COLORS[row["condition"]] for row in rows]
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(8.2, 7.0), sharex=True)
    top.bar(x, success, color=colors, alpha=0.9)
    top.errorbar(x, success, yerr=np.vstack((success-success_low, success_high-success)), fmt="none", color="black", capsize=4)
    top.set_ylabel("Closed-loop success (%)")
    top.set_ylim(max(0.0, float(success_low.min()) - 2.0), 100.5)
    bottom.bar(x, mae, color=colors, alpha=0.9)
    bottom.errorbar(x, mae, yerr=np.vstack((mae-mae_low, mae_high-mae)), fmt="none", color="black", capsize=4)
    bottom.axhline(0.003, color="#555555", linestyle="--", label="MAE gate (0.003)")
    bottom.set_ylabel("Action MAE vs. dense")
    bottom.set_xticks(x, labels, rotation=12, ha="right")
    bottom.legend()
    top.grid(axis="y", alpha=0.2)
    bottom.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.expected_episodes_per_run <= 0 or args.bootstrap_samples <= 0:
        raise ValueError("episode and bootstrap counts must be positive")
    run_specs = [parse_run_spec(value) for value in args.run]
    run_labels = [label for label, _path in run_specs]
    if len(set(run_labels)) != len(run_labels):
        raise ValueError("--run labels must be unique")
    loaded = {
        label: {
            condition: load_condition(path / condition, args.expected_episodes_per_run)
            for condition in CONDITIONS
        }
        for label, path in run_specs
    }
    for label in run_labels:
        hashes = {
            loaded[label][condition]["manifest"]["episode_manifest_sha256"]
            for condition in CONDITIONS
        }
        if len(hashes) != 1:
            raise RuntimeError(f"{label} conditions do not share an episode manifest")
    flops = json.loads(args.flops_metadata.read_text(encoding="utf-8"))
    supported_total = float(flops["deterministic_totals"]["supported_total_flops"])
    rng = np.random.default_rng(args.bootstrap_seed)
    vectors = {
        condition: _condition_vectors(loaded, run_labels, condition)
        for condition in CONDITIONS
    }
    reference_keys = set(vectors["dense"][0])
    if any(set(vectors[condition][0]) != reference_keys for condition in CONDITIONS):
        raise RuntimeError("conditions do not share paired episode keys")

    rows = []
    for condition in CONDITIONS:
        success, metrics, strata = vectors[condition]
        successes = int(sum(success.values()))
        low, high = exact_binomial_ci(successes, len(success))
        row = {
            "condition": condition,
            "runs": len(run_labels),
            "episodes": len(success),
            "successes": successes,
            "success_rate": successes / len(success),
            "success_ci_low": low,
            "success_ci_high": high,
        }
        if condition == "dense":
            row.update(
                continuous_mae=0.0,
                continuous_mae_ci_low=0.0,
                continuous_mae_ci_high=0.0,
                continuous_rmse=0.0,
                continuous_cosine=1.0,
                actual_post_warmup_physical_reuse_ratio=0.0,
                estimated_full_supported_physical_flops_saving=0.0,
            )
        else:
            mae = metrics["continuous_mae"]
            mae_low, mae_high = hierarchical_bootstrap_ci(
                mae, strata, samples=args.bootstrap_samples, rng=rng
            )
            physical_compute = _allocation_mean(
                loaded, run_labels, condition, "actual_physical_compute_ratio"
            )
            physical_reuse = _allocation_mean(
                loaded,
                run_labels,
                condition,
                "actual_post_warmup_physical_reuse_ratio",
            )
            first_query = next(iter(loaded[run_labels[0]][condition]["queries"].values()))[0]
            targeted_share = float(first_query["allocation"]["dense_logical_flops"]) / supported_total
            row.update(
                continuous_mae=float(np.mean(list(mae.values()))),
                continuous_mae_ci_low=mae_low,
                continuous_mae_ci_high=mae_high,
                continuous_rmse=float(np.mean(list(metrics["continuous_rmse"].values()))),
                continuous_cosine=float(np.mean(list(metrics["continuous_cosine"].values()))),
                actual_post_warmup_physical_reuse_ratio=physical_reuse,
                estimated_full_supported_physical_flops_saving=(1.0-physical_compute)*targeted_share,
            )
        rows.append(row)

    pairwise = []
    dense_success, _dense_metrics, strata = vectors["dense"]
    linear_success = vectors["linear_call_r95"][0]
    for left_name in ("dense", "tile_r95", "element_r95"):
        pairwise.append(
            paired_comparison(
                left_name,
                vectors[left_name][0],
                "linear_call_r95",
                linear_success,
                strata,
                samples=args.bootstrap_samples,
                rng=rng,
            )
        )
    decision = stage_decision(pairwise, len(run_labels))

    per_task = []
    for run_label in run_labels:
        for condition in CONDITIONS:
            episodes = loaded[run_label][condition]["episodes"].values()
            for task in range(10):
                task_rows = [row for row in episodes if int(row["task_id"]) == task]
                per_task.append(
                    {
                        "run": run_label,
                        "condition": condition,
                        "task": task,
                        "episodes": len(task_rows),
                        "successes": sum(bool(row["success"]) for row in task_rows),
                    }
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "condition_summary.csv", rows)
    _write_csv(args.output_dir / "pairwise_success.csv", pairwise)
    _write_csv(args.output_dir / "per_task_success.csv", per_task)
    payload = {
        "schema_version": 1,
        "runs": {label: str(path) for label, path in run_specs},
        "expected_episodes_per_run": args.expected_episodes_per_run,
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
        "conditions": rows,
        "pairwise_success": pairwise,
        "stage_decision": decision,
    }
    (args.output_dir / "scale_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.output_dir / "stage_decision.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.output_dir / "scale_results.md").write_text(
        _markdown(rows, pairwise, decision), encoding="utf-8"
    )
    _plot(args.output_dir / "scale_quality", rows)
    print(json.dumps(decision, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
