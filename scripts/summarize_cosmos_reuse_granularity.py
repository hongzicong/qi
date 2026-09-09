#!/usr/bin/env python3
"""Summarize matched-FLOPs Cosmos3 activation-reuse closed-loop experiments."""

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


GRANULARITIES = ("linear_call", "token", "tile", "element")
DEFAULT_RATIOS = (0.5, 0.75, 0.85, 0.9, 0.95)
LABELS = {
    "linear_call": "Linear call",
    "token": "Token",
    "tile": "BM128×BK128 tile",
    "element": "Element (upper bound)",
}
COLORS = {
    "linear_call": "#D55E00",
    "token": "#0072B2",
    "tile": "#009E73",
    "element": "#CC79A7",
}
MARKERS = {
    "linear_call": "s",
    "token": "o",
    "tile": "^",
    "element": "D",
}
QUERY_METRICS = (
    "continuous_mae",
    "continuous_rmse",
    "continuous_cosine",
    "gripper_sign_agreement",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=195)
    parser.add_argument(
        "--flops-metadata",
        type=Path,
        default=Path(
            "evaluate_results/inference_flops/20260814_l20x_task0/"
            "cosmos_policy/flops_metadata.json"
        ),
    )
    parser.add_argument("--expected-episodes", type=int, default=100)
    parser.add_argument(
        "--ratios",
        type=float,
        nargs="+",
        default=list(DEFAULT_RATIOS),
        help="Post-warmup reuse ratios to load and plot.",
    )
    return parser.parse_args()


def normalize_ratios(values: list[float] | tuple[float, ...]) -> tuple[float, ...]:
    ratios = tuple(sorted({float(value) for value in values}))
    if not ratios or any(not 0.0 < value < 1.0 for value in ratios):
        raise ValueError("ratios must be unique values strictly between 0 and 1")
    return ratios


def condition_names(ratios: tuple[float, ...]) -> tuple[str, ...]:
    return ("dense",) + tuple(
        f"{granularity}_r{int(round(100 * ratio))}"
        for granularity in GRANULARITIES
        for ratio in ratios
    )


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def latest_by(rows: list[dict], key: str) -> dict[str, dict]:
    result = {}
    for row in rows:
        result[str(row[key])] = row
    return result


def exact_binomial_ci(successes: int, episodes: int) -> tuple[float, float]:
    result = binomtest(successes, episodes).proportion_ci(
        confidence_level=0.95,
        method="exact",
    )
    return float(result.low), float(result.high)


def _task_groups(keys: list[str], tasks: dict[str, int]) -> dict[int, list[str]]:
    grouped: defaultdict[int, list[str]] = defaultdict(list)
    for key in keys:
        grouped[int(tasks[key])].append(key)
    return dict(grouped)


def stratified_bootstrap_ci(
    values: dict[str, float],
    tasks: dict[str, int],
    *,
    samples: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    groups = _task_groups(sorted(values), tasks)
    estimates = np.empty(samples, dtype=np.float64)
    for iteration in range(samples):
        task_means = []
        for task in sorted(groups):
            candidates = groups[task]
            indices = rng.integers(0, len(candidates), size=len(candidates))
            task_means.append(
                np.mean([values[candidates[index]] for index in indices])
            )
        estimates[iteration] = np.mean(task_means)
    return tuple(float(value) for value in np.quantile(estimates, [0.025, 0.975]))


def paired_success_statistics(
    dense: dict[str, bool],
    candidate: dict[str, bool],
    tasks: dict[str, int],
    *,
    samples: int,
    rng: np.random.Generator,
) -> dict:
    if set(dense) != set(candidate):
        raise ValueError("dense and candidate episode keys do not match")
    values = {
        key: float(bool(candidate[key])) - float(bool(dense[key]))
        for key in dense
    }
    low, high = stratified_bootstrap_ci(
        values,
        tasks,
        samples=samples,
        rng=rng,
    )
    dense_only = sum(bool(dense[key]) and not bool(candidate[key]) for key in dense)
    candidate_only = sum(
        not bool(dense[key]) and bool(candidate[key]) for key in dense
    )
    discordant = dense_only + candidate_only
    pvalue = (
        1.0
        if discordant == 0
        else float(
            binomtest(
                min(dense_only, candidate_only),
                discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
    )
    return {
        "success_delta": float(np.mean(list(values.values()))),
        "success_delta_ci_low": low,
        "success_delta_ci_high": high,
        "mcnemar_dense_only": int(dense_only),
        "mcnemar_candidate_only": int(candidate_only),
        "mcnemar_exact_pvalue": pvalue,
    }


def load_condition(path: Path, expected_episodes: int) -> dict:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    complete = json.loads((path / "complete.json").read_text(encoding="utf-8"))
    episodes = latest_by(read_jsonl(path / "episode_results.jsonl"), "episode_key")
    if len(episodes) != expected_episodes:
        raise RuntimeError(
            f"{path.name} has {len(episodes)}/{expected_episodes} unique episodes"
        )
    if int(complete["episodes"]) != expected_episodes:
        raise RuntimeError(f"{path.name} complete.json has unexpected episode count")
    attempt_ids = {str(row["attempt_id"]) for row in episodes.values()}
    query_rows = [
        row
        for row in read_jsonl(path / "query_metrics.jsonl")
        if str(row.get("attempt_id")) in attempt_ids
    ]
    query_by_attempt: defaultdict[str, list[dict]] = defaultdict(list)
    for row in query_rows:
        query_by_attempt[str(row["attempt_id"])].append(row)
    for episode in episodes.values():
        attempt_id = str(episode["attempt_id"])
        observed = len(query_by_attempt[attempt_id])
        expected = int(episode["query_count"])
        if observed != expected:
            raise RuntimeError(
                f"{path.name} {episode['episode_key']} has "
                f"{observed}/{expected} query records"
            )
    return {
        "manifest": manifest,
        "complete": complete,
        "episodes": episodes,
        "queries": query_by_attempt,
    }


def episode_query_means(condition: dict, metric: str) -> dict[str, float]:
    result = {}
    for key, episode in condition["episodes"].items():
        rows = condition["queries"][str(episode["attempt_id"])]
        if not rows:
            raise RuntimeError(f"episode {key} has no action queries")
        result[key] = float(np.mean([float(row[metric]) for row in rows]))
    return result


def episode_allocation_means(condition: dict, field: str) -> dict[str, float]:
    result = {}
    for key, episode in condition["episodes"].items():
        rows = condition["queries"][str(episode["attempt_id"])]
        values = [float(row["allocation"][field]) for row in rows]
        result[key] = float(np.mean(values))
    return result


def summarize_condition(
    name: str,
    condition: dict,
    dense: dict,
    *,
    supported_total_flops: float,
    samples: int,
    rng: np.random.Generator,
) -> dict:
    episodes = condition["episodes"]
    success = {key: bool(row["success"]) for key, row in episodes.items()}
    tasks = {key: int(row["task_id"]) for key, row in episodes.items()}
    successes = int(sum(success.values()))
    success_ci = exact_binomial_ci(successes, len(success))
    if name == "dense":
        return {
            "condition": name,
            "granularity": "dense",
            "nominal_post_warmup_reuse_ratio": 0.0,
            "nominal_post_warmup_refresh_ratio": 1.0,
            "nominal_full_request_compute_ratio": 1.0,
            "episodes": len(success),
            "successes": successes,
            "success_rate": successes / len(success),
            "success_ci_low": success_ci[0],
            "success_ci_high": success_ci[1],
            "success_delta": 0.0,
            "success_delta_ci_low": 0.0,
            "success_delta_ci_high": 0.0,
            "mcnemar_dense_only": 0,
            "mcnemar_candidate_only": 0,
            "mcnemar_exact_pvalue": 1.0,
            "continuous_mae": 0.0,
            "continuous_mae_ci_low": 0.0,
            "continuous_mae_ci_high": 0.0,
            "continuous_rmse": 0.0,
            "continuous_cosine": 1.0,
            "gripper_sign_agreement": 1.0,
            "actual_target_linear_compute_ratio": 1.0,
            "actual_target_linear_physical_ratio": 1.0,
            "actual_post_warmup_logical_reuse_ratio": 0.0,
            "actual_post_warmup_physical_reuse_ratio": 0.0,
            "target_linear_share_supported_flops": None,
            "estimated_full_supported_compute_ratio": 1.0,
            "estimated_full_supported_flops_saving": 0.0,
            "estimated_full_supported_physical_compute_ratio": 1.0,
            "estimated_full_supported_physical_flops_saving": 0.0,
            "mae_gate_pass": True,
            "success_gate_pass": True,
            "joint_gate_pass": True,
        }

    result = {
        "condition": name,
        "granularity": str(condition["manifest"]["granularity"]),
        "nominal_post_warmup_reuse_ratio": float(
            condition["manifest"]["budget"]["post_warmup_reuse_ratio"]
        ),
        "nominal_post_warmup_refresh_ratio": float(
            condition["manifest"]["budget"]["post_warmup_refresh_ratio"]
        ),
        "nominal_full_request_compute_ratio": float(
            condition["manifest"]["budget"][
                "full_request_target_compute_ratio"
            ]
        ),
        "episodes": len(success),
        "successes": successes,
        "success_rate": successes / len(success),
        "success_ci_low": success_ci[0],
        "success_ci_high": success_ci[1],
    }
    dense_success = {
        key: bool(row["success"]) for key, row in dense["episodes"].items()
    }
    result.update(
        paired_success_statistics(
            dense_success,
            success,
            tasks,
            samples=samples,
            rng=rng,
        )
    )
    for metric in QUERY_METRICS:
        values = episode_query_means(condition, metric)
        result[metric] = float(np.mean(list(values.values())))
        if metric == "continuous_mae":
            low, high = stratified_bootstrap_ci(
                values,
                tasks,
                samples=samples,
                rng=rng,
            )
            result["continuous_mae_ci_low"] = low
            result["continuous_mae_ci_high"] = high
    logical = episode_allocation_means(
        condition, "actual_logical_compute_ratio"
    )
    physical = episode_allocation_means(
        condition, "actual_physical_compute_ratio"
    )
    post_reuse = episode_allocation_means(
        condition, "actual_post_warmup_logical_reuse_ratio"
    )
    post_physical_reuse = episode_allocation_means(
        condition, "actual_post_warmup_physical_reuse_ratio"
    )
    result["actual_target_linear_compute_ratio"] = float(
        np.mean(list(logical.values()))
    )
    result["actual_target_linear_physical_ratio"] = float(
        np.mean(list(physical.values()))
    )
    result["actual_post_warmup_logical_reuse_ratio"] = float(
        np.mean(list(post_reuse.values()))
    )
    result["actual_post_warmup_physical_reuse_ratio"] = float(
        np.mean(list(post_physical_reuse.values()))
    )
    first_query = next(iter(condition["queries"].values()))[0]
    targeted_dense_flops = float(first_query["allocation"]["dense_logical_flops"])
    targeted_share = targeted_dense_flops / supported_total_flops
    result["target_linear_share_supported_flops"] = targeted_share
    result["estimated_full_supported_compute_ratio"] = (
        1.0
        - (1.0 - result["actual_target_linear_compute_ratio"]) * targeted_share
    )
    result["estimated_full_supported_flops_saving"] = (
        1.0 - result["estimated_full_supported_compute_ratio"]
    )
    result["estimated_full_supported_physical_compute_ratio"] = (
        1.0
        - (1.0 - result["actual_target_linear_physical_ratio"])
        * targeted_share
    )
    result["estimated_full_supported_physical_flops_saving"] = (
        1.0 - result["estimated_full_supported_physical_compute_ratio"]
    )
    result["mae_gate_pass"] = result["continuous_mae"] <= 0.003
    result["success_gate_pass"] = result["success_delta_ci_low"] >= -0.05
    result["joint_gate_pass"] = (
        result["mae_gate_pass"] and result["success_gate_pass"]
    )
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(path: Path, rows: list[dict], ratios: tuple[float, ...]) -> None:
    by_condition = {row["condition"]: row for row in rows}
    dense = by_condition["dense"]
    figure, (success_axis, mae_axis) = plt.subplots(
        2,
        1,
        figsize=(7.4, 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.1, 1.0]},
    )
    for granularity in GRANULARITIES:
        points = [
            dense,
            *[
                by_condition[f"{granularity}_r{int(round(100 * ratio))}"]
                for ratio in ratios
            ],
        ]
        x = np.asarray(
            [
                point["actual_post_warmup_logical_reuse_ratio"] * 100
                for point in points
            ]
        )
        success = np.asarray([point["success_rate"] * 100 for point in points])
        success_low = np.asarray(
            [point["success_ci_low"] * 100 for point in points]
        )
        success_high = np.asarray(
            [point["success_ci_high"] * 100 for point in points]
        )
        mae = np.asarray([point["continuous_mae"] for point in points])
        mae_low = np.asarray([point["continuous_mae_ci_low"] for point in points])
        mae_high = np.asarray(
            [point["continuous_mae_ci_high"] for point in points]
        )
        style = {
            "color": COLORS[granularity],
            "marker": MARKERS[granularity],
            "linewidth": 1.8,
            "markersize": 6,
            "label": LABELS[granularity],
        }
        success_axis.errorbar(
            x,
            success,
            yerr=np.vstack((success - success_low, success_high - success)),
            capsize=3,
            **style,
        )
        mae_axis.errorbar(
            x,
            mae,
            yerr=np.vstack((mae - mae_low, mae_high - mae)),
            capsize=3,
            **style,
        )
    success_axis.axhline(
        dense["success_rate"] * 100,
        color="#555555",
        linestyle="--",
        linewidth=1.1,
        label=f"Dense success ({dense['success_rate']:.0%})",
    )
    mae_axis.axhline(
        0.003,
        color="#555555",
        linestyle="--",
        linewidth=1.1,
        label="Action MAE gate (0.003)",
    )
    success_axis.set_ylabel("Closed-loop success (%)")
    mae_axis.set_ylabel("Action MAE vs. dense")
    mae_axis.set_xlabel("Actual Step 1–4 target-Linear reuse (%)")
    success_axis.set_title(
        "Cosmos3: quality at matched Step 1–4 target-Linear reuse\n"
        "(100 LIBERO-10 episodes per condition)"
    )
    success_axis.grid(alpha=0.22)
    mae_axis.grid(alpha=0.22)
    success_axis.legend(ncol=2, fontsize=8.2, loc="lower right")
    mae_axis.legend(fontsize=8.2, loc="upper right")
    ticks = [0, *[int(round(100 * ratio)) for ratio in ratios]]
    mae_axis.set_xticks(ticks)
    mae_axis.set_xlim(-3, max(ticks) + 3)
    figure.tight_layout()
    figure.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def markdown_summary(
    rows: list[dict],
    input_dir: Path,
    ratios: tuple[float, ...],
) -> str:
    dense = next(row for row in rows if row["condition"] == "dense")
    candidates = [row for row in rows if row["condition"] != "dense"]
    columns = [
        "| 粒度 | Step 1–4复用 | Step 1–4刷新 | 完整5步计算 | 实际后4步逻辑/物理复用 | 全supported FLOPs理论节省（逻辑/物理） | 成功率 | 相对dense成功率差 (95% CI) | Action MAE | 任务/Action门槛 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in rows:
        if row["condition"] == "dense":
            post_reuse = "0.00% / 0.00%"
            delta = "基准"
            mae = "0"
        else:
            post_reuse = (
                f"{row['actual_post_warmup_logical_reuse_ratio']:.2%} / "
                f"{row['actual_post_warmup_physical_reuse_ratio']:.2%}"
            )
            delta = (
                f"{row['success_delta']:+.1%} "
                f"[{row['success_delta_ci_low']:+.1%}, "
                f"{row['success_delta_ci_high']:+.1%}]"
            )
            mae = (
                f"{row['continuous_mae']:.6f} "
                f"[{row['continuous_mae_ci_low']:.6f}, "
                f"{row['continuous_mae_ci_high']:.6f}]"
            )
        label = (
            "Dense"
            if row["condition"] == "dense"
            else LABELS[row["granularity"]]
        )
        gate = (
            ("通过" if row["success_gate_pass"] else "未过")
            + " / "
            + ("通过" if row["mae_gate_pass"] else "未过")
        )
        columns.append(
            f"| {label} | "
            f"{row['nominal_post_warmup_reuse_ratio']:.0%} | "
            f"{row['nominal_post_warmup_refresh_ratio']:.0%} | "
            f"{row['nominal_full_request_compute_ratio']:.0%} | "
            f"{post_reuse} | "
            f"{row['estimated_full_supported_flops_saving']:.2%} / "
            f"{row['estimated_full_supported_physical_flops_saving']:.2%} | "
            f"{row['success_rate']:.1%} "
            f"[{row['success_ci_low']:.1%}, {row['success_ci_high']:.1%}] | "
            f"{delta} | {mae} | {gate} |"
        )
    passing = [row for row in candidates if row["joint_gate_pass"]]
    task_passing = [row for row in candidates if row["success_gate_pass"]]
    best_mae = min(candidates, key=lambda row: row["continuous_mae"])
    best_success = max(candidates, key=lambda row: row["success_rate"])
    conclusion = (
        f"Dense 在 {dense['episodes']} 个 episode 上成功率为 "
        f"{dense['success_rate']:.1%}。"
    )
    if passing:
        names = "、".join(row["condition"] for row in passing)
        conclusion += f" 同时通过 MAE 与成功率门槛的配置为：{names}。"
    else:
        conclusion += " 没有稀疏配置同时通过预先定义的 MAE 与成功率门槛。"
    task_names = "、".join(row["condition"] for row in task_passing)
    conclusion += f" 单看闭环任务门槛，通过的配置为：{task_names}。"
    conclusion += (
        f" 最低 action MAE 是 {best_mae['condition']} "
        f"({best_mae['continuous_mae']:.6f})；最高闭环成功率是 "
        f"{best_success['condition']} ({best_success['success_rate']:.1%})。"
    )
    return "\n".join(
        [
            "# Observation 2B：后4步固定复用率下，不同粒度的质量",
            "",
            "## 实验设置",
            "",
            "- 模型：Cosmos-Policy Predict2 2B，5 个去噪 step。",
            "- 数据：LIBERO-10，每个任务 10 个官方初始状态，共 100 个闭环 episode/配置。",
            "- 预算：第0 step保持dense；Step 1–4每一步使用固定目标Linear复用率："
            + "/".join(f"{ratio:.0%}" for ratio in ratios) + "。",
            "- 完整5-step目标Linear计算量："
            + "/".join(f"{1.0 - 0.8 * ratio:.0%}" for ratio in ratios) + "。",
            "- 选择器：同一状态下先运行 dense trace，再以加权 delta oracle 选择要刷新的单元。",
            "- 粒度：整次 Linear、token、BM128×BK128 tile、element 理论上界。",
            "- 稀疏 action 驱动环境；dense trace action 只用于状态匹配的误差参照。",
            "- 这是质量与理论 FLOPs 实验，不代表已有稀疏 kernel，也不声称 wall-time 加速。",
            "",
            "## 实验结果",
            "",
            *columns,
            "",
            "联合门槛：action MAE ≤ 0.003，且相对 dense 的成功率差 95% "
            "bootstrap 下界 ≥ -5 个百分点。",
            "",
            "## 结论",
            "",
            conclusion,
            "",
            "双面板图：observation_2b_poststep_reuse_quality.png；原始运行目录："
            f"{input_dir}。",
            "",
        ]
    )


def main() -> None:
    args = parse_args()
    if args.bootstrap_samples <= 0:
        raise ValueError("--bootstrap-samples must be positive")
    output_dir = args.output_dir or args.input_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    ratios = normalize_ratios(args.ratios)
    conditions = condition_names(ratios)
    loaded = {
        name: load_condition(args.input_dir / name, args.expected_episodes)
        for name in conditions
    }
    hashes = {
        condition["manifest"]["episode_manifest_sha256"]
        for condition in loaded.values()
    }
    if len(hashes) != 1:
        raise RuntimeError("conditions do not share the same episode manifest")
    protocol_signatures = {
        (
            condition["manifest"]["model"]["checkpoint"],
            int(condition["manifest"]["model"]["seed"]),
            int(condition["manifest"]["model"]["num_denoising_steps"]),
            int(condition["manifest"]["model"]["chunk_size"]),
            tuple(condition["manifest"]["args"]["task_indices"]),
            int(condition["manifest"]["args"]["episodes_per_task"]),
        )
        for condition in loaded.values()
    }
    if len(protocol_signatures) != 1:
        raise RuntimeError(
            "conditions do not share the same model and inference protocol"
        )
    flops = json.loads(args.flops_metadata.read_text(encoding="utf-8"))
    supported_total = float(
        flops["deterministic_totals"]["supported_total_flops"]
    )
    rng = np.random.default_rng(args.seed)
    rows = [
        summarize_condition(
            name,
            loaded[name],
            loaded["dense"],
            supported_total_flops=supported_total,
            samples=args.bootstrap_samples,
            rng=rng,
        )
        for name in conditions
    ]
    write_csv(output_dir / "granularity_quality_summary.csv", rows)
    payload = {
        "schema_version": 2,
        "budget_mode": "post_warmup_reuse",
        "input_dir": str(args.input_dir.resolve()),
        "episode_manifest_sha256": next(iter(hashes)),
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.seed,
        "post_warmup_reuse_ratios": list(ratios),
        "flops_metadata": str(args.flops_metadata.resolve()),
        "quality_gates": {
            "continuous_action_mae_max": 0.003,
            "paired_success_delta_ci_low_min": -0.05,
        },
        "conditions": rows,
    }
    (output_dir / "granularity_quality_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    plot_summary(
        output_dir / "observation_2b_poststep_reuse_quality",
        rows,
        ratios,
    )
    (output_dir / "observation_2b_results.md").write_text(
        markdown_summary(rows, args.input_dir, ratios),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "conditions": len(rows),
                "dense_success": rows[0]["success_rate"],
                "joint_gate_pass": [
                    row["condition"] for row in rows if row["joint_gate_pass"]
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
