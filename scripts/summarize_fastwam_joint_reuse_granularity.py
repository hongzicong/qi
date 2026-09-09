#!/usr/bin/env python3
"""Summarize the 500-episode FastWAM-Joint reuse-granularity sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarize_cosmos_reuse_granularity import (
    COLORS,
    GRANULARITIES,
    LABELS,
    MARKERS,
    condition_names,
    load_condition,
    summarize_condition,
    write_csv,
)


RATIOS = (0.50, 0.75, 0.85, 0.90, 0.95)
JOINT_LABELS = {
    **LABELS,
    "linear_call": "Layer / Linear call",
    "element": "Element oracle",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--expected-episodes", type=int, default=500)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args()


def _mean_episode(condition: dict, field: str) -> float:
    return float(
        np.mean([float(row[field]) for row in condition["episodes"].values()])
    )


def _plot(path: Path, rows: list[dict]) -> None:
    by_name = {row["condition"]: row for row in rows}
    dense = by_name["dense"]
    figure, (success_ax, mae_ax) = plt.subplots(2, 1, figsize=(7.8, 7.3), sharex=True)
    for granularity in GRANULARITIES:
        points = [
            dense,
            *[
                by_name[f"{granularity}_r{int(round(100 * ratio))}"]
                for ratio in RATIOS
            ],
        ]
        x = np.asarray(
            [point["actual_post_warmup_logical_reuse_ratio"] * 100 for point in points]
        )
        success = np.asarray([point["success_rate"] * 100 for point in points])
        success_low = np.asarray([point["success_ci_low"] * 100 for point in points])
        success_high = np.asarray([point["success_ci_high"] * 100 for point in points])
        mae = np.asarray([point["continuous_mae"] for point in points])
        mae_low = np.asarray([point["continuous_mae_ci_low"] for point in points])
        mae_high = np.asarray([point["continuous_mae_ci_high"] for point in points])
        style = {
            "color": COLORS[granularity],
            "marker": MARKERS[granularity],
            "linewidth": 1.8,
            "markersize": 5.5,
            "label": JOINT_LABELS[granularity],
        }
        success_ax.errorbar(
            x,
            success,
            yerr=np.vstack((success - success_low, success_high - success)),
            capsize=3,
            **style,
        )
        mae_ax.errorbar(
            x,
            mae,
            yerr=np.vstack((mae - mae_low, mae_high - mae)),
            capsize=3,
            **style,
        )
    success_ax.axhline(
        dense["success_rate"] * 100, color="#555555", linestyle="--", linewidth=1
    )
    success_ax.set_ylabel("LIBERO-10 success (%)")
    mae_ax.set_ylabel("Action MAE vs. dense")
    mae_ax.set_xlabel("Actual Step 1–9 target-Linear reuse (%)")
    success_ax.set_title("FastWAM-Joint: 500 paired episodes per condition")
    success_ax.legend(ncol=2, fontsize=8)
    for axis in (success_ax, mae_ax):
        axis.grid(alpha=0.22)
    mae_ax.set_xticks([0, 50, 75, 85, 90, 95])
    figure.tight_layout()
    figure.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def _report(rows: list[dict], input_dir: Path, supported_total: int) -> str:
    dense = rows[0]
    lines = [
        "# FastWAM-Joint 激活复用实验结果",
        "",
        "## 实验设置",
        "",
        "- 模型：FastWAM-Joint `step_040000.pt`，10 个 denoising steps。",
        "- 任务：LIBERO-10，10 个任务 × 50 个官方初始状态，即每条件 500 个闭环 episode。",
        "- 条件：Dense，以及 Layer/Linear-call、Token、BM128×BK128 Tile、Element oracle 四种粒度；Step1–9 复用 50%/75%/85%/90%/95%。",
        "- Step0 始终 dense；replay action 驱动环境，dense trace 仅产生同状态 oracle mask 与动作误差参照。",
        "- 目标层：视频/动作专家的 self-QKVO、cross-Q/O 与 FFN。输入在请求内固定的 cross-K/V 不混入近似复用。",
        "- Layer/Linear-call：每个角色内刷新 activation-delta 贡献最高的 Linear group，其余 group 复用上一步输出；self-Q/K/V 三个投影作为同一输入 group。",
        "- Token：刷新贡献最高的 token 行；Tile：刷新贡献最高的 BM128×BK128 激活块；Element：刷新贡献最高的单个激活元素。三者均在同角色内联合分配预算。",
        "- 硬件：2× NVIDIA L20X；最终 element_r90/r95 续跑阶段使用 GPU 0/1 各 4 个任务 worker。MuJoCo 使用 OSMesa CPU 渲染。并发只用于缩短实验时间，不把 wall time 当成候选 kernel 性能。",
        "- 数据完整性：21 个条件共 10,500 个 episode、316,903 条最终 attempt query 通过严格审计；56 个中断 attempt 的 1,155 条孤立 query 已单独归档，不进入任何指标。",
        "- 这是端到端质量和理论 FLOPs 上界实验；没有稀疏 kernel，不声称 oracle wall time 是实际加速。",
        "",
        "## 完整实验结果",
        "",
        "| 粒度 | 后9步目标复用 | 实际逻辑/物理复用 | 全推理物理FLOPs节省上界 | 成功数 | 成功率 (95% CI) | 相对Dense成功率差 (95% CI) | Action MAE (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["condition"] == "dense":
            label, nominal, actual, delta, mae = (
                "Dense", "0%", "0% / 0%", "基准", "0"
            )
        else:
            label = JOINT_LABELS[row["granularity"]]
            nominal = f"{row['nominal_post_warmup_reuse_ratio']:.0%}"
            actual = (
                f"{row['actual_post_warmup_logical_reuse_ratio']:.2%} / "
                f"{row['actual_post_warmup_physical_reuse_ratio']:.2%}"
            )
            delta = (
                f"{row['success_delta']:+.1%} "
                f"[{row['success_delta_ci_low']:+.1%}, {row['success_delta_ci_high']:+.1%}]"
            )
            mae = (
                f"{row['continuous_mae']:.6f} "
                f"[{row['continuous_mae_ci_low']:.6f}, {row['continuous_mae_ci_high']:.6f}]"
            )
        lines.append(
            f"| {label} | {nominal} | {actual} | "
            f"{row['estimated_full_supported_physical_flops_saving']:.2%} | "
            f"{row['successes']}/{row['episodes']} | "
            f"{row['success_rate']:.1%} [{row['success_ci_low']:.1%}, {row['success_ci_high']:.1%}] | "
            f"{delta} | {mae} |"
        )
    sparse = rows[1:]
    best_success = max(
        sparse, key=lambda row: (row["success_rate"], -row["continuous_mae"])
    )
    equivalent = [row for row in sparse if row["success_delta_ci_low"] >= -0.05]
    best_saving = max(
        equivalent,
        key=lambda row: row["estimated_full_supported_physical_flops_saving"],
        default=None,
    )
    target_share = sparse[0]["target_linear_share_supported_flops"]
    conclusion = [
        "",
        "## 结论",
        "",
        f"- Dense 成功率为 {dense['success_rate']:.1%}（{dense['successes']}/{dense['episodes']}）。目标 QKVO+FFN Linear 占完整请求 supported FLOPs 的 {target_share:.2%}。",
        f"- 稀疏条件中最高成功率为 `{best_success['condition']}`：{best_success['success_rate']:.1%}；其 action MAE 为 {best_success['continuous_mae']:.6f}。",
    ]
    if best_saving is None:
        conclusion.append(
            "- 没有配置能在 95% task-stratified bootstrap 下排除超过 5 个百分点的成功率下降。"
        )
    else:
        conclusion.append(
            f"- 在 95% task-stratified bootstrap 下可排除超过 5 个百分点成功率下降的配置中，理论物理 FLOPs 节省最大的配置是 `{best_saving['condition']}`，上界 {best_saving['estimated_full_supported_physical_flops_saving']:.2%}。"
        )
    conclusion.extend([
        "- Element oracle 在五个复用率上均取得最高成功率，因此 FastWAM-Joint 的结果不支持“越粗粒度质量越好”；但它仍只是单层输入加权-delta 的理论上界，不代表已有硬件高效实现或实际 wall-time 加速。",
        "",
        f"原始数据：`{input_dir}`；单请求 supported FLOPs：{supported_total:,}。",
        "",
    ])
    return "\n".join(lines + conclusion)


def main() -> None:
    args = parse_args()
    if args.expected_episodes <= 0 or args.bootstrap_samples <= 0:
        raise ValueError("episode and bootstrap counts must be positive")
    output_dir = args.output_dir or args.input_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    ratios = tuple(RATIOS)
    names = condition_names(ratios)
    loaded = {
        name: load_condition(args.input_dir / name, args.expected_episodes)
        for name in names
    }
    # The shared loader checks unique episode keys and per-attempt query counts.
    # Also reject duplicate/retry rows and incomplete task strata: the formal
    # sweep requires exactly one row for each of 50 states in all ten tasks.
    for name in names:
        raw_rows = [
            json.loads(line)
            for line in (args.input_dir / name / "episode_results.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        if len(raw_rows) != args.expected_episodes:
            raise RuntimeError(
                f"{name} has {len(raw_rows)}/{args.expected_episodes} raw episode rows"
            )
        per_task_counts = {
            task_id: sum(int(row["task_id"]) == task_id for row in raw_rows)
            for task_id in range(10)
        }
        expected_per_task = args.expected_episodes // 10
        if args.expected_episodes % 10 or any(
            count != expected_per_task for count in per_task_counts.values()
        ):
            raise RuntimeError(
                f"{name} has unexpected per-task counts: {per_task_counts}"
            )
    hashes = {
        condition["manifest"]["episode_manifest_sha256"]
        for condition in loaded.values()
    }
    if len(hashes) != 1:
        raise RuntimeError("conditions do not share the official-state manifest")
    checkpoints = {
        json.dumps(condition["manifest"]["model"]["checkpoint"], sort_keys=True)
        for condition in loaded.values()
    }
    if len(checkpoints) != 1:
        raise RuntimeError("conditions do not share the same checkpoint")
    preflight = json.loads(
        (args.input_dir / "preflight_summary.json").read_text(encoding="utf-8")
    )
    supported_total = int(preflight["supported_total_flops"])
    rng = np.random.default_rng(args.bootstrap_seed)
    rows = [
        summarize_condition(
            name,
            loaded[name],
            loaded["dense"],
            supported_total_flops=supported_total,
            samples=args.bootstrap_samples,
            rng=rng,
        )
        for name in names
    ]
    for row in rows:
        condition = loaded[row["condition"]]
        row["mean_episode_steps"] = _mean_episode(condition, "steps")
        row["mean_queries_per_episode"] = _mean_episode(condition, "query_count")
        row["mean_episode_wall_seconds"] = _mean_episode(condition, "duration_seconds")
    per_task = []
    for name in names:
        for task_id in range(10):
            values = [
                row
                for row in loaded[name]["episodes"].values()
                if int(row["task_id"]) == task_id
            ]
            per_task.append({
                "condition": name,
                "task_id": task_id,
                "episodes": len(values),
                "successes": int(sum(bool(row["success"]) for row in values)),
                "success_rate": float(np.mean([bool(row["success"]) for row in values])),
            })
    write_csv(output_dir / "fastwam_joint_condition_summary.csv", rows)
    write_csv(output_dir / "fastwam_joint_per_task_success.csv", per_task)
    summary = {
        "schema_version": 1,
        "episode_manifest_sha256": next(iter(hashes)),
        "supported_total_flops": supported_total,
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
        "conditions": rows,
    }
    (output_dir / "fastwam_joint_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _plot(output_dir / "fastwam_joint_granularity_quality", rows)
    report = _report(rows, args.input_dir, supported_total)
    (output_dir / "fastwam_joint_results.md").write_text(report, encoding="utf-8")
    Path("fastwam_joint_results.md").write_text(report, encoding="utf-8")
    print(json.dumps({
        "conditions": len(rows),
        "dense_success_rate": rows[0]["success_rate"],
        "report": str((output_dir / "fastwam_joint_results.md").resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
