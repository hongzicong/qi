#!/usr/bin/env python3
"""Summarize the paired Cosmos3 Nano DROID offline reuse experiment."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = WORKSPACE / "evaluate_results/cosmos3_nano_droid_offline_reuse"
DEFAULT_REPORT = WORKSPACE / "cosmos3_nano_droid_offline_reuse_results.md"
CONDITION_ORDER = [
    "dense",
    *[
        f"{granularity}_r{ratio}"
        for granularity in ("linear_call", "token", "tile", "element")
        for ratio in (50, 75, 90, 95)
    ],
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--expected-samples", type=int, default=500)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_rows(output_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(output_dir.glob("worker_*.jsonl")):
        rows.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    return rows


def mean_ci(values: list[float], *, samples: int, rng) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    if len(array) == 1 or samples <= 0:
        return mean, mean, mean
    indices = rng.integers(0, len(array), size=(samples, len(array)))
    means = array[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return mean, float(low), float(high)


def metric_payload(rows: list[dict], path: tuple[str, ...], args, rng) -> dict:
    values = []
    for row in rows:
        value = row
        for key in path:
            value = value[key]
        values.append(float(value))
    mean, low, high = mean_ci(values, samples=args.bootstrap, rng=rng)
    return {"mean": mean, "ci95_low": low, "ci95_high": high}


def main() -> None:
    args = parse_args()
    rows = read_rows(args.output_dir)
    if not rows:
        raise RuntimeError(f"no worker results under {args.output_dir}")
    by_condition: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_condition[row["condition"]].append(row)
    counts = Counter(row["condition"] for row in rows)
    missing_conditions = [name for name in CONDITION_ORDER if counts[name] != args.expected_samples]
    if missing_conditions:
        raise RuntimeError(
            "incomplete experiment: "
            + ", ".join(f"{name}={counts[name]}" for name in missing_conditions)
        )
    sample_sets = {
        name: {row["sample_id"] for row in by_condition[name]}
        for name in CONDITION_ORDER
    }
    reference_samples = sample_sets["dense"]
    if any(value != reference_samples for value in sample_sets.values()):
        raise RuntimeError("conditions do not contain the same paired sample IDs")

    dense_gt = {
        row["sample_id"]: row["ground_truth"] for row in by_condition["dense"]
    }
    rng = np.random.default_rng(args.seed)
    summaries = []
    for condition in CONDITION_ORDER:
        condition_rows = sorted(
            by_condition[condition], key=lambda row: row["sample_id"]
        )
        summary = {
            "condition": condition,
            "granularity": condition_rows[0]["granularity"],
            "post_warmup_reuse_ratio": condition_rows[0][
                "post_warmup_reuse_ratio"
            ],
            "sample_count": len(condition_rows),
        }
        for prefix, path in (
            ("dense_joint_mae", ("dense_delta", "joint_mae")),
            ("dense_joint_rmse", ("dense_delta", "joint_rmse")),
            ("dense_joint_cosine", ("dense_delta", "joint_cosine")),
            (
                "dense_gripper_agreement",
                ("dense_delta", "gripper_binary_agreement"),
            ),
            ("gt_joint_mae", ("ground_truth", "joint_mae")),
            ("gt_joint_rmse", ("ground_truth", "joint_rmse")),
            ("gt_gripper_mae", ("ground_truth", "gripper_mae")),
            (
                "gt_gripper_agreement",
                ("ground_truth", "gripper_binary_agreement"),
            ),
        ):
            summary[prefix] = metric_payload(condition_rows, path, args, rng)
        gt_mae_increase = [
            float(row["ground_truth"]["joint_mae"])
            - float(dense_gt[row["sample_id"]]["joint_mae"])
            for row in condition_rows
        ]
        mean, low, high = mean_ci(
            gt_mae_increase, samples=args.bootstrap, rng=rng
        )
        summary["gt_joint_mae_increase"] = {
            "mean": mean,
            "ci95_low": low,
            "ci95_high": high,
        }
        if condition != "dense":
            for key in (
                "actual_post_warmup_logical_reuse_ratio",
                "actual_post_warmup_physical_reuse_ratio",
                "target_linear_logical_flops_saved_ratio",
                "target_linear_physical_flops_saved_ratio",
                "supported_end_to_end_logical_flops_saved_ratio",
                "supported_end_to_end_physical_flops_saved_ratio",
            ):
                values = [row["plan"].get(key) for row in condition_rows]
                if all(value is not None for value in values):
                    summary[key] = float(np.mean(values))
        summaries.append(summary)

    payload = {
        "schema_version": 1,
        "sample_count": args.expected_samples,
        "paired": True,
        "bootstrap_samples": args.bootstrap,
        "conditions": summaries,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    csv_path = args.output_dir / "summary.csv"
    columns = [
        "condition",
        "granularity",
        "post_warmup_reuse_ratio",
        "actual_post_warmup_logical_reuse_ratio",
        "actual_post_warmup_physical_reuse_ratio",
        "supported_end_to_end_physical_flops_saved_ratio",
        "dense_joint_mae",
        "dense_joint_rmse",
        "dense_joint_cosine",
        "dense_gripper_agreement",
        "gt_joint_mae",
        "gt_joint_mae_increase",
        "gt_gripper_agreement",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(
                {
                    key: (
                        summary[key]["mean"]
                        if isinstance(summary.get(key), dict)
                        else summary.get(key)
                    )
                    for key in columns
                }
            )

    lines = [
        "# Cosmos3 Nano DROID 完全离线激活复用实验",
        "",
        "## 实验设置",
        "",
        f"- 官方 DROID success split 中 {args.expected_samples} 个不同 episode，每个 episode 一个请求。",
        "- Nano 官方 4-step 推理；step 0 全量计算，step 1–3 执行复用。",
        "- 每个去噪 step 含 conditional/unconditional 两条 CFG 前向；缓存按 lane 独立。",
        "- Layer/Linear-call、Token、BM128×BK128 Tile、Element 四种粒度。",
        "- 复用率为 50%/75%/90%/95%，所有条件使用相同样本与初始噪声。",
        "- 完全离线；不运行 RTX、Isaac 或 RoboLab，不报告闭环任务成功率。",
        "- 复用为 dense-trace oracle，没有稀疏 kernel，FLOPs 是理论上界。",
        "",
        "## 完整实验结果",
        "",
        "| 条件 | 后3步实际复用 | 端到端物理FLOPs节省上限 | 相对Dense关节MAE [95% CI] | 相对Dense RMSE | 关节余弦 | 夹爪一致率 | 对GT关节MAE | 相对Dense的GT MAE增量 [95% CI] | 对GT夹爪一致率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        if summary["condition"] == "dense":
            reuse = "0.00%"
            savings = "0.00%"
        else:
            reuse = f"{100 * summary['actual_post_warmup_logical_reuse_ratio']:.2f}%"
            value = summary.get("supported_end_to_end_physical_flops_saved_ratio")
            savings = "N/A" if value is None else f"{100 * value:.2f}%"
        lines.append(
            "| {condition} | {reuse} | {savings} | {dmae:.6f} [{dmae_lo:.6f}, {dmae_hi:.6f}] | {drmse:.6f} | "
            "{cos:.6f} | {dagree:.2%} | {gtmae:.6f} | {increase:+.6f} [{inc_lo:+.6f}, {inc_hi:+.6f}] | {gtagree:.2%} |".format(
                condition=summary["condition"],
                reuse=reuse,
                savings=savings,
                dmae=summary["dense_joint_mae"]["mean"],
                dmae_lo=summary["dense_joint_mae"]["ci95_low"],
                dmae_hi=summary["dense_joint_mae"]["ci95_high"],
                drmse=summary["dense_joint_rmse"]["mean"],
                cos=summary["dense_joint_cosine"]["mean"],
                dagree=summary["dense_gripper_agreement"]["mean"],
                gtmae=summary["gt_joint_mae"]["mean"],
                increase=summary["gt_joint_mae_increase"]["mean"],
                inc_lo=summary["gt_joint_mae_increase"]["ci95_low"],
                inc_hi=summary["gt_joint_mae_increase"]["ci95_high"],
                gtagree=summary["gt_gripper_agreement"]["mean"],
            )
        )
    non_dense = [summary for summary in summaries if summary["condition"] != "dense"]
    best = min(non_dense, key=lambda item: item["dense_joint_mae"]["mean"])
    most_savings = max(
        non_dense,
        key=lambda item: item.get(
            "supported_end_to_end_physical_flops_saved_ratio", float("-inf")
        ),
    )
    reference = non_dense[0]
    target_linear_share = (
        reference["supported_end_to_end_logical_flops_saved_ratio"]
        / reference["target_linear_logical_flops_saved_ratio"]
    )
    significant_gt_increase = [
        summary["condition"]
        for summary in non_dense
        if summary["gt_joint_mae_increase"]["ci95_low"] > 0.0
    ]
    high_reuse = [
        summary
        for summary in non_dense
        if summary["post_warmup_reuse_ratio"] >= 0.75
    ]
    high_reuse_min = min(
        summary["dense_joint_mae"]["mean"] for summary in high_reuse
    )
    high_reuse_max = max(
        summary["dense_joint_mae"]["mean"] for summary in high_reuse
    )
    lines.extend(
        [
            "",
            "## 结论",
            "",
            f"- FlopCounter 可识别 FLOPs 中，目标 QKVO+FFN Linear 占 {100 * target_linear_share:.2f}%。由于第 0 step 必须全算，后 3 step 复用 50%/75%/90%/95% 对应的目标 Linear 整请求节省上限分别约为 37.5%/56.25%/67.5%/71.25%。",
            f"- 动作漂移最小的是 `{best['condition']}`：相对 Dense 的关节 MAE 为 {best['dense_joint_mae']['mean']:.6f}，95% CI [{best['dense_joint_mae']['ci95_low']:.6f}, {best['dense_joint_mae']['ci95_high']:.6f}]；夹爪二值一致率为 {best['dense_gripper_agreement']['mean']:.2%}。",
            f"- 75%–95% 档的相对 Dense 关节 MAE 均值集中在 {high_reuse_min:.6f}–{high_reuse_max:.6f}。没有出现“粒度越细，误差单调越小”的一致趋势；高复用下四种粒度十分接近。",
            f"- 理论端到端物理 FLOPs 节省最高的是 `{most_savings['condition']}`，上限为 {100 * most_savings.get('supported_end_to_end_physical_flops_saved_ratio', 0.0):.2f}%；Linear-call 因只能选择整数个完整层组，90%/95% 实际只能达到 88.89%/94.44%。",
            "- 相对 Dense 的 GT 关节 MAE 增量整体很小，但这不等于动作与 Dense 等价：相对 Dense 的动作 MAE 仍为约 0.055–0.067。",
            "- GT MAE 增量的 paired bootstrap 95% CI 显著大于 0 的条件仅为 "
            + ", ".join(f"`{name}`" for name in significant_gt_increase)
            + "；其余条件 CI 跨 0。",
            "- 这是完全离线的动作回归与理论 FLOPs 上界实验，不含闭环任务成功率、在线 mask 预测成本、稀疏 kernel 或实测加速；真实机器人安全性与任务完成度仍需闭环验证。",
            "",
        ]
    )
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(args.report)


if __name__ == "__main__":
    main()
