#!/usr/bin/env python3
"""Run Cosmos Policy temporal activation-reuse oracle experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[1]
COSMOS_ROOT = Path("/mnt/others/model/cosmos-policy")
DEFAULT_MODEL_DIR = Path("/mnt/others/model/Cosmos-Policy-LIBERO-Predict2-2B")
DEFAULT_DATA_DIR = Path(
    "/mnt/others/datasets/LIBERO-Cosmos-Policy/success_only/libero_10_regen"
)
DEFAULT_FLOPS_DIR = (
    WORKSPACE / "evaluate_results/inference_flops/20260814_l20x_task0/cosmos_policy"
)
DEFAULT_TIME_CSV = (
    WORKSPACE
    / "evaluate_results/linear_ffn_time_share/20260814_l20x_native_task0/summary.csv"
)
DEFAULT_ROOFLINE = (
    WORKSPACE / "evaluate_results/cosmos_activation_tiles/20260814_l20x_roofline.json"
)

DELTA_ROLES = [
    "ffn_w1",
    "ffn_w2",
    "self_qkv",
    "self_o",
    "cross_q",
    "cross_o",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gpu", default="1")
    parser.add_argument(
        "--preset",
        choices=("manifest", "quick", "screen", "reorder", "formal", "custom"),
        default="quick",
    )
    parser.add_argument("--split", choices=("calibration", "test"), default="calibration")
    parser.add_argument("--max-samples", type=int, default=1)
    parser.add_argument("--calibration-samples", type=int, default=2)
    parser.add_argument("--roles", nargs="+", default=None)
    parser.add_argument(
        "--module-policies",
        nargs="+",
        default=None,
        help="Calibration-frozen JSON policies with per-module reuse ratios.",
    )
    parser.add_argument("--reuse-ratio", type=float, default=0.25)
    parser.add_argument("--row-tile", type=int, default=128)
    parser.add_argument("--channel-tile", type=int, default=32)
    parser.add_argument(
        "--scorer",
        choices=("delta_l2", "weighted_delta_l2"),
        default="weighted_delta_l2",
    )
    parser.add_argument(
        "--permutations",
        nargs="+",
        choices=("none", "stability", "cochange"),
        default=("none",),
    )
    parser.add_argument(
        "--exact-cross-kv",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_MODEL_DIR / "Cosmos-Policy-LIBERO-Predict2-2B.pt"),
    )
    parser.add_argument(
        "--dataset-stats",
        default=str(DEFAULT_MODEL_DIR / "libero_dataset_statistics.json"),
    )
    parser.add_argument(
        "--t5-embeddings",
        default=str(DEFAULT_MODEL_DIR / "libero_t5_embeddings.pkl"),
    )
    parser.add_argument(
        "--tokenizer-path",
        default=str(DEFAULT_MODEL_DIR / "tokenizer/tokenizer.pth"),
    )
    parser.add_argument(
        "--model-config",
        default="cosmos_predict2_2b_480p_libero__inference_only",
    )
    parser.add_argument("--config-file", default="cosmos_policy/config/config.py")
    parser.add_argument("--episodes-per-task", type=int, default=5)
    parser.add_argument(
        "--progress-fractions",
        type=float,
        nargs="+",
        default=(0.1, 0.3, 0.5, 0.7, 0.9),
    )
    parser.add_argument("--task-indices", type=int, nargs="+", default=None)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--num-denoising-steps", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=195)
    parser.add_argument(
        "--flip-images",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--flops-dir", default=str(DEFAULT_FLOPS_DIR))
    parser.add_argument("--time-summary-csv", default=str(DEFAULT_TIME_CSV))
    parser.add_argument("--roofline", default=str(DEFAULT_ROOFLINE))
    parser.add_argument(
        "--collect-local-error",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def candidate(
    candidate_id: str,
    roles: list[str],
    reuse: float,
    row_tile: int = 128,
    channel_tile: int = 32,
    exact_cross_kv: bool = True,
    scorer: str = "weighted_delta_l2",
    step_reuse_ratios: tuple[float, ...] = (),
) -> dict:
    return {
        "candidate_id": candidate_id,
        "roles": roles,
        "reuse_ratio": reuse,
        "row_tile": row_tile,
        "channel_tile": channel_tile,
        "exact_cross_kv": exact_cross_kv,
        "scorer": scorer,
        "step_reuse_ratios": list(step_reuse_ratios),
        "module_reuse_ratios": {},
        "module_policy_metadata": {},
    }


def build_candidates(args: argparse.Namespace) -> list[dict]:
    if args.preset == "manifest":
        return []
    if args.preset == "custom":
        if args.module_policies:
            rows = []
            for policy_path in args.module_policies:
                with Path(policy_path).open("r", encoding="utf-8") as handle:
                    policy = json.load(handle)
                row = candidate(
                    policy["candidate_id"],
                    [],
                    0.0,
                    int(policy.get("row_tile", args.row_tile)),
                    int(policy.get("channel_tile", args.channel_tile)),
                    bool(policy.get("exact_cross_kv", args.exact_cross_kv)),
                    str(policy.get("scorer", args.scorer)),
                )
                row["module_reuse_ratios"] = {
                    str(name): float(ratio)
                    for name, ratio in policy["module_reuse_ratios"].items()
                    if float(ratio) > 0.0
                }
                row["module_policy_metadata"] = {
                    key: value
                    for key, value in policy.items()
                    if key != "module_reuse_ratios"
                }
                rows.append(row)
            return rows
        return [
            candidate(
                "CTR_custom",
                args.roles or DELTA_ROLES,
                args.reuse_ratio,
                args.row_tile,
                args.channel_tile,
                args.exact_cross_kv,
                args.scorer,
            )
        ]
    if args.preset == "quick":
        return [
            candidate("CTR0_dense_major", DELTA_ROLES, 0.0, exact_cross_kv=False),
            candidate("CTR1_exact_cross_kv", [], 0.0, exact_cross_kv=True),
            candidate(
                "CTR2_ffn_r250_b128k32",
                ["ffn_w1", "ffn_w2"],
                0.25,
                exact_cross_kv=False,
            ),
            candidate(
                "CTR2_self_r250_b128k32",
                ["self_qkv", "self_o"],
                0.25,
                exact_cross_kv=False,
            ),
            candidate(
                "CTR2_cross_r250_b128k32",
                ["cross_q", "cross_o"],
                0.25,
                exact_cross_kv=True,
            ),
            candidate("CTR2_major_r250_b128k32", DELTA_ROLES, 0.25),
        ]
    if args.preset == "reorder":
        return [
            candidate(
                "CTR3_ffn_r250_b128k128",
                ["ffn_w1", "ffn_w2"],
                0.25,
                channel_tile=128,
                exact_cross_kv=False,
            ),
            candidate(
                "CTR3_self_r250_b128k128",
                ["self_qkv", "self_o"],
                0.25,
                channel_tile=128,
                exact_cross_kv=False,
            ),
            candidate(
                "CTR3_major_r125_b128k128",
                DELTA_ROLES,
                0.125,
                channel_tile=128,
            ),
            candidate(
                "CTR3_major_r250_b128k128",
                DELTA_ROLES,
                0.25,
                channel_tile=128,
            ),
        ]
    if args.preset == "formal":
        return [
            candidate("CTR4_exact_cross_kv", [], 0.0, exact_cross_kv=True),
            candidate(
                "CTR4_ffn_r125_b128k32",
                ["ffn_w1", "ffn_w2"],
                0.125,
                exact_cross_kv=False,
            ),
            candidate(
                "CTR4_self_r125_b128k32",
                ["self_qkv", "self_o"],
                0.125,
                exact_cross_kv=False,
            ),
            candidate("CTR4_major_r0625_b128k32", DELTA_ROLES, 0.0625),
            candidate("CTR4_major_r125_b128k32", DELTA_ROLES, 0.125),
            candidate(
                "CTR4_nonuniform_b128k32",
                DELTA_ROLES,
                0.0,
                step_reuse_ratios=(0.0625, 0.125, 0.125, 0.25),
            ),
        ]

    rows = [
        candidate("CTR0_dense_major", DELTA_ROLES, 0.0, exact_cross_kv=False),
        candidate("CTR1_exact_cross_kv", [], 0.0, exact_cross_kv=True),
    ]
    role_groups = {
        "ffn": ["ffn_w1", "ffn_w2"],
        "self": ["self_qkv", "self_o"],
        "cross": ["cross_q", "cross_o"],
        "major": DELTA_ROLES,
    }
    for name, roles in role_groups.items():
        for reuse in (0.125, 0.25, 0.5):
            rows.append(
                candidate(
                    f"CTR2_{name}_r{int(reuse * 10000):04d}_b128k32",
                    roles,
                    reuse,
                    exact_cross_kv=name in {"cross", "major"},
                )
            )
    for row_tile, channel_tile in ((16, 32), (32, 32), (64, 32), (128, 64), (128, 128)):
        rows.append(
            candidate(
                f"CTR2_major_r2500_b{row_tile}k{channel_tile}",
                DELTA_ROLES,
                0.25,
                row_tile,
                channel_tile,
            )
        )
    return rows


def build_specs(payload: dict, TemporalReuseSpec) -> dict:
    specs = {}
    for role in payload["roles"]:
        specs[role] = TemporalReuseSpec(
            role=role,
            reuse_ratio=payload["reuse_ratio"],
            row_tile=payload["row_tile"],
            channel_tile=payload["channel_tile"],
            scorer=payload["scorer"],
            mode="delta",
            step_reuse_ratios=tuple(payload["step_reuse_ratios"]),
        )
    if payload["exact_cross_kv"]:
        specs["cross_kv"] = TemporalReuseSpec(
            role="cross_kv",
            reuse_ratio=1.0,
            row_tile=payload["row_tile"],
            channel_tile=payload["channel_tile"],
            scorer=payload["scorer"],
            mode="exact",
        )
    return specs


def build_module_specs(payload: dict, targets, TemporalReuseSpec) -> dict:
    by_name = {target.name: target for target in targets}
    specs = {}
    for name, ratio in payload.get("module_reuse_ratios", {}).items():
        if name not in by_name:
            raise ValueError(f"module policy target is absent from model: {name}")
        target = by_name[name]
        specs[name] = TemporalReuseSpec(
            role=target.role,
            reuse_ratio=float(ratio),
            row_tile=payload["row_tile"],
            channel_tile=payload["channel_tile"],
            scorer=payload["scorer"],
            mode="delta",
            step_reuse_ratios=tuple(payload["step_reuse_ratios"]),
        )
    return specs


def bootstrap_lower_bound(
    values: list[float],
    confidence: float = 0.95,
    seed: int = 195,
    resamples: int = 10000,
) -> float:
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 1:
        return float(array[0])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(resamples, len(array)))
    means = array[indices].mean(axis=1)
    return float(np.quantile(means, 1.0 - confidence))


def estimate_extra_bytes(rows: list[dict]) -> float:
    extra = 0.0
    for row in rows:
        extra += row["gather_bytes"] + 2 * row["bitmask_bytes"]
        if row["mode"] == "delta_reuse":
            # Relative to dense: cached A read + A-hat write + old Y read.
            extra += 2 * row["input_bytes"] + row["output_bytes"]
        elif row["mode"] == "exact_cache_hit":
            extra += row["output_bytes"]
    return extra


def summarize_candidate(
    payload: dict,
    permutation_mode: str,
    action_rows: list[dict],
    allocation_rows: list[dict],
    layer_rows: list[list[dict]],
    theory: dict,
    bandwidth_bytes_per_second: float,
) -> dict:
    mae = [row["mae"] for row in action_rows]
    rmse = [row["rmse"] for row in action_rows]
    cosine = [row["cosine"] for row in action_rows]
    gripper = [row["gripper_sign_agreement"] for row in action_rows]
    saved_flops = float(np.mean([row["ideal_saved_flops"] for row in allocation_rows]))
    arithmetic_pct = 100.0 * saved_flops / theory["supported_total_flops"]
    linear_proxy_saved_ms = (
        theory["all_linear_gpu_ms"] * saved_flops / theory["all_linear_flops"]
    )
    extra_bytes = float(
        np.mean([estimate_extra_bytes(rows) for rows in layer_rows])
    )
    overhead_ms = 1000.0 * extra_bytes / bandwidth_bytes_per_second
    bandwidth_net_ms = max(0.0, linear_proxy_saved_ms - overhead_ms)
    bandwidth_pct = 100.0 * bandwidth_net_ms / theory["wall_ms"]
    post_rows = [
        row
        for rows in layer_rows
        for row in rows
        if row["denoise_step"] > 0
    ]
    post_physical = sum(row["physical_tiles"] for row in post_rows)
    post_reused = sum(
        row["physical_tiles"] - row["refreshed_tiles"] for row in post_rows
    )
    post_reuse = post_reused / post_physical if post_physical else 0.0
    by_role = {}
    role_names = sorted(
        {
            role
            for allocation in allocation_rows
            for role in allocation.get("by_role", {})
        }
    )
    for role in role_names:
        values = [row["by_role"][role] for row in allocation_rows]
        by_role[role] = {
            key: float(np.mean([value[key] for value in values]))
            for key in (
                "logical_flops",
                "ideal_saved_flops",
                "arithmetic_reuse_ratio",
                "physical_reuse_ratio",
                "output_relative_l2_mean",
                "output_relative_l2_max",
                "delta_l2_coverage_mean",
                "exact_cache_hits",
                "gather_bytes",
            )
        }
    action = {
        "mae_mean": float(np.mean(mae)),
        "rmse_mean": float(np.mean(rmse)),
        "cosine_mean": float(np.mean(cosine)),
        "cosine_bootstrap95_lower": bootstrap_lower_bound(cosine),
        "gripper_sign_mean": float(np.mean(gripper)),
        "gripper_bootstrap95_lower": bootstrap_lower_bound(gripper),
    }
    strict = {
        "mae": action["mae_mean"] <= 0.003,
        "cosine": action["cosine_bootstrap95_lower"] >= 0.999,
        "gripper": action["gripper_bootstrap95_lower"] >= 0.99,
    }
    research = {
        "mae": action["mae_mean"] <= 0.006,
        "cosine": action["cosine_bootstrap95_lower"] >= 0.998,
        "gripper": action["gripper_bootstrap95_lower"] >= 0.99,
    }
    promotion = {
        "strict_quality": all(strict.values()),
        "post_warmup_physical_reuse": post_reuse >= 0.25,
        "bandwidth_aware_ceiling": bandwidth_pct >= 2.0,
    }
    return {
        **payload,
        "permutation": permutation_mode,
        "sample_count": len(action_rows),
        "action": action,
        "quality_tiers": {
            "strict": {**strict, "pass": all(strict.values())},
            "research": {**research, "pass": all(research.values())},
        },
        "reuse": {
            "request_arithmetic_reuse_ratio": float(
                np.mean([row["arithmetic_reuse_ratio"] for row in allocation_rows])
            ),
            "request_physical_reuse_ratio": float(
                np.mean([row["physical_reuse_ratio"] for row in allocation_rows])
            ),
            "post_warmup_physical_reuse_ratio": post_reuse,
            "cache_bytes": float(np.mean([row["cache_bytes"] for row in allocation_rows])),
            "gather_bytes": float(np.mean([row["gather_bytes"] for row in allocation_rows])),
            "bitmask_bytes": float(np.mean([row["bitmask_bytes"] for row in allocation_rows])),
            "extra_cache_selector_bytes": extra_bytes,
            "by_role": by_role,
        },
        "ceilings": {
            "arithmetic_ideal_e2e_pct": arithmetic_pct,
            "linear_time_proxy_saved_ms": linear_proxy_saved_ms,
            "extra_bandwidth_overhead_ms": overhead_ms,
            "bandwidth_aware_net_saved_ms": bandwidth_net_ms,
            "bandwidth_aware_e2e_pct": bandwidth_pct,
            "note": (
                "Dense delta oracle time is not a sparse speedup. The bandwidth "
                "ceiling subtracts gather, cached A/Y, and mask traffic from the "
                "eager Linear-efficiency proxy at measured L20X copy bandwidth."
            ),
        },
        "promotion_gates": promotion,
        "eligible_for_delta_kernel": all(promotion.values()),
    }


def theory_candidate(payload: dict, theory: dict) -> dict:
    ratios = {role: payload["reuse_ratio"] for role in payload["roles"]}
    if payload["step_reuse_ratios"]:
        ratios = {
            role: float(np.mean(payload["step_reuse_ratios"]))
            for role in payload["roles"]
        }
    if payload["exact_cross_kv"]:
        ratios["cross_kv"] = 1.0
    warmup = 0.8
    by_role = {
        role: theory["role_flops"].get(role, 0.0) * warmup * ratio
        for role, ratio in ratios.items()
    }
    saved = sum(by_role.values())
    return {
        "candidate_id": payload["candidate_id"],
        "role_reuse_ratios": ratios,
        "saved_flops_by_role": by_role,
        "arithmetic_ceiling_pct": (
            payload.get("module_policy_metadata", {}).get(
                "predicted_arithmetic_ceiling_pct",
                100.0 * saved / theory["supported_total_flops"],
            )
        ),
        "module_policy": payload.get("module_policy_metadata", {}),
    }


def write_summary_csv(path: Path, summaries: list[dict]) -> None:
    fields = [
        "candidate_id",
        "permutation",
        "sample_count",
        "roles",
        "reuse_ratio",
        "row_tile",
        "channel_tile",
        "exact_cross_kv",
        "module_policy_target_average_reuse",
        "module_policy_realized_average_reuse",
        "module_policy_selected_module_count",
        "mae_mean",
        "cosine_mean",
        "cosine_bootstrap95_lower",
        "gripper_bootstrap95_lower",
        "strict_pass",
        "research_pass",
        "request_physical_reuse_ratio",
        "post_warmup_physical_reuse_ratio",
        "cache_mib",
        "gather_mib",
        "arithmetic_ideal_e2e_pct",
        "bandwidth_overhead_ms",
        "bandwidth_aware_e2e_pct",
        "eligible_for_delta_kernel",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow(
                {
                    "candidate_id": row["candidate_id"],
                    "permutation": row["permutation"],
                    "sample_count": row["sample_count"],
                    "roles": ",".join(row["roles"]),
                    "reuse_ratio": row["reuse_ratio"],
                    "row_tile": row["row_tile"],
                    "channel_tile": row["channel_tile"],
                    "exact_cross_kv": row["exact_cross_kv"],
                    "module_policy_target_average_reuse": row.get(
                        "module_policy_metadata", {}
                    ).get("target_average_reuse", ""),
                    "module_policy_realized_average_reuse": row.get(
                        "module_policy_metadata", {}
                    ).get("realized_average_reuse", ""),
                    "module_policy_selected_module_count": row.get(
                        "module_policy_metadata", {}
                    ).get("selected_module_count", ""),
                    "mae_mean": row["action"]["mae_mean"],
                    "cosine_mean": row["action"]["cosine_mean"],
                    "cosine_bootstrap95_lower": row["action"][
                        "cosine_bootstrap95_lower"
                    ],
                    "gripper_bootstrap95_lower": row["action"][
                        "gripper_bootstrap95_lower"
                    ],
                    "strict_pass": row["quality_tiers"]["strict"]["pass"],
                    "research_pass": row["quality_tiers"]["research"]["pass"],
                    "request_physical_reuse_ratio": row["reuse"][
                        "request_physical_reuse_ratio"
                    ],
                    "post_warmup_physical_reuse_ratio": row["reuse"][
                        "post_warmup_physical_reuse_ratio"
                    ],
                    "cache_mib": row["reuse"]["cache_bytes"] / 2**20,
                    "gather_mib": row["reuse"]["gather_bytes"] / 2**20,
                    "arithmetic_ideal_e2e_pct": row["ceilings"][
                        "arithmetic_ideal_e2e_pct"
                    ],
                    "bandwidth_overhead_ms": row["ceilings"][
                        "extra_bandwidth_overhead_ms"
                    ],
                    "bandwidth_aware_e2e_pct": row["ceilings"][
                        "bandwidth_aware_e2e_pct"
                    ],
                    "eligible_for_delta_kernel": row["eligible_for_delta_kernel"],
                }
            )


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("COSMOS_POLICY_SKIP_EAGER_CHECKPOINT_DOWNLOADS", "1")
    os.environ.setdefault("COSMOS_POLICY_TOKENIZER_PATH", args.tokenizer_path)
    sys.path.insert(0, str(WORKSPACE / "src"))
    sys.path.insert(0, str(WORKSPACE / "scripts"))
    sys.path.insert(0, str(COSMOS_ROOT))

    import torch

    from analyze_cosmos_activation_tiles import (
        call_action,
        load_theory_inputs,
    )
    from qi.analysis.cosmos_activation_tiles import (
        action_metrics,
        classify_linear_role,
        discover_linear_targets,
        role_manifest,
    )
    from qi.analysis.cosmos_temporal_reuse import (
        TemporalActivationReuseController,
        TemporalChannelSignatureCollector,
        TemporalReuseSpec,
        grouped_permutations,
    )
    from cosmos_policy.experiments.ffn_sparsity.libero_data import (
        iter_libero_profile_samples,
    )
    from cosmos_policy.experiments.ffn_sparsity.run_profile import build_eval_config
    from cosmos_policy.experiments.robot.cosmos_utils import (
        get_action,
        get_model,
        init_t5_text_embeddings_cache,
        load_dataset_stats,
    )
    from cosmos_policy.utils.utils import set_seed_everywhere

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed_everywhere(args.seed)
    cfg = build_eval_config(args)
    init_t5_text_embeddings_cache(args.t5_embeddings)
    dataset_stats = load_dataset_stats(args.dataset_stats)
    build_started = time.perf_counter()
    model, _ = get_model(cfg)
    build_seconds = time.perf_counter() - build_started
    targets = discover_linear_targets(model)
    manifest = role_manifest(targets)
    manifest.update(
        {
            "expected_unique_linear_count": 454,
            "complete": manifest["unique_linear_count"] == 454
            and not manifest["unsupported"],
            "model_build_seconds": build_seconds,
            "gpu": {
                "visible_index": 0,
                "requested_physical_index": str(args.gpu),
                "name": torch.cuda.get_device_name(0),
                "uuid": str(torch.cuda.get_device_properties(0).uuid),
                "compute_capability": [
                    torch.cuda.get_device_capability(0)[0],
                    torch.cuda.get_device_capability(0)[1],
                ],
                "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            },
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
        }
    )
    (output_dir / "module_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({"module_manifest": manifest}, ensure_ascii=False))
    if not manifest["complete"]:
        raise RuntimeError("Cosmos Linear manifest is incomplete")
    candidates = build_candidates(args)
    if not candidates:
        return

    samples = list(
        iter_libero_profile_samples(
            args.data_dir,
            split=args.split,
            seed=args.seed,
            episodes_per_task=args.episodes_per_task,
            progress_fractions=args.progress_fractions,
            chunk_size=args.chunk_size,
            max_tasks=args.max_tasks,
            max_samples=args.max_samples,
            task_indices=args.task_indices,
        )
    )
    if not samples:
        raise RuntimeError("no evaluation samples")
    sample_manifest = [sample.metadata for sample in samples]
    sample_hash = hashlib.sha256(
        json.dumps(sample_manifest, sort_keys=True).encode("utf-8")
    ).hexdigest()

    dense_actions = []
    for index, sample in enumerate(samples):
        dense_actions.append(call_action(cfg, model, dataset_stats, sample, args, get_action))
        print(f"dense {index + 1}/{len(samples)} {sample.sample_id}", flush=True)

    signatures = {}
    calibration_manifest = []
    if any(mode != "none" for mode in args.permutations):
        collector = TemporalChannelSignatureCollector(targets, DELTA_ROLES)
        collector.install()
        calibration_samples = iter_libero_profile_samples(
            args.data_dir,
            split="calibration",
            seed=args.seed,
            episodes_per_task=args.episodes_per_task,
            progress_fractions=args.progress_fractions,
            chunk_size=args.chunk_size,
            max_tasks=args.max_tasks,
            max_samples=args.calibration_samples,
            task_indices=args.task_indices,
        )
        try:
            for sample in calibration_samples:
                calibration_manifest.append(sample.metadata)
                collector.begin_request()
                call_action(cfg, model, dataset_stats, sample, args, get_action)
                print(f"signature {sample.sample_id}", flush=True)
        finally:
            signatures = collector.finalize()
            collector.remove()
        torch.save(signatures, output_dir / "calibration_temporal_signatures.pt")

    theory = load_theory_inputs(args, classify_linear_role)
    with Path(args.roofline).open("r", encoding="utf-8") as handle:
        roofline = json.load(handle)
    bandwidth = roofline["device_copy"]["effective_bandwidth_gbps"] * 1e9
    theory_payload = {
        "request": theory,
        "uniform_reuse_scenarios": {
            str(reuse): {
                role: 100.0 * 0.8 * reuse * flops / theory["supported_total_flops"]
                for role, flops in theory["role_flops"].items()
            }
            for reuse in (0.25, 0.5, 0.75, 1.0)
        },
        "candidates": [theory_candidate(payload, theory) for payload in candidates],
        "measured_bandwidth_bytes_per_second": bandwidth,
    }
    (output_dir / "theoretical_ceilings.json").write_text(
        json.dumps(theory_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    summaries = []
    raw_action_path = output_dir / "action_metrics.jsonl"
    layer_path = output_dir / "layer_step_metrics.jsonl"
    candidate_path = output_dir / "candidates.jsonl"
    with (
        raw_action_path.open("w", encoding="utf-8") as action_handle,
        layer_path.open("w", encoding="utf-8") as layer_handle,
        candidate_path.open("w", encoding="utf-8") as candidate_handle,
    ):
        for permutation_mode in args.permutations:
            permutations = grouped_permutations(
                targets,
                signatures,
                permutation_mode,
            )
            if permutations:
                torch.save(
                    permutations,
                    output_dir / f"permutations_{permutation_mode}.pt",
                )
            for payload in candidates:
                specs = build_specs(payload, TemporalReuseSpec)
                module_specs = build_module_specs(
                    payload,
                    targets,
                    TemporalReuseSpec,
                )
                controller = TemporalActivationReuseController(
                    role_specs=specs,
                    module_specs=module_specs,
                    permutations=permutations,
                    collect_local_error=args.collect_local_error,
                )
                controller.install(model)
                action_rows = []
                allocation_rows = []
                all_layer_rows = []
                started = time.perf_counter()
                try:
                    for index, (sample, dense) in enumerate(
                        zip(samples, dense_actions)
                    ):
                        controller.begin_request()
                        candidate_action = call_action(
                            cfg,
                            model,
                            dataset_stats,
                            sample,
                            args,
                            get_action,
                        )
                        action = action_metrics(dense, candidate_action)
                        allocation = controller.request_summary()
                        rows = controller.request_rows()
                        action_rows.append(action)
                        allocation_rows.append(allocation)
                        all_layer_rows.append(rows)
                        action_handle.write(
                            json.dumps(
                                {
                                    **sample.metadata,
                                    "candidate_id": payload["candidate_id"],
                                    "permutation": permutation_mode,
                                    "action": action,
                                    "allocation": allocation,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        for row in rows:
                            layer_handle.write(
                                json.dumps(
                                    {
                                        **sample.metadata,
                                        "candidate_id": payload["candidate_id"],
                                        "permutation": permutation_mode,
                                        **row,
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                        action_handle.flush()
                        layer_handle.flush()
                        print(
                            f"{payload['candidate_id']} {permutation_mode} "
                            f"{index + 1}/{len(samples)} mae={action['mae']:.6f}",
                            flush=True,
                        )
                finally:
                    controller.restore()
                summary = summarize_candidate(
                    payload,
                    permutation_mode,
                    action_rows,
                    allocation_rows,
                    all_layer_rows,
                    theory,
                    bandwidth,
                )
                summary["oracle_wall_seconds"] = time.perf_counter() - started
                summaries.append(summary)
                decision = {
                    "candidate_id": payload["candidate_id"],
                    "permutation": permutation_mode,
                    "parent": "CTR0_dense_major"
                    if payload["candidate_id"] != "CTR0_dense_major"
                    else None,
                    "status": (
                        "eligible_for_delta_kernel"
                        if summary["eligible_for_delta_kernel"]
                        else "not_promoted"
                    ),
                    "quality_tiers": summary["quality_tiers"],
                    "promotion_gates": summary["promotion_gates"],
                    "ceilings": summary["ceilings"],
                }
                candidate_handle.write(
                    json.dumps(decision, ensure_ascii=False) + "\n"
                )
                candidate_handle.flush()
                print(json.dumps(decision, ensure_ascii=False), flush=True)

    report = {
        "schema_version": 1,
        "experiment": "cosmos_policy_temporal_activation_reuse",
        "oracle_only": True,
        "measured_sparse_kernel_speedup": False,
        "args": vars(args),
        "sample_manifest": sample_manifest,
        "sample_hash": sample_hash,
        "calibration_manifest": calibration_manifest,
        "module_manifest": manifest,
        "theory_inputs": theory,
        "roofline_inputs": {
            "path": str(args.roofline),
            "bandwidth_bytes_per_second": bandwidth,
        },
        "candidates": summaries,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_summary_csv(output_dir / "summary.csv", summaries)
    any_eligible = any(row["eligible_for_delta_kernel"] for row in summaries)
    decision = {
        "schema_version": 1,
        "stage": "CTR5_delta_gemm",
        "promoted": any_eligible,
        "decision": (
            "implement_triton_delta_gemm"
            if any_eligible
            else "stop_before_sparse_kernel"
        ),
        "reason": (
            "At least one candidate passed strict quality, post-warmup reuse, "
            "and bandwidth-aware benefit gates."
            if any_eligible
            else "No candidate passed the preregistered joint gates."
        ),
        "eligible_candidates": [
            row["candidate_id"]
            for row in summaries
            if row["eligible_for_delta_kernel"]
        ],
    }
    (output_dir / "promotion_decision.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(decision, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
