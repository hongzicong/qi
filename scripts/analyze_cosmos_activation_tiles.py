#!/usr/bin/env python3
"""Run Cosmos Policy input-activation tile oracle experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[1]
COSMOS_ROOT = Path("/mnt/others/model/cosmos-policy")
DEFAULT_MODEL_DIR = Path("/mnt/others/model/Cosmos-Policy-LIBERO-Predict2-2B")
DEFAULT_DATA_DIR = Path("/mnt/others/datasets/LIBERO-Cosmos-Policy/success_only/libero_10_regen")
DEFAULT_FLOPS_DIR = (
    WORKSPACE / "evaluate_results/inference_flops/20260814_l20x_task0/cosmos_policy"
)
DEFAULT_TIME_CSV = (
    WORKSPACE / "evaluate_results/linear_ffn_time_share/20260814_l20x_native_task0/summary.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gpu", default="1")
    parser.add_argument(
        "--preset",
        choices=("manifest", "screen", "scorer", "reorder", "formal", "custom"),
        default="screen",
    )
    parser.add_argument("--split", choices=("calibration", "test"), default="calibration")
    parser.add_argument("--max-samples", type=int, default=1)
    parser.add_argument("--calibration-samples", type=int, default=2)
    parser.add_argument("--roles", nargs="+", default=None)
    parser.add_argument("--keep-ratio", type=float, default=0.875)
    parser.add_argument("--channel-tile", type=int, default=32)
    parser.add_argument("--spatial-tile", type=int, nargs=2, default=(2, 2))
    parser.add_argument("--context-row-tile", type=int, default=16)
    parser.add_argument("--latent-row-tile", type=int, default=3)
    parser.add_argument("--scorer", choices=("activation_l2", "weighted_l2"), default="weighted_l2")
    parser.add_argument(
        "--reorders",
        nargs="+",
        choices=("none", "hotness", "coactivation"),
        default=("none",),
    )
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument(
        "--checkpoint", default=str(DEFAULT_MODEL_DIR / "Cosmos-Policy-LIBERO-Predict2-2B.pt")
    )
    parser.add_argument(
        "--dataset-stats", default=str(DEFAULT_MODEL_DIR / "libero_dataset_statistics.json")
    )
    parser.add_argument(
        "--t5-embeddings", default=str(DEFAULT_MODEL_DIR / "libero_t5_embeddings.pkl")
    )
    parser.add_argument(
        "--tokenizer-path", default=str(DEFAULT_MODEL_DIR / "tokenizer/tokenizer.pth")
    )
    parser.add_argument(
        "--model-config", default="cosmos_predict2_2b_480p_libero__inference_only"
    )
    parser.add_argument("--config-file", default="cosmos_policy/config/config.py")
    parser.add_argument("--episodes-per-task", type=int, default=5)
    parser.add_argument("--progress-fractions", type=float, nargs="+", default=(0.1, 0.3, 0.5, 0.7, 0.9))
    parser.add_argument("--task-indices", type=int, nargs="+", default=None)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--num-denoising-steps", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=195)
    parser.add_argument("--flip-images", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--flops-dir", default=str(DEFAULT_FLOPS_DIR))
    parser.add_argument("--time-summary-csv", default=str(DEFAULT_TIME_CSV))
    parser.add_argument("--collect-local-error", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def candidate(
    candidate_id: str,
    roles: list[str],
    keep: float,
    channel: int = 32,
    spatial: tuple[int, int] = (2, 2),
    context_rows: int = 16,
    latent_rows: int = 3,
    scorer: str = "weighted_l2",
) -> dict:
    return {
        "candidate_id": candidate_id,
        "roles": roles,
        "keep_ratio": keep,
        "channel_tile": channel,
        "spatial_tile": list(spatial),
        "context_row_tile": context_rows,
        "latent_row_tile": latent_rows,
        "scorer": scorer,
    }


def build_candidates(args: argparse.Namespace) -> list[dict]:
    all_roles = [
        "ffn_w1",
        "ffn_w2",
        "self_qkv",
        "self_o",
        "cross_q",
        "cross_o",
        "cross_kv",
        "adaln_in",
        "adaln_out",
        "time_mlp",
        "x_embed",
        "final_linear",
    ]
    if args.preset == "manifest":
        return []
    if args.preset == "custom":
        return [
            candidate(
                "CAT3_custom",
                args.roles or all_roles,
                args.keep_ratio,
                args.channel_tile,
                tuple(args.spatial_tile),
                args.context_row_tile,
                args.latent_row_tile,
                args.scorer,
            )
        ]
    if args.preset == "reorder":
        return [
            candidate(f"CAT2_ffn_w2_keep{int(ratio * 1000):04d}", ["ffn_w2"], ratio, 32, (1, 1), 1, 1)
            for ratio in (0.5, 0.625, 0.75, 0.875, 1.0)
        ]
    if args.preset == "formal":
        return [
            candidate(
                "CAT3_ffn_w2_1x1_c32_k750",
                ["ffn_w2"],
                0.75,
                32,
                (1, 1),
                1,
                1,
            ),
            candidate(
                "CAT3_ffn_w2_1x1_c32_k875",
                ["ffn_w2"],
                0.875,
                32,
                (1, 1),
                1,
                1,
            ),
            candidate(
                "CAT3_cross_spatial_1x1_c32_k750",
                ["cross_q", "cross_o"],
                0.75,
                32,
                (1, 1),
                1,
                1,
            ),
            candidate(
                "CAT3_cross_kv_r1_c32_k750",
                ["cross_kv"],
                0.75,
                32,
                (1, 1),
                1,
                1,
            ),
            candidate(
                "CAT3_bigroles_1x1_c16_k875",
                ["ffn_w1", "ffn_w2", "self_qkv", "self_o", "cross_q", "cross_o", "cross_kv"],
                0.875,
                16,
                (1, 1),
                1,
                1,
            ),
            candidate(
                "CAT3_bigroles_1x1_c16_k9375",
                ["ffn_w1", "ffn_w2", "self_qkv", "self_o", "cross_q", "cross_o", "cross_kv"],
                0.9375,
                16,
                (1, 1),
                1,
                1,
            ),
        ]
    if args.preset == "scorer":
        rows = []
        templates = [
            ("ffn_w2_k750", ["ffn_w2"], 0.75, 32, (1, 1), 1),
            ("ffn_w2_k800", ["ffn_w2"], 0.80, 32, (1, 1), 1),
            ("cross_spatial_k750", ["cross_q", "cross_o"], 0.75, 32, (1, 1), 1),
            ("cross_kv_k750", ["cross_kv"], 0.75, 32, (1, 1), 1),
            (
                "bigroles_k875",
                ["ffn_w1", "ffn_w2", "self_qkv", "self_o", "cross_q", "cross_o", "cross_kv"],
                0.875,
                16,
                (1, 1),
                1,
            ),
        ]
        for name, roles, keep, channel, spatial, context_rows in templates:
            for scorer in ("activation_l2", "weighted_l2"):
                rows.append(
                    candidate(
                        f"CAT1_{name}_{scorer}",
                        roles,
                        keep,
                        channel,
                        spatial,
                        context_rows,
                        1,
                        scorer,
                    )
                )
        return rows

    rows: list[dict] = [candidate("CAT0_keep100_all", all_roles, 1.0)]
    for spatial in ((1, 1), (1, 2), (2, 2), (2, 4), (4, 4)):
        rows.append(
            candidate(
                f"CAT1_ffn_w2_spatial{spatial[0]}x{spatial[1]}_c32_k750",
                ["ffn_w2"],
                0.75,
                32,
                spatial,
                1,
                1,
            )
        )
    for row_tile in (1, 4, 16, 32):
        rows.append(
            candidate(
                f"CAT1_cross_kv_r{row_tile}_c32_k750",
                ["cross_kv"],
                0.75,
                32,
                (1, 1),
                row_tile,
                1,
            )
        )
    for row_tile in (1, 3, 9):
        rows.append(
            candidate(
                f"CAT1_adaln_r{row_tile}_c32_k750",
                ["adaln_in", "adaln_out", "time_mlp"],
                0.75,
                32,
                (1, 1),
                1,
                row_tile,
            )
        )
    role_groups = {
        "ffn": ["ffn_w1", "ffn_w2"],
        "self_attn": ["self_qkv", "self_o"],
        "cross_spatial": ["cross_q", "cross_o"],
        "cross_context": ["cross_kv"],
        "boundary": ["adaln_in", "adaln_out", "time_mlp", "x_embed", "final_linear"],
    }
    for name, roles in role_groups.items():
        rows.append(candidate(f"CAT1_role_{name}_k750", roles, 0.75))
    for channel in (16, 32, 64, 128):
        rows.append(
            candidate(
                f"CAT1_bigroles_c{channel}_k875",
                ["ffn_w1", "ffn_w2", "self_qkv", "self_o", "cross_q", "cross_o", "cross_kv"],
                0.875,
                channel,
            )
        )
    return rows


def build_specs(payload: dict, classes) -> dict:
    ActivationTileSpec, spatial_roles, context_roles = classes
    specs = {}
    for role in payload["roles"]:
        row_tile = 1
        if role in context_roles:
            row_tile = payload["context_row_tile"]
        elif role not in spatial_roles:
            row_tile = payload["latent_row_tile"]
        specs[role] = ActivationTileSpec(
            role=role,
            keep_ratio=payload["keep_ratio"],
            channel_tile=payload["channel_tile"],
            scorer=payload["scorer"],
            spatial_tile=tuple(payload["spatial_tile"]),
            row_tile=row_tile,
        )
    return specs


def call_action(cfg, model, dataset_stats, sample, args, get_action):
    result = get_action(
        cfg,
        model,
        dataset_stats,
        sample.obs,
        sample.task_name,
        seed=args.seed,
        randomize_seed=False,
        num_denoising_steps_action=args.num_denoising_steps,
        generate_future_state_and_value_in_parallel=False,
    )
    return np.asarray(result["actions"], dtype=np.float32)


def load_theory_inputs(args, classify_linear_role) -> dict:
    with (Path(args.flops_dir) / "flops_metadata.json").open("r", encoding="utf-8") as handle:
        flops_metadata = json.load(handle)
    by_role = {}
    with (Path(args.flops_dir) / "linear_shapes.csv").open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            role, _ = classify_linear_role(row["module"])
            by_role[role] = by_role.get(role, 0.0) + float(row["flops_per_request"])
    time_row = None
    with Path(args.time_summary_csv).open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["backend"] == "cosmos_policy":
                time_row = row
                break
    if time_row is None:
        raise ValueError("Cosmos time baseline is missing")
    totals = flops_metadata["deterministic_totals"]
    return {
        "supported_total_flops": float(totals["supported_total_flops"]),
        "all_linear_flops": float(totals["all_linear_flops"]),
        "role_flops": by_role,
        "wall_ms": float(time_row["baseline_wall_median_ms"]),
        "all_linear_gpu_ms": float(time_row["all_linear_gpu_median_ms"]),
        "source_flops": str(Path(args.flops_dir)),
        "source_time": str(Path(args.time_summary_csv)),
    }


def summarize_candidate(
    payload: dict,
    reorder: str,
    metric_rows: list[dict],
    allocation_rows: list[dict],
    theory: dict,
    bootstrap_lower_bound,
) -> dict:
    cosine = [row["cosine"] for row in metric_rows]
    gripper = [row["gripper_sign_agreement"] for row in metric_rows]
    mae = [row["mae"] for row in metric_rows]
    rmse = [row["rmse"] for row in metric_rows]
    selected_flops = np.mean([row["logical_flops"] for row in allocation_rows])
    skipped_fraction = np.mean([row["physical_tile_skip_ratio"] for row in allocation_rows])
    active_ratio = np.mean([row["active_tile_ratio"] for row in allocation_rows])
    arithmetic_saved_flops = selected_flops * skipped_fraction
    arithmetic_e2e_pct = 100.0 * arithmetic_saved_flops / theory["supported_total_flops"]
    selected_linear_fraction = selected_flops / theory["all_linear_flops"]
    estimated_saved_ms = (
        theory["all_linear_gpu_ms"] * selected_linear_fraction * skipped_fraction
    )
    measured_linear_proxy_e2e_pct = 100.0 * estimated_saved_ms / theory["wall_ms"]
    by_role = {}
    all_role_names = sorted(
        {
            role
            for allocation in allocation_rows
            for role in allocation.get("by_role", {})
        }
    )
    for role in all_role_names:
        values = [allocation["by_role"][role] for allocation in allocation_rows]
        by_role[role] = {
            key: float(np.mean([value[key] for value in values]))
            for key in (
                "logical_flops",
                "active_tile_ratio",
                "activation_l2_coverage",
                "output_relative_l2_mean",
                "output_relative_l2_max",
            )
        }
    summary = {
        **payload,
        "reorder": reorder,
        "sample_count": len(metric_rows),
        "action": {
            "mae_mean": float(np.mean(mae)),
            "rmse_mean": float(np.mean(rmse)),
            "cosine_mean": float(np.mean(cosine)),
            "cosine_bootstrap95_lower": bootstrap_lower_bound(cosine),
            "gripper_sign_mean": float(np.mean(gripper)),
            "gripper_bootstrap95_lower": bootstrap_lower_bound(gripper),
        },
        "activation_tiles": {
            "active_tile_ratio": float(active_ratio),
            "physical_tile_skip_ratio": float(skipped_fraction),
            "activation_l2_coverage": float(
                np.mean([row["activation_l2_coverage"] for row in allocation_rows])
            ),
            "index_bytes": float(np.mean([row["index_bytes"] for row in allocation_rows])),
            "bitmask_bytes": float(np.mean([row["bitmask_bytes"] for row in allocation_rows])),
            "active_index_u16_bytes": float(
                np.mean([row["active_index_u16_bytes"] for row in allocation_rows])
            ),
            "by_role": by_role,
        },
        "ceilings": {
            "arithmetic_ideal_e2e_pct": float(arithmetic_e2e_pct),
            "measured_linear_efficiency_proxy_e2e_pct": float(measured_linear_proxy_e2e_pct),
            "estimated_linear_gpu_ms_saved": float(estimated_saved_ms),
            "selected_linear_flop_fraction": float(selected_linear_fraction),
            "note": (
                "Ideal assumes skipped activation tiles remove matching GEMM arithmetic. "
                "The time proxy scales the measured eager all-Linear GPU time by role FLOPs "
                "and tile skip; neither number is a measured sparse-kernel speedup."
            ),
        },
    }
    quality = summary["action"]
    summary["gates"] = {
        "cosine": bool(quality["cosine_bootstrap95_lower"] >= 0.999),
        "mae": bool(quality["mae_mean"] <= 0.003),
        "gripper": bool(quality["gripper_bootstrap95_lower"] >= 0.99),
        "tile_skip": bool(skipped_fraction >= 0.25),
        "arithmetic_ceiling": bool(arithmetic_e2e_pct >= 3.0),
        "time_proxy_ceiling": bool(measured_linear_proxy_e2e_pct >= 2.0),
    }
    summary["all_gates_pass"] = bool(all(summary["gates"].values()))
    return summary


def permutation_payload(mode, signatures, hotness_permutation, balanced_permutation):
    if mode == "none":
        return {}
    if mode == "hotness":
        return {name: hotness_permutation(value) for name, value in signatures.items()}
    return {name: balanced_permutation(value, 32) for name, value in signatures.items()}


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("COSMOS_POLICY_SKIP_EAGER_CHECKPOINT_DOWNLOADS", "1")
    os.environ.setdefault("COSMOS_POLICY_TOKENIZER_PATH", args.tokenizer_path)
    sys.path.insert(0, str(WORKSPACE / "src"))
    sys.path.insert(0, str(COSMOS_ROOT))

    import torch

    from qi.analysis.cosmos_activation_tiles import (
        ActivationTileController,
        ActivationTileSpec,
        CONTEXT_ROLES,
        FFNWeightPermutation,
        SPATIAL_ROLES,
        action_metrics,
        balanced_coactivation_permutation,
        bootstrap_lower_bound,
        classify_linear_role,
        collect_channel_signatures,
        discover_linear_targets,
        finalize_channel_signatures,
        hotness_permutation,
        role_manifest,
    )
    from cosmos_policy.experiments.ffn_sparsity.libero_data import iter_libero_profile_samples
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
            "complete": manifest["unique_linear_count"] == 454 and not manifest["unsupported"],
            "model_build_seconds": build_seconds,
            "gpu": {
                "visible_index": 0,
                "requested_physical_index": str(args.gpu),
                "name": torch.cuda.get_device_name(0),
                "uuid": str(torch.cuda.get_device_properties(0).uuid),
                "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            },
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
        }
    )
    (output_dir / "module_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"module_manifest": manifest}, ensure_ascii=False))
    if not manifest["complete"]:
        raise RuntimeError("Cosmos Linear manifest is incomplete; refusing to evaluate candidates")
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
        action = call_action(cfg, model, dataset_stats, sample, args, get_action)
        dense_actions.append(action)
        print(f"dense {index + 1}/{len(samples)} {sample.sample_id}")

    need_signatures = any(mode != "none" for mode in args.reorders)
    signatures = {}
    calibration_manifest = []
    if need_signatures:
        raw_signatures, handles = collect_channel_signatures(targets, "ffn_w2")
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
                call_action(cfg, model, dataset_stats, sample, args, get_action)
        finally:
            for handle in handles:
                handle.remove()
        signatures = finalize_channel_signatures(raw_signatures)
        if len(signatures) != 28:
            raise RuntimeError(f"expected 28 FFN W2 signatures, found {len(signatures)}")
        torch.save(signatures, output_dir / "calibration_ffn_w2_signatures.pt")

    theory = load_theory_inputs(args, classify_linear_role)
    summaries = []
    raw_path = output_dir / "action_metrics.jsonl"
    candidate_log = output_dir / "candidates.jsonl"
    with raw_path.open("w", encoding="utf-8") as raw_handle, candidate_log.open(
        "w", encoding="utf-8"
    ) as candidate_handle:
        for reorder in args.reorders:
            permutations = permutation_payload(
                reorder,
                signatures,
                hotness_permutation,
                balanced_coactivation_permutation,
            )
            permutation_context = (
                FFNWeightPermutation(targets, permutations) if permutations else nullcontext()
            )
            with permutation_context:
                for payload in candidates:
                    specs = build_specs(
                        payload,
                        (ActivationTileSpec, SPATIAL_ROLES, CONTEXT_ROLES),
                    )
                    controller = ActivationTileController(
                        specs, collect_local_error=args.collect_local_error
                    )
                    controller.install(model)
                    metric_rows = []
                    allocation_rows = []
                    started = time.perf_counter()
                    try:
                        for sample, dense in zip(samples, dense_actions):
                            controller.begin_request()
                            sparse = call_action(
                                cfg, model, dataset_stats, sample, args, get_action
                            )
                            metrics = action_metrics(dense, sparse)
                            allocation = controller.request_summary()
                            metric_rows.append(metrics)
                            allocation_rows.append(allocation)
                            raw_handle.write(
                                json.dumps(
                                    {
                                        **sample.metadata,
                                        "candidate_id": payload["candidate_id"],
                                        "reorder": reorder,
                                        "action": metrics,
                                        "allocation": allocation,
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            raw_handle.flush()
                    finally:
                        controller.restore()
                    summary = summarize_candidate(
                        payload,
                        reorder,
                        metric_rows,
                        allocation_rows,
                        theory,
                        bootstrap_lower_bound,
                    )
                    summary["oracle_wall_seconds"] = time.perf_counter() - started
                    summaries.append(summary)
                    decision = {
                        "candidate_id": payload["candidate_id"],
                        "parent": "CAT0" if payload["candidate_id"] != "CAT0_keep100_all" else None,
                        "reorder": reorder,
                        "status": "eligible_for_kernel" if summary["all_gates_pass"] else "not_promoted",
                        "gates": summary["gates"],
                        "action": summary["action"],
                        "activation_tiles": {
                            key: summary["activation_tiles"][key]
                            for key in (
                                "active_tile_ratio",
                                "physical_tile_skip_ratio",
                                "activation_l2_coverage",
                            )
                        },
                        "ceilings": summary["ceilings"],
                    }
                    candidate_handle.write(json.dumps(decision, ensure_ascii=False) + "\n")
                    candidate_handle.flush()
                    print(json.dumps(decision, ensure_ascii=False))

    report = {
        "schema_version": 1,
        "experiment": "cosmos_policy_all_linear_activation_tiles",
        "oracle_only": True,
        "measured_sparse_kernel_speedup": False,
        "args": vars(args),
        "sample_manifest": sample_manifest,
        "sample_hash": sample_hash,
        "calibration_manifest": calibration_manifest,
        "module_manifest": manifest,
        "theory_inputs": theory,
        "candidates": summaries,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "candidate_id",
            "reorder",
            "sample_count",
            "keep_ratio",
            "channel_tile",
            "spatial_tile",
            "roles",
            "mae_mean",
            "cosine_mean",
            "cosine_bootstrap95_lower",
            "gripper_bootstrap95_lower",
            "physical_tile_skip_ratio",
            "activation_l2_coverage",
            "arithmetic_ideal_e2e_pct",
            "measured_linear_efficiency_proxy_e2e_pct",
            "all_gates_pass",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in summaries:
            writer.writerow(
                {
                    "candidate_id": row["candidate_id"],
                    "reorder": row["reorder"],
                    "sample_count": row["sample_count"],
                    "keep_ratio": row["keep_ratio"],
                    "channel_tile": row["channel_tile"],
                    "spatial_tile": "x".join(map(str, row["spatial_tile"])),
                    "roles": ",".join(row["roles"]),
                    "mae_mean": row["action"]["mae_mean"],
                    "cosine_mean": row["action"]["cosine_mean"],
                    "cosine_bootstrap95_lower": row["action"]["cosine_bootstrap95_lower"],
                    "gripper_bootstrap95_lower": row["action"]["gripper_bootstrap95_lower"],
                    "physical_tile_skip_ratio": row["activation_tiles"]["physical_tile_skip_ratio"],
                    "activation_l2_coverage": row["activation_tiles"]["activation_l2_coverage"],
                    "arithmetic_ideal_e2e_pct": row["ceilings"]["arithmetic_ideal_e2e_pct"],
                    "measured_linear_efficiency_proxy_e2e_pct": row["ceilings"][
                        "measured_linear_efficiency_proxy_e2e_pct"
                    ],
                    "all_gates_pass": row["all_gates_pass"],
                }
            )
    print(f"wrote {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
