#!/usr/bin/env python3
"""Run the Cosmos contribution-bucket temporal-tile preflight."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from collections import defaultdict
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
DEFAULT_OPTIMIZED_CSV = (
    WORKSPACE
    / "evaluate_results/linear_ffn_time_share/"
    "20260814_l20x_graph_compile_task0/summary.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--calibration-per-task", type=int, default=2)
    parser.add_argument("--heldout-per-task", type=int, default=5)
    parser.add_argument("--replay-per-task", type=int, default=1)
    parser.add_argument("--task-indices", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--row-tile", type=int, default=128)
    parser.add_argument(
        "--channel-tiles",
        type=int,
        nargs="+",
        default=(64, 128, 256),
    )
    parser.add_argument("--primary-channel-tile", type=int, default=128)
    parser.add_argument("--reuse-grid-denominator", type=int, default=128)
    parser.add_argument("--max-reuse", type=float, default=0.75)
    parser.add_argument("--loss-reference-channel-tile", type=int, default=64)
    parser.add_argument("--seed", type=int, default=195)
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
    parser.add_argument("--num-denoising-steps", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument(
        "--flip-images",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--flops-dir", default=str(DEFAULT_FLOPS_DIR))
    parser.add_argument("--time-summary-csv", default=str(DEFAULT_TIME_CSV))
    parser.add_argument("--optimized-summary-csv", default=str(DEFAULT_OPTIMIZED_CSV))
    parser.add_argument(
        "--run-action-replay",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def balanced_samples(args, iterator, split: str, per_task: int):
    samples = []
    for task_id in args.task_indices:
        selected = list(
            iterator(
                args.data_dir,
                split=split,
                seed=args.seed,
                episodes_per_task=args.episodes_per_task,
                progress_fractions=args.progress_fractions,
                chunk_size=args.chunk_size,
                max_tasks=None,
                max_samples=per_task,
                task_indices=[task_id],
            )
        )
        if len(selected) != per_task:
            raise RuntimeError(
                f"task {task_id} split {split} produced "
                f"{len(selected)} samples, expected {per_task}"
            )
        samples.extend(selected)
    return samples


def add_tensor(
    totals: dict[tuple, object],
    counts: defaultdict[tuple, int],
    key: tuple,
    value,
) -> None:
    detached = value.detach().float()
    if key not in totals:
        totals[key] = detached.clone()
    else:
        totals[key].add_(detached)
    counts[key] += 1


def average_orders(totals, counts, static_tile_order, tile_selection):
    result = {}
    for key, total in totals.items():
        candidate_id = key[0]
        averaged = total / counts[key]
        if tile_selection[candidate_id] == "prefix":
            order = static_tile_order(averaged.new_zeros(averaged.shape))
        else:
            order = static_tile_order(averaged)
        result[key] = order.cpu()
    return result


def percentile_summary(values):
    array = np.asarray(list(values), dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def load_optimized_wall(path: str) -> float:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["backend"] == "cosmos_policy":
                return float(row["wall_median_ms"])
    raise ValueError("cosmos_policy optimized timing row not found")


def main() -> None:
    args = parse_args()
    if args.primary_channel_tile not in args.channel_tiles:
        raise ValueError("primary channel tile must be in channel tiles")
    if args.loss_reference_channel_tile not in args.channel_tiles:
        raise ValueError("loss reference channel tile must be in channel tiles")
    if args.reuse_grid_denominator <= 0:
        raise ValueError("reuse grid denominator must be positive")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("COSMOS_POLICY_SKIP_EAGER_CHECKPOINT_DOWNLOADS", "1")
    os.environ.setdefault("COSMOS_POLICY_TOKENIZER_PATH", args.tokenizer_path)
    sys.path.insert(0, str(WORKSPACE / "src"))
    sys.path.insert(0, str(WORKSPACE / "scripts"))
    sys.path.insert(0, str(COSMOS_ROOT))

    import torch

    from analyze_cosmos_activation_tiles import call_action, load_theory_inputs
    from qi.analysis.cosmos_activation_tiles import (
        action_metrics,
        classify_linear_role,
        discover_linear_targets,
        role_manifest,
    )
    from qi.analysis.cosmos_temporal_concentration import (
        ContributionSignatureAccumulator,
        TemporalDeltaStream,
        bootstrap_lower_bound,
        combined_weight_energy,
        concentration_candidates,
        group_linear_targets,
        grouped_contribution_permutations,
        matched_loss_reuse,
        pack_tile_contribution_energy,
        reuse_tile_count,
        row_channel_contribution_energy,
        static_tile_order,
    )
    from qi.analysis.cosmos_temporal_reuse import (
        TEMPORAL_DELTA_ROLES,
        TemporalActivationReuseController,
        TemporalReuseSpec,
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
                "compute_capability": list(torch.cuda.get_device_capability(0)),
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
    if not manifest["complete"]:
        raise RuntimeError("Cosmos Linear manifest is incomplete")

    grouped_targets = group_linear_targets(targets)
    weights_cpu = combined_weight_energy(grouped_targets)
    weights_gpu = {
        group: value.to("cuda") for group, value in weights_cpu.items()
    }
    candidates = concentration_candidates()
    calibration_samples = balanced_samples(
        args,
        iter_libero_profile_samples,
        "calibration",
        args.calibration_per_task,
    )
    heldout_samples = balanced_samples(
        args,
        iter_libero_profile_samples,
        "test",
        args.heldout_per_task,
    )
    calibration_manifest = [sample.metadata for sample in calibration_samples]
    heldout_manifest = [sample.metadata for sample in heldout_samples]
    manifest_hash = hashlib.sha256(
        json.dumps(
            {
                "calibration": calibration_manifest,
                "heldout": heldout_manifest,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    signature_accumulator = ContributionSignatureAccumulator()
    signature_stream = TemporalDeltaStream(
        grouped_targets,
        signature_accumulator.observe,
    )
    signature_stream.install()
    try:
        for index, sample in enumerate(calibration_samples):
            signature_stream.begin_request()
            call_action(cfg, model, dataset_stats, sample, args, get_action)
            print(
                f"signature {index + 1}/{len(calibration_samples)} "
                f"{sample.sample_id}",
                flush=True,
            )
    finally:
        signature_stream.remove()
    signatures = signature_accumulator.finalize()
    missing = sorted(set(grouped_targets) - set(signatures))
    if missing:
        raise RuntimeError(f"missing temporal signatures for {missing[:5]}")
    permutations = {
        candidate.candidate_id: grouped_contribution_permutations(
            signatures,
            weights_cpu,
            candidate,
        )
        for candidate in candidates
    }
    torch.save(signatures, output_dir / "calibration_contribution_signatures.pt")
    torch.save(permutations, output_dir / "candidate_permutations.pt")

    calibration_totals = {}
    calibration_counts: defaultdict[tuple, int] = defaultdict(int)

    def observe_calibration(group, step, delta):
        row_energy = row_channel_contribution_energy(
            delta,
            weights_gpu[group],
            args.row_tile,
        )
        for candidate in candidates:
            permutation = permutations[candidate.candidate_id][group]
            for channel_tile in args.channel_tiles:
                energy = pack_tile_contribution_energy(
                    row_energy,
                    permutation,
                    channel_tile,
                )
                add_tensor(
                    calibration_totals,
                    calibration_counts,
                    (candidate.candidate_id, channel_tile, group, step),
                    energy,
                )

    calibration_stream = TemporalDeltaStream(grouped_targets, observe_calibration)
    calibration_stream.install()
    try:
        for index, sample in enumerate(calibration_samples):
            calibration_stream.begin_request()
            call_action(cfg, model, dataset_stats, sample, args, get_action)
            print(
                f"mask-calibration {index + 1}/{len(calibration_samples)} "
                f"{sample.sample_id}",
                flush=True,
            )
    finally:
        calibration_stream.remove()
    frozen_orders = average_orders(
        calibration_totals,
        calibration_counts,
        static_tile_order,
        {
            candidate.candidate_id: candidate.tile_selection
            for candidate in candidates
        },
    )
    torch.save(frozen_orders, output_dir / "static_tile_orders.pt")

    denominator = args.reuse_grid_denominator
    max_index = math.floor(args.max_reuse * denominator + 1e-12)
    reuse_grid = tuple(index / denominator for index in range(max_index + 1))
    heldout_reused = {}
    heldout_total = {}
    heldout_work_total_flops: defaultdict[tuple, float] = defaultdict(float)
    heldout_work_saved_flops = {}
    heldout_work_total_tiles: defaultdict[tuple, int] = defaultdict(int)
    heldout_work_reused_tiles = {}
    reuse_counts = {}
    dense_replay_actions = {}
    current_task = -1

    def observe_heldout(group, step, delta):
        row_energy = row_channel_contribution_energy(
            delta,
            weights_gpu[group],
            args.row_tile,
        )
        width = int(delta.shape[-1])
        rows = int(delta.numel() // width)
        output_features = sum(
            int(target.module.out_features) for target in grouped_targets[group]
        )
        logical_flops = float(2 * rows * width * output_features)
        for channel_tile in args.channel_tiles:
            channel_groups = math.ceil(width / channel_tile)
            physical_tiles = int(row_energy.shape[0] * channel_groups)
            work_key = (channel_tile, current_task)
            heldout_work_total_flops[work_key] += logical_flops
            heldout_work_total_tiles[work_key] += physical_tiles
            counts = np.asarray(
                [reuse_tile_count(channel_groups, ratio) for ratio in reuse_grid],
                dtype=np.int64,
            )
            reused_channels = np.minimum(width, counts * channel_tile)
            if work_key not in heldout_work_saved_flops:
                heldout_work_saved_flops[work_key] = np.zeros(
                    len(reuse_grid), dtype=np.float64
                )
                heldout_work_reused_tiles[work_key] = np.zeros(
                    len(reuse_grid), dtype=np.int64
                )
            heldout_work_saved_flops[work_key] += (
                logical_flops * reused_channels / width
            )
            heldout_work_reused_tiles[work_key] += (
                int(row_energy.shape[0]) * counts
            )
        for candidate in candidates:
            candidate_id = candidate.candidate_id
            permutation = permutations[candidate_id][group]
            for channel_tile in args.channel_tiles:
                energy = pack_tile_contribution_energy(
                    row_energy,
                    permutation,
                    channel_tile,
                )
                order = frozen_orders[
                    (candidate_id, channel_tile, group, step)
                ].to(energy.device)
                ordered = energy.gather(1, order)
                cumulative = ordered.double().cumsum(dim=1).sum(dim=0)
                key = (candidate_id, channel_tile, current_task)
                channel_groups = energy.shape[1]
                count_key = (energy.device, channel_groups)
                if count_key not in reuse_counts:
                    reuse_counts[count_key] = torch.tensor(
                        [
                            reuse_tile_count(channel_groups, ratio)
                            for ratio in reuse_grid
                        ],
                        device=energy.device,
                        dtype=torch.long,
                    )
                counts = reuse_counts[count_key]
                reused_curve = cumulative.new_zeros(counts.shape)
                nonzero = counts > 0
                reused_curve[nonzero] = cumulative.index_select(
                    0, counts[nonzero] - 1
                )
                if key not in heldout_total:
                    heldout_total[key] = cumulative[-1].detach().clone()
                    heldout_reused[key] = reused_curve.detach().clone()
                else:
                    heldout_total[key].add_(cumulative[-1])
                    heldout_reused[key].add_(reused_curve)

    heldout_stream = TemporalDeltaStream(grouped_targets, observe_heldout)
    heldout_stream.install()
    replay_selected = defaultdict(int)
    try:
        for index, sample in enumerate(heldout_samples):
            current_task = int(sample.metadata["task_id"])
            heldout_stream.begin_request()
            action = call_action(cfg, model, dataset_stats, sample, args, get_action)
            if replay_selected[current_task] < args.replay_per_task:
                dense_replay_actions[sample.sample_id] = action
                replay_selected[current_task] += 1
            print(
                f"heldout {index + 1}/{len(heldout_samples)} {sample.sample_id}",
                flush=True,
            )
    finally:
        heldout_stream.remove()

    task_ids = sorted({int(sample.metadata["task_id"]) for sample in heldout_samples})
    curves = {}
    work_curves = {}
    for candidate in candidates:
        candidate_id = candidate.candidate_id
        for channel_tile in args.channel_tiles:
            for task_id in task_ids:
                key = (candidate_id, channel_tile, task_id)
                total = float(heldout_total[key].item())
                if total <= 0:
                    raise RuntimeError(
                        f"zero held-out energy for {candidate_id}, BK={channel_tile}, "
                        f"task={task_id}"
                    )
                reused_values = heldout_reused[key].cpu().numpy()
                curves[key] = {
                    ratio: float(reused_values[index] / total)
                    for index, ratio in enumerate(reuse_grid)
                }
    for channel_tile in args.channel_tiles:
        for task_id in task_ids:
            total_flops = heldout_work_total_flops[(channel_tile, task_id)]
            total_tiles = heldout_work_total_tiles[(channel_tile, task_id)]
            if total_flops <= 0 or total_tiles <= 0:
                raise RuntimeError(
                    f"zero work total for BK={channel_tile}, task={task_id}"
                )
            work_curves[(channel_tile, task_id)] = {
                ratio: {
                    "actual_flop_reuse": heldout_work_saved_flops[
                        (channel_tile, task_id)
                    ][index]
                    / total_flops,
                    "actual_physical_reuse": heldout_work_reused_tiles[
                        (channel_tile, task_id)
                    ][index]
                    / total_tiles,
                }
                for index, ratio in enumerate(reuse_grid)
            }

    primary = args.primary_channel_tile
    loss_reference = args.loss_reference_channel_tile
    identity_id = "CTC0_identity"
    fullsort_id = "CTC1_weighted_fullsort"
    task_limits = {
        task_id: curves[(identity_id, loss_reference, task_id)][0.25]
        for task_id in task_ids
    }
    matched = {}
    matched_work = {}
    gains = {}
    identity_matched_primary = {
        task_id: matched_loss_reuse(
            curves[(identity_id, primary, task_id)],
            task_limits[task_id],
        )
        for task_id in task_ids
    }
    identity_actual_primary = {
        task_id: work_curves[(primary, task_id)][
            identity_matched_primary[task_id]
        ]["actual_flop_reuse"]
        for task_id in task_ids
    }
    for candidate in candidates:
        candidate_id = candidate.candidate_id
        matched[candidate_id] = {
            task_id: matched_loss_reuse(
                curves[(candidate_id, primary, task_id)],
                task_limits[task_id],
            )
            for task_id in task_ids
        }
        matched_work[candidate_id] = {
            task_id: work_curves[(primary, task_id)][
                matched[candidate_id][task_id]
            ]
            for task_id in task_ids
        }
        gains[candidate_id] = {
            task_id: matched_work[candidate_id][task_id]["actual_flop_reuse"]
            / identity_actual_primary[task_id]
            - 1.0
            for task_id in task_ids
        }

    fullsort_gain_mean = float(np.mean(list(gains[fullsort_id].values())))
    summaries = []
    for candidate in candidates:
        candidate_id = candidate.candidate_id
        gain_values = list(gains[candidate_id].values())
        gain_mean = float(np.mean(gain_values))
        gain_lower = bootstrap_lower_bound(gain_values)
        recovery = (
            gain_mean / fullsort_gain_mean if fullsort_gain_mean > 0 else 0.0
        )
        is_microblock = candidate.microblock in {4, 8, 16, 32}
        structural_pass = (
            is_microblock and gain_lower >= 0.20 and recovery >= 0.80
        )
        summaries.append(
            {
                **candidate.payload(),
                "primary_bk": primary,
                "loss_reference_bk": loss_reference,
                "identity_loss_task_mean": float(
                    np.mean(list(task_limits.values()))
                ),
                "matched_reuse": percentile_summary(
                    matched[candidate_id].values()
                ),
                "actual_flop_reuse": percentile_summary(
                    row["actual_flop_reuse"]
                    for row in matched_work[candidate_id].values()
                ),
                "actual_physical_reuse": percentile_summary(
                    row["actual_physical_reuse"]
                    for row in matched_work[candidate_id].values()
                ),
                "reuse_gain": {
                    **percentile_summary(gain_values),
                    "bootstrap95_lower": gain_lower,
                },
                "fullsort_gain_recovery": recovery,
                "structural_pass": structural_pass,
            }
        )

    candidate_ids = [candidate.candidate_id for candidate in candidates]
    summary_by_id = {row["candidate_id"]: row for row in summaries}
    bk_sensitivity = []
    for channel_tile in args.channel_tiles:
        identity_matched = {
            task_id: matched_loss_reuse(
                curves[(identity_id, channel_tile, task_id)],
                task_limits[task_id],
            )
            for task_id in task_ids
        }
        identity_actual = {
            task_id: work_curves[(channel_tile, task_id)][
                identity_matched[task_id]
            ]["actual_flop_reuse"]
            for task_id in task_ids
        }
        fullsort_matched = {
            task_id: matched_loss_reuse(
                curves[(fullsort_id, channel_tile, task_id)],
                task_limits[task_id],
            )
            for task_id in task_ids
        }
        fullsort_gains = {
            task_id: work_curves[(channel_tile, task_id)][
                fullsort_matched[task_id]
            ]["actual_flop_reuse"]
            / identity_actual[task_id]
            - 1.0
            for task_id in task_ids
        }
        fullsort_gain_mean = float(np.mean(list(fullsort_gains.values())))
        for candidate_id in candidate_ids:
            candidate_matched = {
                task_id: matched_loss_reuse(
                    curves[(candidate_id, channel_tile, task_id)],
                    task_limits[task_id],
                )
                for task_id in task_ids
            }
            candidate_work = {
                task_id: work_curves[(channel_tile, task_id)][
                    candidate_matched[task_id]
                ]
                for task_id in task_ids
            }
            candidate_gains = {
                task_id: candidate_work[task_id]["actual_flop_reuse"]
                / identity_actual[task_id]
                - 1.0
                for task_id in task_ids
            }
            gain_values = list(candidate_gains.values())
            gain_mean = float(np.mean(gain_values))
            bk_sensitivity.append(
                {
                    "candidate_id": candidate_id,
                    "channel_tile": channel_tile,
                    "identity_matched_reuse": percentile_summary(
                        identity_matched.values()
                    ),
                    "matched_reuse": percentile_summary(
                        candidate_matched.values()
                    ),
                    "actual_flop_reuse": percentile_summary(
                        row["actual_flop_reuse"]
                        for row in candidate_work.values()
                    ),
                    "actual_physical_reuse": percentile_summary(
                        row["actual_physical_reuse"]
                        for row in candidate_work.values()
                    ),
                    "reuse_gain": {
                        **percentile_summary(gain_values),
                        "bootstrap95_lower": bootstrap_lower_bound(gain_values),
                    },
                    "fullsort_gain_recovery": (
                        gain_mean / fullsort_gain_mean
                        if fullsort_gain_mean > 0
                        else 0.0
                    ),
                }
            )

    microblock_summaries = [
        row for row in summaries if row["microblock"] in {4, 8, 16, 32}
    ]
    best_microblock = max(
        microblock_summaries,
        key=lambda row: (
            row["reuse_gain"]["bootstrap95_lower"],
            row["reuse_gain"]["mean"],
            -row["microblock"],
            -row["bucket_count"],
        ),
    )
    best_id = best_microblock["candidate_id"]
    best_reuse = float(best_microblock["actual_flop_reuse"]["mean"])
    prefix_summaries = [
        row for row in summaries if row["tile_selection"] == "prefix"
    ]
    best_prefix = max(
        prefix_summaries,
        key=lambda row: (
            row["actual_flop_reuse"]["mean"],
            row["reuse_gain"]["bootstrap95_lower"],
            -row["microblock"],
            -row["local_partitions"],
        ),
    )

    theory = load_theory_inputs(args, classify_linear_role)
    target_flops = sum(
        theory["role_flops"].get(role, 0.0)
        for role in TEMPORAL_DELTA_ROLES
    )
    optimized_wall = load_optimized_wall(args.optimized_summary_csv)

    def project_time(candidate_id, reuse_ratio):
        saved_flops = 0.8 * reuse_ratio * target_flops
        linear_saved_ms = (
            theory["all_linear_gpu_ms"]
            * saved_flops
            / theory["all_linear_flops"]
        )
        return {
            "candidate_id": candidate_id,
            "matched_reuse_ratio": reuse_ratio,
            "target_role_flops": target_flops,
            "saved_flops": saved_flops,
            "arithmetic_e2e_pct": 100.0
            * saved_flops
            / theory["supported_total_flops"],
            "linear_time_ceiling_saved_ms": linear_saved_ms,
            "share_of_all_linear_pct": 100.0
            * linear_saved_ms
            / theory["all_linear_gpu_ms"],
            "share_of_core_gpu_pct": 100.0 * linear_saved_ms / 87.1420775,
            "share_of_request_gpu_pct": 100.0
            * linear_saved_ms
            / 217.8934795,
            "share_of_eager_wall_pct": 100.0
            * linear_saved_ms
            / theory["wall_ms"],
            "share_of_graph_compile_wall_pct": 100.0
            * linear_saved_ms
            / optimized_wall,
            "note": (
                "This is a pre-overhead Linear-efficiency ceiling, not a "
                "measured end-to-end speedup."
            ),
        }

    candidate_time_projections = {
        row["candidate_id"]: project_time(
            row["candidate_id"],
            float(row["actual_flop_reuse"]["mean"]),
        )
        for row in summaries
    }
    time_projection = candidate_time_projections[best_id]

    replay_rows = []
    if args.run_action_replay:
        replay_samples = [
            sample
            for sample in heldout_samples
            if sample.sample_id in dense_replay_actions
        ]
        replay_ids = list(
            dict.fromkeys(
                [identity_id, fullsort_id, best_id]
                + [row["candidate_id"] for row in prefix_summaries]
            )
        )
        for candidate_id in replay_ids:
            ratio = (
                0.25
                if candidate_id == identity_id
                else float(summary_by_id[candidate_id]["matched_reuse"]["mean"])
            )
            role_specs = {
                role: TemporalReuseSpec(
                    role=role,
                    reuse_ratio=ratio,
                    row_tile=args.row_tile,
                    channel_tile=primary,
                    scorer="weighted_delta_l2",
                )
                for role in TEMPORAL_DELTA_ROLES
            }
            candidate_orders = {
                (group, step): order
                for (stored_id, channel_tile, group, step), order in frozen_orders.items()
                if stored_id == candidate_id and channel_tile == primary
            }
            candidate_permutations = (
                {}
                if candidate_id == identity_id
                else permutations[candidate_id]
            )
            controller = TemporalActivationReuseController(
                role_specs=role_specs,
                permutations=candidate_permutations,
                static_reuse_orders=candidate_orders,
                collect_local_error=False,
            )
            controller.install(model)
            try:
                for sample in replay_samples:
                    controller.begin_request()
                    action = call_action(
                        cfg,
                        model,
                        dataset_stats,
                        sample,
                        args,
                        get_action,
                    )
                    metrics = action_metrics(
                        dense_replay_actions[sample.sample_id],
                        action,
                    )
                    replay_rows.append(
                        {
                            "candidate_id": candidate_id,
                            "reuse_ratio": ratio,
                            "sample_id": sample.sample_id,
                            "task_id": int(sample.metadata["task_id"]),
                            **metrics,
                        }
                    )
                    print(
                        f"replay {candidate_id} {sample.sample_id}",
                        flush=True,
                    )
            finally:
                controller.restore()

    replay_summary = {}
    for candidate_id in sorted({row["candidate_id"] for row in replay_rows}):
        rows = [row for row in replay_rows if row["candidate_id"] == candidate_id]
        replay_summary[candidate_id] = {
            "sample_count": len(rows),
            "mae_mean": float(np.mean([row["mae"] for row in rows])),
            "cosine_mean": float(np.mean([row["cosine"] for row in rows])),
            "cosine_bootstrap95_lower": bootstrap_lower_bound(
                row["cosine"] for row in rows
            ),
            "gripper_sign_mean": float(
                np.mean([row["gripper_sign_agreement"] for row in rows])
            ),
            "gripper_bootstrap95_lower": bootstrap_lower_bound(
                row["gripper_sign_agreement"] for row in rows
            ),
        }
        replay_summary[candidate_id]["strict_quality_pass"] = bool(
            replay_summary[candidate_id]["mae_mean"] <= 0.003
            and replay_summary[candidate_id]["cosine_bootstrap95_lower"] >= 0.999
            and replay_summary[candidate_id]["gripper_bootstrap95_lower"] >= 0.99
        )

    curve_payload = []
    for (candidate_id, channel_tile, task_id), curve in sorted(curves.items()):
        for ratio, loss in curve.items():
            curve_payload.append(
                {
                    "candidate_id": candidate_id,
                    "channel_tile": channel_tile,
                    "task_id": task_id,
                    "reuse_ratio": ratio,
                    "reused_energy_fraction": loss,
                }
            )
    with (output_dir / "concentration_curves.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curve_payload[0]))
        writer.writeheader()
        writer.writerows(curve_payload)
    work_payload = []
    for (channel_tile, task_id), curve in sorted(work_curves.items()):
        for ratio, work in curve.items():
            work_payload.append(
                {
                    "channel_tile": channel_tile,
                    "task_id": task_id,
                    "reuse_ratio": ratio,
                    **work,
                }
            )
    with (output_dir / "actual_work_curves.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(work_payload[0]))
        writer.writeheader()
        writer.writerows(work_payload)
    if replay_rows:
        with (output_dir / "action_replay.jsonl").open(
            "w",
            encoding="utf-8",
        ) as handle:
            for row in replay_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output_dir / "candidates.jsonl").open(
        "w",
        encoding="utf-8",
    ) as handle:
        for row in summaries:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    structural_pass = bool(best_microblock["structural_pass"])
    prefix_structural_pass = bool(
        best_prefix["actual_flop_reuse"]["mean"] >= 0.25
        and best_prefix["fullsort_gain_recovery"] >= 0.80
        and best_prefix["reuse_gain"]["bootstrap95_lower"] > 0.0
    )

    def passes_prefix_structural_gate(row):
        return bool(
            row["actual_flop_reuse"]["mean"] >= 0.25
            and row["fullsort_gain_recovery"] >= 0.80
            and row["reuse_gain"]["bootstrap95_lower"] > 0.0
        )

    quality_passing_prefixes = [
        row
        for row in prefix_summaries
        if replay_summary.get(row["candidate_id"], {}).get(
            "strict_quality_pass", False
        )
    ]
    best_quality_prefix = (
        max(
            quality_passing_prefixes,
            key=lambda row: (
                row["actual_flop_reuse"]["mean"],
                row["reuse_gain"]["bootstrap95_lower"],
                row["microblock"],
                -replay_summary[row["candidate_id"]]["mae_mean"],
            ),
        )
        if quality_passing_prefixes
        else None
    )
    prefix_quality_pass = best_quality_prefix is not None
    pre_kernel_passing_prefixes = [
        row
        for row in quality_passing_prefixes
        if passes_prefix_structural_gate(row)
        and candidate_time_projections[row["candidate_id"]][
            "share_of_graph_compile_wall_pct"
        ]
        >= 2.0
    ]
    best_pre_kernel_prefix = (
        max(
            pre_kernel_passing_prefixes,
            key=lambda row: (
                row["actual_flop_reuse"]["mean"],
                row["microblock"],
            ),
        )
        if pre_kernel_passing_prefixes
        else None
    )
    decision = {
        "structural_pass": structural_pass,
        "best_microblock_candidate": best_id,
        "best_microblock_gain_bootstrap95_lower": best_microblock[
            "reuse_gain"
        ]["bootstrap95_lower"],
        "best_microblock_fullsort_gain_recovery": best_microblock[
            "fullsort_gain_recovery"
        ],
        "gate": {
            "actual_flop_reuse_min": 0.25,
            "fullsort_gain_recovery_min": 0.80,
            "reuse_gain_bootstrap95_lower_min_exclusive": 0.0,
            "mae_mean_max": 0.003,
            "cosine_bootstrap95_lower_min": 0.999,
            "gripper_bootstrap95_lower_min": 0.99,
            "predicted_graph_compile_wall_speedup_min_pct": 2.0,
            "all_gates_must_pass_same_candidate": True,
        },
        "hardware_economic": None,
        "best_prefix_candidate": best_prefix["candidate_id"],
        "prefix_structural_pass": prefix_structural_pass,
        "prefix_strict_quality_pass": prefix_quality_pass,
        "best_strict_quality_prefix_candidate": (
            None
            if best_quality_prefix is None
            else best_quality_prefix["candidate_id"]
        ),
        "strict_quality_prefix_candidate_count": len(quality_passing_prefixes),
        "best_strict_quality_prefix_structural_pass": bool(
            best_quality_prefix is not None
            and passes_prefix_structural_gate(best_quality_prefix)
        ),
        "best_strict_quality_prefix_time_ceiling_pct": (
            None
            if best_quality_prefix is None
            else candidate_time_projections[best_quality_prefix["candidate_id"]][
                "share_of_graph_compile_wall_pct"
            ]
        ),
        "best_strict_quality_prefix_time_ceiling_gate_pass": bool(
            best_quality_prefix is not None
            and candidate_time_projections[best_quality_prefix["candidate_id"]][
                "share_of_graph_compile_wall_pct"
            ]
            >= 2.0
        ),
        "same_candidate_pre_kernel_gate_pass": best_pre_kernel_prefix is not None,
        "best_pre_kernel_candidate": (
            None
            if best_pre_kernel_prefix is None
            else best_pre_kernel_prefix["candidate_id"]
        ),
        "prefix_promoted_to_kernel": False,
        "production_kernel_promoted": False,
        "note": (
            "Structural and quality gates must pass on the same candidate. "
            "A production kernel is attempted only after that pre-kernel gate."
        ),
    }
    summary = {
        "schema_version": 1,
        "experiment": "cosmos_temporal_contribution_concentration",
        "args": vars(args),
        "sample_hash": manifest_hash,
        "calibration_manifest": calibration_manifest,
        "heldout_manifest": heldout_manifest,
        "module_manifest": manifest,
        "candidate_summaries": summaries,
        "bk_sensitivity": bk_sensitivity,
        "best_microblock": best_microblock,
        "best_prefix": best_prefix,
        "action_replay": replay_summary,
        "common_loss_reference": {
            "candidate_id": identity_id,
            "channel_tile": loss_reference,
            "target_actual_reuse": 0.25,
            "task_limits": task_limits,
        },
        "time_projection": time_projection,
        "candidate_time_projections": candidate_time_projections,
        "known_baseline": {
            "eager_wall_ms": theory["wall_ms"],
            "graph_compile_wall_ms": optimized_wall,
            "all_linear_gpu_ms": theory["all_linear_gpu_ms"],
            "all_linear_eager_wall_pct": 100.0
            * theory["all_linear_gpu_ms"]
            / theory["wall_ms"],
            "five_step_all_linear_time_ceiling_ms": 0.8
            * theory["all_linear_gpu_ms"],
            "five_step_all_linear_eager_wall_ceiling_pct": 100.0
            * 0.8
            * theory["all_linear_gpu_ms"]
            / theory["wall_ms"],
        },
        "promotion_decision": decision,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "promotion_decision.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    local4_id = "CTC3_local4_channel"
    local4_theory = {
        "schema_version": 1,
        "experiment": "cosmos_local4_channel_theoretical_ceiling",
        "sample_hash": manifest_hash,
        "candidate": summary_by_id[local4_id],
        "comparison": {
            candidate_id: summary_by_id[candidate_id]
            for candidate_id in (identity_id, fullsort_id, local4_id)
        },
        "bk_sensitivity": [
            row
            for row in bk_sensitivity
            if row["candidate_id"] in {identity_id, fullsort_id, local4_id}
        ],
        "time_projection": candidate_time_projections[local4_id],
        "action_replay_run": False,
        "bucket_definition": (
            "Four equal contiguous source-channel partitions; contribution "
            "stable-sort is local to each partition and channels never cross."
        ),
        "scope": (
            "Reusable tiles are selected globally after the frozen Local4 "
            "permutation. Results are pre-overhead theoretical ceilings only."
        ),
    }
    (output_dir / "local4_theory.json").write_text(
        json.dumps(local4_theory, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "structural_pass": structural_pass,
                "best_microblock": best_id,
                "matched_reuse": best_reuse,
                "time_projection": time_projection,
                "local4": local4_theory,
                "action_replay": replay_summary,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
