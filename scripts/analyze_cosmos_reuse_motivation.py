#!/usr/bin/env python3
"""Run the three-task Cosmos temporal-reuse motivation quick preflight."""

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
    parser.add_argument("--task-indices", type=int, nargs="+", default=(0, 5, 7))
    parser.add_argument("--calibration-per-task", type=int, default=2)
    parser.add_argument("--heldout-per-task", type=int, default=2)
    parser.add_argument("--replay-per-task", type=int, default=1)
    parser.add_argument("--row-tile", type=int, default=128)
    parser.add_argument("--channel-tiles", type=int, nargs="+", default=(64, 128, 256))
    parser.add_argument("--primary-channel-tile", type=int, default=128)
    parser.add_argument("--sample-rows", type=int, default=16)
    parser.add_argument(
        "--reuse-ratios", type=float, nargs="+", default=(0.125, 0.25, 0.375, 0.5)
    )
    parser.add_argument("--reuse-grid-denominator", type=int, default=128)
    parser.add_argument("--max-reuse", type=float, default=0.75)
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
        "--model-config", default="cosmos_predict2_2b_480p_libero__inference_only"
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
        "--flip-images", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--flops-dir", default=str(DEFAULT_FLOPS_DIR))
    parser.add_argument("--time-summary-csv", default=str(DEFAULT_TIME_CSV))
    parser.add_argument("--optimized-summary-csv", default=str(DEFAULT_OPTIMIZED_CSV))
    parser.add_argument(
        "--run-action-replay", action=argparse.BooleanOptionalAction, default=True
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
                f"task {task_id} split {split} produced {len(selected)}, expected {per_task}"
            )
        samples.extend(selected)
    return samples


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_summary(values) -> dict:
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
        raise ValueError("primary channel tile must be included in channel tiles")
    if args.num_denoising_steps != 5:
        raise ValueError("this preflight requires exactly five denoising steps")
    if args.row_tile != 128:
        raise ValueError("this preflight uses BM128")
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
    from qi.analysis.cosmos_reuse_motivation import (
        TemporalMotivationStream,
        hybrid_scores,
        hybrid_weight_grid,
        mask_churn,
        mask_fragmentation,
        mask_jaccard,
        normalize_rows,
        pack_channel_energy,
        relative_tile_delta,
        reuse_mask_from_order,
        reuse_mask_from_scores,
        reuse_tile_count,
        row_channel_energy,
        sampled_row_channel_energy,
        score_spearman,
    )
    from qi.analysis.cosmos_temporal_concentration import (
        ConcentrationCandidate,
        ContributionSignatureAccumulator,
        combined_weight_energy,
        group_linear_targets,
        grouped_contribution_permutations,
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
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not manifest["complete"]:
        raise RuntimeError("Cosmos Linear manifest is incomplete")

    grouped_targets = group_linear_targets(targets)
    if len(grouped_targets) != 168:
        raise RuntimeError(f"expected 168 shared input groups, found {len(grouped_targets)}")
    roles = {group: values[0].role for group, values in grouped_targets.items()}
    weights_cpu = combined_weight_energy(grouped_targets)
    weights_gpu = {group: value.cuda() for group, value in weights_cpu.items()}
    calibration_samples = balanced_samples(
        args, iter_libero_profile_samples, "calibration", args.calibration_per_task
    )
    heldout_samples = balanced_samples(
        args, iter_libero_profile_samples, "test", args.heldout_per_task
    )
    calibration_manifest = [sample.metadata for sample in calibration_samples]
    heldout_manifest = [sample.metadata for sample in heldout_samples]
    sample_hash = hashlib.sha256(
        json.dumps(
            {"calibration": calibration_manifest, "heldout": heldout_manifest},
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    signature_accumulator = ContributionSignatureAccumulator()
    signature_stream = TemporalMotivationStream(
        grouped_targets,
        lambda group, transition, current, previous, delta: signature_accumulator.observe(
            group, transition, delta
        ),
    )
    signature_stream.install()
    try:
        for index, sample in enumerate(calibration_samples):
            signature_stream.begin_request()
            call_action(cfg, model, dataset_stats, sample, args, get_action)
            signature_stream.end_request()
            print(
                f"motivation signature {index + 1}/{len(calibration_samples)} {sample.sample_id}",
                flush=True,
            )
    finally:
        signature_stream.remove()
    signatures = signature_accumulator.finalize()
    if set(signatures) != set(grouped_targets):
        raise RuntimeError("temporal signature coverage is incomplete")
    layout_candidates = {
        "identity": ConcentrationCandidate("MOT_identity", "identity"),
        "fullsort_prefix": ConcentrationCandidate(
            "MOT_fullsort_prefix", "weighted", tile_selection="prefix"
        ),
        "local4_microblock16_prefix": ConcentrationCandidate(
            "MOT_local4_microblock16_prefix",
            "weighted",
            microblock=16,
            local_partitions=4,
            tile_selection="prefix",
        ),
    }
    permutations = {
        layout: grouped_contribution_permutations(
            signatures, weights_cpu, candidate
        )
        for layout, candidate in layout_candidates.items()
    }
    torch.save(signatures, output_dir / "calibration_channel_signatures.pt")
    torch.save(permutations, output_dir / "layout_permutations.pt")

    primary = args.primary_channel_tile
    prior_sums: dict[tuple, torch.Tensor] = {}
    prior_counts: defaultdict[tuple, int] = defaultdict(int)
    global_sums: dict[tuple, torch.Tensor] = {}
    global_counts: defaultdict[tuple, int] = defaultdict(int)
    calibration_records: list[dict] = []
    heldout_records: list[dict] = []
    activation_relative: defaultdict[tuple, list[np.ndarray]] = defaultdict(list)
    activation_scores: defaultdict[tuple, list[np.ndarray]] = defaultdict(list)
    activation_energy_total: defaultdict[tuple, float] = defaultdict(float)
    activation_energy_reused: defaultdict[tuple, float] = defaultdict(float)
    fragmentation_rows: list[dict] = []
    dense_replay_actions: dict[str, np.ndarray] = {}
    replay_selected: defaultdict[int, int] = defaultdict(int)
    representative_entries: dict[str, dict] = {}
    current_sample = None
    current_split = ""

    def add_prior(key: tuple, value: torch.Tensor, global_key: tuple) -> None:
        normalized = normalize_rows(value).cpu()
        if key not in prior_sums:
            prior_sums[key] = normalized.clone()
        else:
            prior_sums[key].add_(normalized)
        prior_counts[key] += 1
        if global_key not in global_sums:
            global_sums[global_key] = normalized.clone()
        else:
            global_sums[global_key].add_(normalized)
        global_counts[global_key] += 1

    def observe_trace(group, transition, current, previous, delta):
        nonlocal current_sample
        raw_channels = row_channel_energy(delta, args.row_tile)
        current_channels = row_channel_energy(current, args.row_tile)
        weighted_channels = raw_channels * weights_gpu[group].reshape(1, -1)
        sampled_channels = sampled_row_channel_energy(
            delta,
            weights_gpu[group],
            args.row_tile,
            args.sample_rows,
        )
        layout_tiles = {}
        for layout, by_group in permutations.items():
            permutation = by_group[group].to(weighted_channels.device)
            layout_tiles[layout] = {
                bk: pack_channel_energy(weighted_channels, permutation, bk)
                for bk in args.channel_tiles
            }
        identity = torch.arange(delta.shape[-1], device=delta.device)
        actual = layout_tiles["identity"][primary]
        sampled = pack_channel_energy(sampled_channels, identity, primary)
        width = int(delta.shape[-1])
        rows = int(delta.numel() // width)
        outputs = sum(int(target.module.out_features) for target in grouped_targets[group])
        record = {
            "sample_id": current_sample.sample_id,
            "task_id": int(current_sample.metadata["task_id"]),
            "group": group,
            "role": roles[group],
            "transition": int(transition),
            "rows": rows,
            "width": width,
            "out_features": outputs,
            "logical_flops": int(2 * rows * width * outputs),
            "actual": actual.detach().float().cpu(),
            "sampled": sampled.detach().float().cpu(),
        }
        if current_split == "calibration":
            calibration_records.append(record)
            for layout in layout_candidates:
                for bk in args.channel_tiles:
                    value = layout_tiles[layout][bk]
                    add_prior(
                        (layout, bk, group, transition),
                        value,
                        (layout, bk, group),
                    )
            return

        heldout_records.append(record)
        for bk in args.channel_tiles:
            raw_tiles = pack_channel_energy(raw_channels, identity, bk)
            current_tiles = pack_channel_energy(current_channels, identity, bk)
            weighted_tiles = layout_tiles["identity"][bk]
            key = (roles[group], int(transition), int(bk))
            activation_relative[key].append(
                relative_tile_delta(raw_tiles, current_tiles).detach().cpu().numpy()
            )
            activation_scores[key].append(weighted_tiles.detach().cpu().numpy())
            activation_energy_total[key] += float(weighted_tiles.double().sum().item())
            for ratio in args.reuse_ratios:
                mask = reuse_mask_from_scores(weighted_tiles, ratio)
                activation_energy_reused[(key, float(ratio))] += float(
                    weighted_tiles.double().masked_select(mask).sum().item()
                )

        for ratio in args.reuse_ratios:
            ratio = float(ratio)
            for layout in layout_candidates:
                scores = layout_tiles[layout][primary]
                if layout == "identity":
                    strategy = "identity_oracle_scatter"
                    reuse_mask = reuse_mask_from_scores(scores, ratio)
                else:
                    strategy = layout
                    prefix_order = torch.arange(
                        scores.shape[1], device=scores.device
                    ).expand_as(scores)
                    reuse_mask = reuse_mask_from_order(prefix_order, ratio)
                metrics = mask_fragmentation(reuse_mask)
                total = scores.double().sum().clamp_min(1e-30)
                loss = scores.double().masked_select(reuse_mask).sum() / total
                fragmentation_rows.append(
                    {
                        "sample_id": current_sample.sample_id,
                        "task_id": int(current_sample.metadata["task_id"]),
                        "group": group,
                        "role": roles[group],
                        "transition": int(transition),
                        "strategy": strategy,
                        "reuse_ratio": ratio,
                        "reused_energy_fraction": float(loss.item()),
                        **metrics,
                    }
                )

        shape = f"{rows}x{width}x{outputs}"
        if shape not in representative_entries:
            entry = {
                "group": group,
                "role": roles[group],
                "rows": rows,
                "width": width,
                "out_features": outputs,
                "masks": {},
                "permutations": {
                    layout: values[group].cpu()
                    for layout, values in permutations.items()
                },
            }
            for ratio in (0.25, 0.5):
                suffix = f"r{int(ratio * 10000):04d}"
                entry["masks"][f"identity_oracle_{suffix}"] = reuse_mask_from_scores(
                    layout_tiles["identity"][primary], ratio
                ).cpu()
                prior = prior_sums[("identity", primary, group, transition)] / prior_counts[
                    ("identity", primary, group, transition)
                ]
                entry["masks"][f"identity_step_static_{suffix}"] = reuse_mask_from_scores(
                    prior, ratio
                ).cpu()
                for layout in ("fullsort_prefix", "local4_microblock16_prefix"):
                    scores = layout_tiles[layout][primary]
                    prefix_order = torch.arange(scores.shape[1]).expand_as(scores.cpu())
                    entry["masks"][f"{layout}_{suffix}"] = reuse_mask_from_order(
                        prefix_order, ratio
                    ).cpu()
            representative_entries[shape] = entry

    def capture(samples, split: str):
        nonlocal current_sample, current_split
        current_split = split
        stream = TemporalMotivationStream(grouped_targets, observe_trace)
        stream.install()
        actions = {}
        try:
            for index, sample in enumerate(samples):
                current_sample = sample
                stream.begin_request()
                action = call_action(cfg, model, dataset_stats, sample, args, get_action)
                stream.end_request()
                actions[sample.sample_id] = action
                print(
                    f"motivation {split} {index + 1}/{len(samples)} {sample.sample_id}",
                    flush=True,
                )
        finally:
            stream.remove()
        return actions

    capture(calibration_samples, "calibration")
    priors = {key: total / prior_counts[key] for key, total in prior_sums.items()}
    global_priors = {
        key: total / global_counts[key] for key, total in global_sums.items()
    }
    heldout_actions = capture(heldout_samples, "heldout")
    for sample in heldout_samples:
        task = int(sample.metadata["task_id"])
        if replay_selected[task] < args.replay_per_task:
            dense_replay_actions[sample.sample_id] = heldout_actions[sample.sample_id]
            replay_selected[task] += 1

    torch.save(
        {
            "schema_version": 1,
            "primary_bk": primary,
            "calibration": calibration_records,
            "heldout": heldout_records,
            "priors": priors,
            "global_priors": global_priors,
        },
        output_dir / "motivation_trace.pt",
    )
    torch.save(
        {"schema_version": 1, "bk": primary, "entries": representative_entries},
        output_dir / "representative_masks.pt",
    )

    def trace_map(records):
        return {
            (row["sample_id"], row["group"], row["transition"]): row
            for row in records
        }

    calibration_map = trace_map(calibration_records)
    heldout_map = trace_map(heldout_records)

    def predictor_scores(row, strategy, records_by_key, hybrid_weights=None):
        prior = priors[("identity", primary, row["group"], row["transition"])]
        global_prior = global_priors[("identity", primary, row["group"])]
        if row["transition"] == 0:
            previous = prior
        else:
            previous = records_by_key[
                (row["sample_id"], row["group"], row["transition"] - 1)
            ]["actual"]
        if strategy == "oracle_dynamic":
            return row["actual"]
        if strategy == "global_static":
            return global_prior
        if strategy == "step_static":
            return prior
        if strategy == "previous_score":
            return previous
        if strategy == "sampled_current":
            return row["sampled"]
        if strategy == "hybrid":
            return hybrid_scores(prior, previous, row["sampled"], hybrid_weights)
        raise ValueError(f"unknown predictor strategy: {strategy}")

    best_hybrid = None
    best_hybrid_loss = float("inf")
    for weights in hybrid_weight_grid(0.25):
        reused = 0.0
        total = 0.0
        for row in calibration_records:
            scores = predictor_scores(row, "hybrid", calibration_map, weights)
            for ratio in args.reuse_ratios:
                mask = reuse_mask_from_scores(scores, float(ratio))
                reused += float(row["actual"].double().masked_select(mask).sum().item())
                total += float(row["actual"].double().sum().item())
        loss = reused / max(total, 1e-30)
        if loss < best_hybrid_loss - 1e-15:
            best_hybrid_loss = loss
            best_hybrid = weights
    if best_hybrid is None:
        raise RuntimeError("hybrid calibration failed")

    strategies = (
        "oracle_dynamic",
        "global_static",
        "step_static",
        "previous_score",
        "sampled_current",
        "hybrid",
    )
    denominator = args.reuse_grid_denominator
    reuse_grid = tuple(
        index / denominator
        for index in range(math.floor(args.max_reuse * denominator + 1e-12) + 1)
    )
    strategy_curves = {}
    strategy_fixed_rows = []
    task_ids = sorted({row["task_id"] for row in heldout_records})
    for strategy in strategies:
        for task_id in task_ids:
            reused_curve = np.zeros(len(reuse_grid), dtype=np.float64)
            saved_curve = np.zeros(len(reuse_grid), dtype=np.float64)
            total_energy = 0.0
            total_flops = 0.0
            for row in heldout_records:
                if row["task_id"] != task_id:
                    continue
                predicted = predictor_scores(
                    row, strategy, heldout_map, best_hybrid
                )
                order = torch.argsort(predicted.float(), dim=1, stable=True)
                ordered_actual = row["actual"].double().gather(1, order)
                cumulative = ordered_actual.cumsum(dim=1).sum(dim=0).numpy()
                width = row["width"]
                k_tiles = row["actual"].shape[1]
                total_energy += float(row["actual"].double().sum().item())
                total_flops += row["logical_flops"]
                for index, ratio in enumerate(reuse_grid):
                    count = reuse_tile_count(k_tiles, ratio)
                    if count:
                        reused_curve[index] += cumulative[count - 1]
                    reused_channels = min(width, count * primary)
                    saved_curve[index] += row["logical_flops"] * reused_channels / width
            strategy_curves[(strategy, task_id)] = {
                "loss": reused_curve / max(total_energy, 1e-30),
                "actual_flop_reuse": saved_curve / max(total_flops, 1e-30),
            }

        for ratio in args.reuse_ratios:
            overlaps = []
            losses = []
            oracle_losses = []
            for row in heldout_records:
                predicted = predictor_scores(row, strategy, heldout_map, best_hybrid)
                mask = reuse_mask_from_scores(predicted, float(ratio))
                oracle_mask = reuse_mask_from_scores(row["actual"], float(ratio))
                overlaps.append(mask_jaccard(mask, oracle_mask))
                total = row["actual"].double().sum().clamp_min(1e-30)
                losses.append(
                    float(row["actual"].double().masked_select(mask).sum().item() / total.item())
                )
                oracle_losses.append(
                    float(
                        row["actual"].double().masked_select(oracle_mask).sum().item()
                        / total.item()
                    )
                )
            strategy_fixed_rows.append(
                {
                    "strategy": strategy,
                    "reuse_ratio": float(ratio),
                    "oracle_mask_jaccard_mean": float(np.mean(overlaps)),
                    "reused_energy_fraction_mean": float(np.mean(losses)),
                    "oracle_energy_fraction_mean": float(np.mean(oracle_losses)),
                    "contribution_regret_mean": float(
                        np.mean(np.asarray(losses) - np.asarray(oracle_losses))
                    ),
                }
            )

    reference_index = reuse_grid.index(0.25)
    oracle_limits = {
        task_id: strategy_curves[("oracle_dynamic", task_id)]["loss"][reference_index]
        for task_id in task_ids
    }
    predictor_summaries = []
    task_match = {}
    for strategy in strategies:
        matched_ratios = []
        matched_actual = []
        for task_id in task_ids:
            curve = strategy_curves[(strategy, task_id)]
            admissible = np.flatnonzero(curve["loss"] <= oracle_limits[task_id] + 1e-15)
            index = int(admissible[-1]) if admissible.size else 0
            task_match[(strategy, task_id)] = {
                "ratio": reuse_grid[index],
                "actual": float(curve["actual_flop_reuse"][index]),
                "loss": float(curve["loss"][index]),
            }
            matched_ratios.append(reuse_grid[index])
            matched_actual.append(curve["actual_flop_reuse"][index])
        predictor_summaries.append(
            {
                "strategy": strategy,
                "matched_ratio_mean": float(np.mean(matched_ratios)),
                "matched_ratio_min": float(np.min(matched_ratios)),
                "matched_actual_flop_reuse_mean": float(np.mean(matched_actual)),
                "matched_actual_flop_reuse_min": float(np.min(matched_actual)),
                "hybrid_prior_weight": best_hybrid[0] if strategy == "hybrid" else "",
                "hybrid_previous_weight": best_hybrid[1] if strategy == "hybrid" else "",
                "hybrid_sampled_weight": best_hybrid[2] if strategy == "hybrid" else "",
            }
        )
    oracle_actual = next(
        row["matched_actual_flop_reuse_mean"]
        for row in predictor_summaries
        if row["strategy"] == "oracle_dynamic"
    )
    for row in predictor_summaries:
        row["oracle_actual_reuse_recovery"] = (
            row["matched_actual_flop_reuse_mean"] / oracle_actual
            if oracle_actual > 0
            else 0.0
        )
        fixed = next(
            value
            for value in strategy_fixed_rows
            if value["strategy"] == row["strategy"] and value["reuse_ratio"] == 0.25
        )
        row.update(
            {
                "jaccard_at_25": fixed["oracle_mask_jaccard_mean"],
                "loss_at_25": fixed["reused_energy_fraction_mean"],
                "oracle_loss_at_25": fixed["oracle_energy_fraction_mean"],
                "regret_at_25": fixed["contribution_regret_mean"],
            }
        )

    stability_raw = []
    grouped_sequence: defaultdict[tuple, list[dict]] = defaultdict(list)
    for row in heldout_records:
        grouped_sequence[(row["sample_id"], row["group"])].append(row)
    for (_sample_id, _group), sequence in grouped_sequence.items():
        sequence.sort(key=lambda row: row["transition"])
        if len(sequence) != 4:
            raise RuntimeError("held-out trace does not contain four transitions")
        for ratio in args.reuse_ratios:
            masks = [reuse_mask_from_scores(row["actual"], float(ratio)) for row in sequence]
            for left, right in zip(sequence, sequence[1:]):
                left_mask = reuse_mask_from_scores(left["actual"], float(ratio))
                right_mask = reuse_mask_from_scores(right["actual"], float(ratio))
                stability_raw.append(
                    {
                        "role": left["role"],
                        "reuse_ratio": float(ratio),
                        "transition_pair": (
                            str(left["transition"]) + "->" + str(right["transition"])
                        ),
                        "jaccard": mask_jaccard(left_mask, right_mask),
                        "churn": mask_churn(left_mask, right_mask),
                        "spearman": score_spearman(left["actual"], right["actual"]),
                        "four_step_intersection_fraction": float(
                            torch.stack(masks).all(dim=0).sum().item()
                            / max(masks[0].sum().item(), 1)
                        ),
                    }
                )
    stability_rows = []
    stability_keys = sorted(
        {(row["role"], row["reuse_ratio"], row["transition_pair"]) for row in stability_raw}
    )
    for role, ratio, pair in stability_keys:
        rows = [
            row
            for row in stability_raw
            if row["role"] == role
            and row["reuse_ratio"] == ratio
            and row["transition_pair"] == pair
        ]
        stability_rows.append(
            {
                "role": role,
                "reuse_ratio": ratio,
                "transition_pair": pair,
                "jaccard_mean": float(np.mean([row["jaccard"] for row in rows])),
                "churn_mean": float(np.mean([row["churn"] for row in rows])),
                "spearman_mean": float(np.mean([row["spearman"] for row in rows])),
                "four_step_intersection_fraction_mean": float(
                    np.mean([row["four_step_intersection_fraction"] for row in rows])
                ),
                "observations": len(rows),
            }
        )

    activation_rows = []
    for key in sorted(activation_relative):
        role, transition, bk = key
        relative = np.concatenate([value.reshape(-1) for value in activation_relative[key]])
        scores = np.concatenate([value.reshape(-1) for value in activation_scores[key]])
        descending = np.sort(scores)[::-1]
        cumulative = np.cumsum(descending)
        total = float(cumulative[-1]) if cumulative.size else 0.0
        coverage = {}
        for target in (0.90, 0.95, 0.99):
            count = int(np.searchsorted(cumulative, target * total, side="left") + 1) if total else 0
            coverage[target] = count / max(len(descending), 1)
        for ratio in args.reuse_ratios:
            reused = activation_energy_reused[(key, float(ratio))]
            activation_rows.append(
                {
                    "role": role,
                    "transition": transition,
                    "channel_tile": bk,
                    "reuse_ratio": float(ratio),
                    "relative_delta_p10": float(np.quantile(relative, 0.10)),
                    "relative_delta_p25": float(np.quantile(relative, 0.25)),
                    "relative_delta_p50": float(np.quantile(relative, 0.50)),
                    "relative_delta_p90": float(np.quantile(relative, 0.90)),
                    "relative_delta_le_0_01": float(np.mean(relative <= 0.01)),
                    "relative_delta_le_0_05": float(np.mean(relative <= 0.05)),
                    "relative_delta_le_0_10": float(np.mean(relative <= 0.10)),
                    "oracle_reused_energy_fraction": reused
                    / max(activation_energy_total[key], 1e-30),
                    "refresh_fraction_for_90pct_energy": coverage[0.90],
                    "refresh_fraction_for_95pct_energy": coverage[0.95],
                    "refresh_fraction_for_99pct_energy": coverage[0.99],
                    "tile_observations": int(relative.size),
                }
            )

    summary_by_strategy = {row["strategy"]: row for row in predictor_summaries}
    best_static = max(
        (summary_by_strategy["global_static"], summary_by_strategy["step_static"]),
        key=lambda row: row["matched_actual_flop_reuse_mean"],
    )
    best_causal = max(
        (
            summary_by_strategy["previous_score"],
            summary_by_strategy["sampled_current"],
            summary_by_strategy["hybrid"],
        ),
        key=lambda row: row["matched_actual_flop_reuse_mean"],
    )

    replay_rows = []
    if args.run_action_replay:
        replay_samples = [
            sample for sample in heldout_samples if sample.sample_id in dense_replay_actions
        ]
        for selected in (best_static, best_causal):
            strategy = selected["strategy"]
            ratio = float(selected["matched_ratio_min"])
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
            controller = TemporalActivationReuseController(
                role_specs=role_specs,
                static_reuse_orders={},
                collect_local_error=False,
            )
            controller.install(model)
            try:
                for sample in replay_samples:
                    sample_rows = [
                        row for row in heldout_records if row["sample_id"] == sample.sample_id
                    ]
                    controller.static_reuse_orders = {
                        # The controller calls step 0 dense, then consumes static
                        # orders at steps 1..4; motivation transitions are 0..3.
                        (row["group"], row["transition"] + 1): torch.argsort(
                            predictor_scores(row, strategy, heldout_map, best_hybrid),
                            dim=1,
                            stable=True,
                        )
                        for row in sample_rows
                    }
                    controller.begin_request()
                    action = call_action(cfg, model, dataset_stats, sample, args, get_action)
                    metrics = action_metrics(dense_replay_actions[sample.sample_id], action)
                    replay_rows.append(
                        {
                            "strategy": strategy,
                            "reuse_ratio": ratio,
                            "sample_id": sample.sample_id,
                            "task_id": int(sample.metadata["task_id"]),
                            **metrics,
                        }
                    )
                    print(f"motivation replay {strategy} {sample.sample_id}", flush=True)
            finally:
                controller.restore()

    replay_summary = {}
    for strategy in sorted({row["strategy"] for row in replay_rows}):
        rows = [row for row in replay_rows if row["strategy"] == strategy]
        replay_summary[strategy] = {
            "sample_count": len(rows),
            "reuse_ratio": rows[0]["reuse_ratio"],
            "mae_mean": float(np.mean([row["mae"] for row in rows])),
            "cosine_mean": float(np.mean([row["cosine"] for row in rows])),
            "cosine_min": float(np.min([row["cosine"] for row in rows])),
            "gripper_sign_mean": float(
                np.mean([row["gripper_sign_agreement"] for row in rows])
            ),
        }
        replay_summary[strategy]["strict_quality_pass"] = bool(
            replay_summary[strategy]["mae_mean"] <= 0.003
            and replay_summary[strategy]["cosine_min"] >= 0.999
            and replay_summary[strategy]["gripper_sign_mean"] == 1.0
        )

    theory = load_theory_inputs(args, classify_linear_role)
    target_flops = sum(theory["role_flops"].get(role, 0.0) for role in TEMPORAL_DELTA_ROLES)
    optimized_wall = load_optimized_wall(args.optimized_summary_csv)
    projections = {}
    for row in predictor_summaries:
        actual_reuse = row["matched_actual_flop_reuse_mean"]
        saved_flops = 0.8 * actual_reuse * target_flops
        saved_ms = theory["all_linear_gpu_ms"] * saved_flops / theory["all_linear_flops"]
        projections[row["strategy"]] = {
            "actual_target_flop_reuse": actual_reuse,
            "saved_flops": saved_flops,
            "arithmetic_request_pct": 100.0 * saved_flops / theory["supported_total_flops"],
            "linear_time_ceiling_saved_ms": saved_ms,
            "graph_compile_wall_ceiling_pct": 100.0 * saved_ms / optimized_wall,
            "pre_overhead": True,
        }

    overall_activation = [
        row
        for row in activation_rows
        if row["channel_tile"] == primary and row["reuse_ratio"] == 0.25
    ]
    primary_energy_keys = [
        key for key in activation_energy_total if key[2] == primary
    ]
    weighted_loss_25 = float(
        sum(
            activation_energy_reused[(key, 0.25)]
            for key in primary_energy_keys
        )
        / max(
            sum(activation_energy_total[key] for key in primary_energy_keys),
            1e-30,
        )
    )
    reuse_space = "strong" if weighted_loss_25 <= 0.10 else "usable" if weighted_loss_25 <= 0.20 else "weak"
    if summary_by_strategy["global_static"]["oracle_actual_reuse_recovery"] >= 0.90:
        mask_recommendation = "global_static"
    elif summary_by_strategy["step_static"]["oracle_actual_reuse_recovery"] >= 0.90:
        mask_recommendation = "step_static"
    else:
        mask_recommendation = "online_prediction_required"
    predictor_structural_pass = bool(best_causal["oracle_actual_reuse_recovery"] >= 0.90)

    write_csv(output_dir / "activation_delta.csv", activation_rows)
    write_csv(output_dir / "mask_stability.csv", stability_rows)
    write_csv(output_dir / "predictor_fixed_ratio.csv", strategy_fixed_rows)
    write_csv(output_dir / "predictor_comparison.csv", predictor_summaries)
    write_csv(output_dir / "mask_fragmentation.csv", fragmentation_rows)
    if replay_rows:
        with (output_dir / "action_replay.jsonl").open("w", encoding="utf-8") as handle:
            for row in replay_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output_dir / "candidates.jsonl").open("w", encoding="utf-8") as handle:
        for row in predictor_summaries:
            status = "structural_pass" if row["oracle_actual_reuse_recovery"] >= 0.90 else "rejected"
            handle.write(json.dumps({**row, "status": status}, ensure_ascii=False) + "\n")

    report = {
        "schema_version": 1,
        "experiment": "cosmos_temporal_reuse_motivation_quick_preflight",
        "quick_preflight": True,
        "args": vars(args),
        "sample_hash": sample_hash,
        "calibration_manifest": calibration_manifest,
        "heldout_manifest": heldout_manifest,
        "module_manifest": manifest,
        "hybrid_weights": {
            "prior": best_hybrid[0],
            "previous": best_hybrid[1],
            "sampled": best_hybrid[2],
            "calibration_loss": best_hybrid_loss,
        },
        "question_1_activation_change": {
            "bk128_oracle_25_reused_energy_fraction": weighted_loss_25,
            "reuse_space_classification": reuse_space,
        },
        "question_2_cross_step_mask": {
            "global_static_recovery": summary_by_strategy["global_static"]["oracle_actual_reuse_recovery"],
            "step_static_recovery": summary_by_strategy["step_static"]["oracle_actual_reuse_recovery"],
            "recommendation": mask_recommendation,
        },
        "question_3_online_prediction": {
            "best_causal_strategy": best_causal["strategy"],
            "oracle_actual_reuse_recovery": best_causal["oracle_actual_reuse_recovery"],
            "structural_pass": predictor_structural_pass,
            "overhead_gate_pending_hardware_benchmark": True,
        },
        "question_4_hardware": {
            "status": "pending_benchmark",
            "representative_mask_shapes": sorted(representative_entries),
        },
        "predictor_summaries": predictor_summaries,
        "best_static_strategy": best_static["strategy"],
        "best_causal_strategy": best_causal["strategy"],
        "action_replay": replay_summary,
        "time_projections": projections,
        "notes": [
            "All activation statistics come from unmodified dense trajectories.",
            "Causal action replay freezes orders derived from the corresponding dense trace and is optimistic.",
            "Time projections are pre-overhead until the hardware benchmark is merged.",
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(output_dir),
                "sample_hash": sample_hash,
                "reuse_space": reuse_space,
                "mask_recommendation": mask_recommendation,
                "best_causal": best_causal["strategy"],
                "best_causal_recovery": best_causal["oracle_actual_reuse_recovery"],
                "replay": replay_summary,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
