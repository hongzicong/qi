"""Offline SM87 comparison with matched BF16, unfused Sparse and fused Sparse.

Use one pinned base per task. Cold start, compilation and trace copies are
excluded. Each timing ends with a CPU action array. No robot interfaces.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from qi import Observation
from qi.configuration import EngineConfig
from qi.models.spacedreamer.alignment import Trace
from qi.models.spacedreamer.cuda_graph import DenoiseGraph
from qi.models.spacedreamer.dense import infer_dense, load_policy
from qi.models.spacedreamer.sparse import SparseDenoiser
from qi.models.spacedreamer.steerquant import install
from qi.pipelines.spacedreamer import SpaceDreamerPlugin
from spacedreamer_tasks import DEFAULT_BITS
from bench_spacedreamer_matrix import compare


def timing(rows):
    ts = [r["seconds"] for r in rows]
    return dict(n=len(ts), p50=float(np.median(ts)), p95=float(np.percentile(ts, 95)))


def load_data(roots, task):
    data = []
    seen = set()
    for root in roots:
        for path in sorted((root / task / "test").glob("*.npz")):
            with np.load(path, allow_pickle=False) as z:
                key = (str(z["episode"]), int(z["frame_index"]))
                if key in seen:
                    raise ValueError(f"Duplicate observation {key}")
                seen.add(key)
                obs = Observation(dict(head_rgb=z["head_rgb"], depth_m=z["depth_m"]), z["state"])
                valid = z["action_valid"]
                if valid.shape != (32, 14) or valid.dtype != np.bool_ or not valid.any():
                    raise ValueError(f"Bad GT mask {path}")
                data.append((path.name, obs, z["actions"], valid))
    if not data:
        raise ValueError("No test observations")
    return data


def run(profile, roots, seeds, output, reference):
    cfg = EngineConfig.read(profile)
    task = cfg.model.variant
    SpaceDreamerPlugin().validate(cfg.model, cfg.device, cfg.precision, cfg.execution, cfg.reuse)
    if (
        task not in DEFAULT_BITS
        or cfg.execution.mode != "cuda_graph"
        or cfg.precision.scheme != "steerquant_native"
        or cfg.reuse.name != "sparse_wam"
        or not cfg.reuse.parameters.get("fused_sparse")
        or "keep" not in cfg.reuse.parameters
    ):
        raise ValueError("Expected the active native fused Sparse + Graph profile")
    data = load_data(roots, task)
    keep = cfg.reuse.parameters.get("keep", 48)
    print("Loading", task, len(data), "observations", flush=True)
    upstream, policy = load_policy(cfg.model.checkpoint, cfg.device.device)
    policy._load_vae()
    norm = policy.norm["actions"]
    lo, hi = (np.array(norm[name], dtype=np.float32) for name in ("q01", "q99"))
    active = ~np.isclose(lo, hi)

    def normalize(x):
        result = np.zeros_like(x, dtype=np.float32)
        result[..., active] = 2 * (x[..., active] - lo[active]) / (hi[active] - lo[active]) - 1
        return np.clip(result, -1, 1)

    def evaluate(mode, sparse, selected_seeds):
        policy.reset_episode()

        def infer(obs, seed, graph, trace=None):
            policy.reset_episode()
            values = infer_dense(upstream, policy, obs, seed, trace=trace, graph=graph, sparse=sparse)
            if trace is not None:
                trace.record("action.physical", values)
            return values

        graph = DenoiseGraph(policy)
        first = data[0][1]
        eager, replay = Trace(), Trace()
        infer(first, 0, None, eager)
        indices = sparse.indices.cpu().tolist() if sparse is not None else []
        infer(first, 0, graph)
        infer(first, 0, graph, replay)
        diffs = compare(eager, replay)
        if diffs or (sparse is not None and indices != sparse.indices.cpu().tolist()):
            raise ValueError(f"{task} {mode} eager/graph mismatch: {diffs}")
        rows, actions, masks = [], [], {}
        print(task, mode, "33/33 eager vs Graph", flush=True)
        for name, obs, target, valid in data:
            for seed in selected_seeds:
                start = time.perf_counter()
                values = infer(obs, seed, graph)
                elapsed = time.perf_counter() - start
                diff = (normalize(values) - normalize(target))[valid]
                row = dict(name=name, seed=seed, seconds=elapsed, rmse=float(np.sqrt(np.mean(diff**2))))
                if sparse is not None:
                    ids = sparse.indices.cpu().tolist()
                    if ids != sorted(set(ids)) or ids[:64] != list(range(64)) or len(ids) != 64 + 8 * keep:
                        raise ValueError("Invalid mask")
                    if seed == 0:
                        masks[name] = ids[64:]
                rows.append(row)
                actions.append(values.copy())
        np.testing.assert_array_equal(infer(first, 0, graph), replay.arrays["action.physical"])
        stages = {}
        policy.reset_episode()
        infer_dense(upstream, policy, first, 0, stages=stages, graph=graph, sparse=sparse)
        results = dict(
            exact=33,
            rows=rows,
            masks=masks,
            sample_stages_s=stages,
            **timing(rows),
            rmse=float(np.mean([r["rmse"] for r in rows])),
        )
        print(task, mode, timing(rows), results["rmse"], flush=True)
        np.save(output / f"{mode}.npy", np.stack(actions))
        (output / f"{mode}.json").write_text(json.dumps(results, allow_nan=False) + "\n")
        return results

    output.mkdir(parents=True, exist_ok=False)
    dense = evaluate("bf16", None, [0])
    sparse = evaluate("bf16_sparse", SparseDenoiser(policy, keep), [0])
    gc.collect()
    torch.cuda.empty_cache()
    policy.qi_schedule = install(
        policy,
        cfg.precision.calibration,
        cfg.precision.scheme,
        policy.metadata["sha256"],
        bits=int(cfg.precision.default[3:]),
        keep=keep,
    )
    previous = evaluate("previous", SparseDenoiser(policy, keep), [0])
    if cfg.reuse.parameters.get("fused_ffn") == "both":
        without_adaln = dict(cfg.reuse.parameters, fused_ffn="gate")
        evaluate("gate", SparseDenoiser(policy, **without_adaln), [0])
    candidate = evaluate("fused", SparseDenoiser(policy, **cfg.reuse.parameters), range(seeds))
    pairs = [row for row in candidate["rows"] if row["seed"] == 0]
    for result in (dense, sparse, previous):
        if [r["name"] for r in result["rows"]] != [r["name"] for r in pairs]:
            raise ValueError("Mismatched inputs")
    ious = []
    for name, mask in candidate["masks"].items():
        a, b = set(mask), set(sparse["masks"][name])
        ious.append(len(a & b) / len(a | b))
    pred = np.load(output / "fused.npy", allow_pickle=False)
    old = np.load(output / "previous.npy", allow_pickle=False)
    diff = pred[::seeds] - old
    report = dict(
        task=task,
        config=json.loads(profile.read_text()),
        device=str(torch.cuda.get_device_properties(0)),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        matched_seed=0,
        matched=dict(bf16=timing(dense["rows"]), previous=timing(previous["rows"]), fused=timing(pairs)),
        fused_vs_previous_max_abs=float(np.abs(diff).max()),
        fused_vs_previous_joint_rmse_rad=float(np.sqrt(np.mean(np.delete(diff, [6, 13], axis=2) ** 2))),
        mask_iou_vs_bf16=float(np.mean(ious)),
        mask_ious=ious,
        p50_speedup_vs_bf16=dense["p50"] / timing(pairs)["p50"],
        p50_speedup_vs_previous=previous["p50"] / timing(pairs)["p50"],
        candidate_rmse=candidate["rmse"],
        candidate_timing=timing(candidate["rows"]),
    )
    if (output / "gate.npy").exists():
        report["gate_exact_vs_previous"] = bool(
            np.array_equal(old, np.load(output / "gate.npy", allow_pickle=False))
        )
    if reference is not None:
        # Reuse the archived dense runs only after checking the full input/seed order and seed-zero actions.
        ref = reference / task / "A"
        prior = json.loads((ref / "result.json").read_text())
        # Mount points can change. Compare release, schema, variant and task/filename.
        def identity(model):
            path = Path(model["checkpoint"])
            return dict(model, checkpoint=path.parts[-2:])

        baseline = json.loads((ref / "profile.json").read_text())
        if baseline["precision"]["default"] != "bf16" or baseline["reuse"]["name"] != "none":
            raise ValueError("Expected a dense BF16 reference")
        if identity(baseline["model"]) != identity(report["config"]["model"]):
            raise ValueError("Reference model differs")
        if len(prior["rows"]) != len(candidate["rows"]):
            raise ValueError("Reference length differs")
        hashes = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for root in roots
            for p in (root / task / "test").glob("*.npz")
        }
        for row, orig in zip(candidate["rows"], prior["rows"]):
            key = orig["key"]
            if row["seed"] != key["seed"] or hashes[row["name"]] != key["sha256"]:
                raise ValueError("Reference test split or seed order differs")
        with np.load(ref / "predictions.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(
                np.load(output / "bf16.npy", allow_pickle=False), z["actions"][::seeds]
            )
        report.update(
            bf16_rmse=prior["rmse"],
            ratio=candidate["rmse"] / prior["rmse"],
            passed=candidate["rmse"] <= 1.05 * prior["rmse"],
        )
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(task, "IoU", report["mask_iou_vs_bf16"], "A ratio", report.get("ratio"), flush=True)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--profiles", type=Path, nargs="+", required=True)
    cli.add_argument("--observations", type=Path, nargs="+", required=True)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--seeds", type=int, default=5)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.seeds < 1:
        cli.error("At least one seed required")
    failed = []
    for profile in args.profiles:
        report = run(
            profile,
            args.observations,
            args.seeds,
            args.out / EngineConfig.read(profile).model.variant,
            args.reference,
        )
        if report.get("passed") is False:
            failed.append(report["task"])
        gc.collect()
        torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"Offline RMSE exceeded 1.05 times BF16 for {failed}")
