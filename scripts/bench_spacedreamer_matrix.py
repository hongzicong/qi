"""Matrix for pinned four-step SpaceDreamer on held-out observations. No live I/O."""
import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from qi.configuration import EngineConfig
from qi.models.spacedreamer.alignment import Trace
from qi.models.spacedreamer.attention import attention_route
from qi.models.spacedreamer.cuda_graph import DenoiseGraph
from qi.models.spacedreamer.dense import load_policy, infer_dense
from qi.models.spacedreamer.sparse import SparseDenoiser
from qi.models.spacedreamer.steerquant import install
from compare_spacedreamer_graph import requests


def compare(a, b):
    if set(a.arrays) != set(b.arrays) or len(a.arrays) != 33:
        raise ValueError("Missing trace point")
    return {k: float(np.max(np.abs(x - b.arrays[k]))) for k, x in a.arrays.items()
            if not np.array_equal(x, b.arrays[k]) or a.dtypes[k] != b.dtypes[k]}


def evaluate(loaded, pairs, keep, normalize, args_fused):
    upstream, policy = loaded
    sparse = SparseDenoiser(policy, keep) if keep < 64 else None

    def predict(request, graph=None, trace=None):
        policy.reset_episode()
        with attention_route("sdpa"):
            values = infer_dense(upstream, policy, request.observation, request.seed, trace,
                                 graph=graph, sparse=sparse)
        if trace is not None:
            trace.record("action.physical", values)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite action")
        return values

    eager, replay = Trace(), Trace()
    predict(pairs[0][0], trace=eager)
    baseline = sparse.indices.cpu().tolist() if keep < 64 else []
    if args_fused:
        sparse = SparseDenoiser(policy, keep, fused_rope=True)
    graph = DenoiseGraph(policy)
    predict(pairs[0][0], graph)
    predict(pairs[0][0], graph, replay)
    delta = compare(eager, replay)
    if baseline and baseline != sparse.indices.cpu().tolist():
        raise ValueError("Graph changed selected positions")
    if delta:
        raise ValueError(f"Graph changed trace {delta}")
    print("33/33 trace points exact", flush=True)
    rows = []
    for req, path, target, mask in pairs:
        start = time.perf_counter()
        values = predict(req, graph)
        seconds = time.perf_counter() - start
        diff = normalize(values) - normalize(target)
        indices = sparse.indices.cpu().tolist() if keep < 64 else []
        if keep < 64 and (len(indices) != 64 + 8 * keep or indices != sorted(set(indices))
                       or indices[:64] != list(range(64))):
            raise ValueError("Invalid video positions")
        rows.append(dict(observation=str(path), seed=req.seed, valid_values=int(mask.sum()),
                         rmse=float(np.sqrt(np.mean(diff[mask] ** 2))), wall_s=seconds,
                         indices=indices))
    if not np.array_equal(predict(pairs[0][0], graph), replay.arrays["action.physical"]):
        raise ValueError("Stale graph state")
    return dict(rows=rows, exact=33, rmse=np.mean([r["rmse"] for r in rows]),
                p50=np.median([r["wall_s"] for r in rows]),
                p95=np.percentile([r["wall_s"] for r in rows], 95))


def task_matrix(args, task):
    profile = args.previous / "heldout-eval" / f"{task}-bf16.json"
    config = EngineConfig.read(profile)
    folder = Path(config.model.checkpoint).parent
    meta = json.loads((folder / "checkpoint_metadata.json").read_text())
    stats = json.loads((folder / "reference_norm_stats.json").read_text())["norm_stats"]["actions"]
    lo, hi = (np.asarray(stats[key], dtype=np.float32) for key in ("q01", "q99"))
    active = ~np.isclose(lo, hi)

    def normalize(x):
        result = np.zeros_like(x)
        result[..., active] = 2 * (x[..., active] - lo[active]) / (hi - lo)[active] - 1
        return np.clip(result, -1, 1)

    inputs = sorted((args.observations / task / "test").glob("*.npz"))
    if len(inputs) != 3:
        raise ValueError("Expected three test inputs")
    pairs = []
    for req, path in zip(requests(inputs), inputs):
        with np.load(path, allow_pickle=False) as obs:
            for seed in range(args.seeds):
                pairs.append((replace(req, seed=seed), path, obs["actions"], obs["action_valid"]))
    loaded = None
    for bits in args.bits:
        keep_list = [*args.keep]
        if task == "stack_cups" and bits and args.dense_cups:
            keep_list.append(64)
        for keep in keep_list:
            target = args.out / f"{task}-b{bits}-k{keep}.json"
            if target.exists():
                continue
            print(task, bits, keep, flush=True)
            if loaded is None:
                loaded = load_policy(config.model.checkpoint, config.device.device)
                policy = loaded[1]
                policy._load_vae()
                originals = [(block.ffn, i, block.ffn[i]) for block in
                             policy.model.video_expert.blocks for i in (0, 2)]
            if bits:
                ckpt = args.previous / "calibration" / task / f"w{bits}a8/checkpoint.pt"
                policy.qi_schedule = install(policy, ckpt, "steerquant_native", meta["sha256"],
                                             bits=bits, keep=keep)
                if any(parent[i] is layer for parent, i, layer in originals):
                    raise ValueError("Expected 60 video FFN sites")
            result = evaluate(loaded, pairs, keep, normalize, args.fused_rope)
            result.update(task=task, fused_rope=args.fused_rope, bits=bits, keep=keep, sha256=meta["sha256"])
            target.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False) + "\n")
            target.with_suffix(".tmp").replace(target)
            print({k: v for k, v in result.items() if k != "rows"}, flush=True)
            if bits:
                for parent, i, layer in originals:
                    parent[i] = layer
                del policy.qi_schedule
            gc.collect()
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--bits", nargs="+", type=int, default=[0, 4, 8], choices=[0, 4, 8])
    parser.add_argument("--keep", nargs="+", type=int, default=[48], choices=range(1, 65))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--dense-cups", action="store_true")
    parser.add_argument("--fused-rope", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for task in args.tasks:
        task_matrix(args, task)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
