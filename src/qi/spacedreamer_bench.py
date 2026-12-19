"""Evaluate a SpaceDreamer profile on recorded RGB/depth/state bundles."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from qi import Observation, InferenceRequest
from qi.configuration import EngineConfig


def command():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("acc", "lat"))
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--attention", choices=("sdpa", "fa2"), default="sdpa")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Expected positive repeats and distinct seeds")
    cfg = EngineConfig.read(args.profile)
    stats = json.loads(
        Path(cfg.model.checkpoint).with_name("reference_norm_stats.json").read_text()
    )["norm_stats"]["actions"]
    lo, hi = (np.asarray(stats[key], dtype=np.float32) for key in ("q01", "q99"))
    width = hi - lo
    active = ~np.isclose(hi, lo)
    if np.any(width < 0) or not np.isfinite(width).all():
        raise ValueError("Invalid action scale")
    sampler = {"attention": args.attention, "num_inference_steps": 4}
    results = []
    prepared = set()
    with cfg.load() as engine:
        for path in args.input:
            with np.load(path, allow_pickle=False) as d:
                obs = Observation(
                    {"head_rgb": d["head_rgb"], "depth_m": d["depth_m"]}, d["state"]
                )
                target = d["actions"] if args.mode == "acc" else None
                mask = d["action_valid"] if args.mode == "acc" else None
                if target is not None and (
                    target.shape != (32, 14)
                    or mask.shape != target.shape
                    or mask.dtype != np.bool_
                    or not np.isfinite(target[mask]).all()
                ):
                    raise ValueError(f"Invalid command labels: {path}")
            from qi.engine import request_signature

            first = InferenceRequest(obs, seed=args.seeds[0], sampler=sampler)
            signature = request_signature(first)
            if signature not in prepared:
                engine.prepare([first])
                prepared.add(signature)
            with engine.open_session() as session:
                for seed in args.seeds:
                    req = InferenceRequest(obs, seed=seed, sampler=sampler)
                    times = []
                    for repeat in range(args.repeats):
                        session.reset()
                        result = session.infer(req)
                        actions = result.actions.values
                        if actions.shape != (32, 14) or not np.isfinite(actions).all():
                            raise ValueError("Invalid prediction")
                        times.append(result.timings["inference_s"])
                    row = dict(
                        mode=args.mode,
                        task=cfg.model.variant,
                        profile=args.profile.name,
                        backend=cfg.precision.scheme or "bf16",
                        observation=str(path),
                        seed=seed,
                        repeats=len(times),
                        p50_s=np.median(times),
                        p95_s=np.percentile(times, 95),
                    )
                    if target is not None:

                        def normalized(x):
                            values = np.zeros_like(x)
                            values[..., active] = (
                                2 * (x[..., active] - lo[active]) / width[active] - 1
                            )
                            return np.clip(values, -1, 1)

                        diff = normalized(actions) - normalized(target)
                        row["complete_14d"] = bool(mask.all())
                        row["valid_values"] = int(mask.sum())
                        row["normalized_rmse"] = (
                            np.sqrt(np.mean(diff[mask] ** 2)) if mask.any() else None
                        )
                    results.append(row)
                    if args.save:
                        args.save.mkdir(parents=True, exist_ok=True)
                        with (
                            args.save / f"{path.parent.name}-{path.stem}-seed{seed}.npy"
                        ).open("xb") as f:
                            np.save(f, actions, allow_pickle=False)
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    command()
