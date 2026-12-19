"""Compare SDPA four-step eager and CUDA Graph on real saved observations."""
from dataclasses import replace
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from qi import InferenceRequest, Observation
from qi.configuration import EngineConfig
from qi.models.spacedreamer.alignment import SHAPES


def trace_hashes(result):
    trace = result.cache_stats["alignment"]
    trace.record("action.physical", result.actions.values)
    if set(trace.arrays) != set(SHAPES):
        raise ValueError("Incomplete alignment trace")
    hashes = {}
    for key, arr in trace.arrays.items():
        if not np.isfinite(arr).all() or arr.shape != SHAPES[key]:
            raise ValueError(key)
        hashes[key] = [trace.dtypes[key], hashlib.sha256(arr.tobytes()).hexdigest()]
    return hashes


def requests(paths):
    batch = []
    for index, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as data:
            obs = Observation({key: data[key] for key in ("head_rgb", "depth_m")}, data["state"])
        batch.append(InferenceRequest(obs, seed=index, sampler={"attention": "sdpa"}))
    return batch


def measure(config, batch, mode):
    cfg = replace(config, execution=replace(config.execution, mode=mode))
    timings, traces, actions = [], [], []
    traced = [replace(req, sampler={**req.sampler, "alignment_trace": True}) for req in batch]
    print("Loading", mode, flush=True)
    with cfg.load() as engine:
        start = time.perf_counter()
        engine.prepare([batch[0], traced[0]])
        setup = time.perf_counter() - start
        print("Prepared", mode, setup, flush=True)
        with engine.open_session() as session:
            for req in traced:
                session.reset()
                result = session.infer(req)
                if result.execution != mode:
                    raise ValueError("Unexpected execution mode")
                traces.append(trace_hashes(result))
                actions.append(result.actions.values.copy())
            for index in (0, 1, 2, 2, 1, 0, 1, 0, 2):
                session.reset()
                result = session.infer(batch[index])
                if not np.array_equal(result.actions.values, actions[index]):
                    raise ValueError(f"Output changed after reset or input change: {mode}/{index}")
                timings.append(result.timings["inference_s"])
        print("Done", mode, np.median(timings), flush=True)
    return dict(prepare_s=setup, traces=traces, timings_s=timings,
                p50_s=float(np.median(timings)), p95_s=float(np.percentile(timings, 95)))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path, nargs=3)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    config = EngineConfig.read(args.profile)
    if config.precision.default != "bf16" or len(set(args.input)) != 3:
        parser.error("Use a BF16 profile and three distinct saved inputs")
    batch = requests(args.input)
    args.out.mkdir(parents=True, exist_ok=False)
    runs = {}
    for mode in ("cuda_graph", "eager"):
        runs[mode] = measure(config, batch, mode)
        (args.out / f"{mode}.json").write_text(json.dumps(runs[mode], indent=2) + "\n")
    eager, graph = runs["eager"], runs["cuda_graph"]
    pairs = []
    for i, path in enumerate(args.input):
        different = [key for key in SHAPES if eager["traces"][i][key] != graph["traces"][i][key]]
        pairs.append(dict(file=path.name, seed=batch[i].seed, different=different,
                          exact=len(SHAPES)-len(different)))
    summary = dict(task=config.model.variant, torch=torch.__version__, cuda=torch.version.cuda,
                   pairs=pairs, eager_p50=eager["p50_s"], graph_p50=graph["p50_s"],
                   eager_p95=eager["p95_s"], graph_p95=graph["p95_s"],
                   n=len(eager["timings_s"]), p50_speedup=eager["p50_s"]/graph["p50_s"])
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
    if any(row["different"] for row in pairs):
        raise SystemExit("Alignment mismatch")


if __name__ == "__main__":
    main()
