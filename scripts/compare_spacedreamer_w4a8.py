"""Paired four-step native/reference qualification on one calibrated checkpoint."""

import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path

import numpy as np
import torch
from qi import InferenceRequest, Observation, PrecisionSpec
from qi.configuration import EngineConfig


def run(config, obs, attention, repeats):
    options = {"num_inference_steps": 4, "attention": attention}
    request = InferenceRequest(obs, seed=0, sampler=options)
    traced = replace(request, sampler=dict(options, alignment_trace=True))
    with config.load() as engine:
        engine.prepare([request, traced])
        with engine.open_session() as session:
            record = session.infer(traced)
            trace = record.cache_stats["alignment"]
            trace.record("action.physical", record.actions.values)
            times = []
            for _ in range(repeats):
                value = session.infer(request)
                times.append(value.timings["inference_s"])
    return trace.arrays, times


def delta(a, b):
    d = a.astype(np.float64) - b.astype(np.float64)
    return dict(
        max_abs=float(np.abs(d).max()),
        rmse=float(np.sqrt(np.mean(d * d))),
        different=int(np.count_nonzero(d)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("profile", "checkpoint", "observation", "report"):
        p.add_argument(key, type=Path)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    config = EngineConfig.read(args.profile)
    with np.load(args.observation, allow_pickle=False) as d:
        obs = Observation({k: d[k] for k in ("head_rgb", "depth_m")}, d["state"])
    traces, timings = {}, {}
    for name in ("bf16", "fa2", "steerquant_reference", "steerquant_native"):
        cfg = (
            config
            if name in ("bf16", "fa2")
            else replace(
                config,
                precision=PrecisionSpec(
                    default="int4", scheme=name, calibration=str(args.checkpoint)
                ),
            )
        )
        traces[name], times = run(
            cfg, obs, "fa2" if name == "fa2" else "sdpa", args.repeats
        )
        timings[name] = dict(
            samples_s=times,
            p50_s=float(np.median(times)),
            p95_s=float(np.percentile(times, 95)),
        )
        gc.collect()
        torch.cuda.empty_cache()
    ref, actual = traces["steerquant_reference"], traces["steerquant_native"]
    points = {k: delta(ref[k], actual[k]) for k in ref}
    stats = json.loads(
        Path(config.model.checkpoint).with_name("reference_norm_stats.json").read_text()
    )["norm_stats"]["actions"]
    threshold = (np.array(stats["q01"]) + np.array(stats["q99"])) / 2
    switches = {
        name: {
            str(c): (
                np.flatnonzero(np.diff(trace["action.physical"][:, c] > threshold[c]))
                + 1
            ).tolist()
            for c in (6, 13)
        }
        for name, trace in traces.items()
    }
    report = dict(
        observation=str(args.observation),
        checkpoint=str(args.checkpoint),
        timings=timings,
        first_difference=next((k for k, v in points.items() if v["different"]), None),
        native_vs_reference=points,
        gripper_switch_indices=switches,
        physical_by_group={
            group: delta(
                ref["action.physical"][:, idx], actual["action.physical"][:, idx]
            )
            for group, idx in (
                ("joints_rad", [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]),
                ("gripper_native", [6, 13]),
            )
        },
        versus_bf16={
            name: delta(t["action.physical"], traces["bf16"]["action.physical"])
            for name, t in traces.items()
        },
    )
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "first_difference": report["first_difference"],
                "physical": points["action.physical"],
                "timings": timings,
            }
        )
    )
