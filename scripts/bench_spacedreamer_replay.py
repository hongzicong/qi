"""Offline recorded RGB/state -> streaming VDA -> Qi -> simulated 20 Hz queue.

No hardware interfaces. The recorded world does not react to predicted actions.
The virtual executor holds on empty, discards superseded rows and never publishes.
"""
import argparse
from bisect import bisect_right
from contextlib import redirect_stdout
import hashlib
import io
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from qi import Observation, InferenceRequest
from qi.configuration import EngineConfig
from prepare_spacedreamer_observations import (
    read_episode, RGB, TOPICS, load_vda, load_config, model_rgb, training_letterbox_rgb,
)


def frames_from_bag(path, config):
    streams = read_episode(path)
    states = [streams[k] for k in TOPICS[1:5]]
    stamps = [[t for t, _ in stream] for stream in states]
    frames = []
    for stamp, jpeg in streams[RGB]:
        parts = []
        for stream, ts in zip(states, stamps):
            # Use only feedback already available at the frame timestamp.
            i = bisect_right(ts, stamp) - 1
            if i < 0 or stamp - ts[i] > 50_000_000:
                break
            parts.append(stream[i][1])
        if len(parts) == 4:
            frames.append((stamp, jpeg, np.concatenate(parts).astype(np.float32)))
    if len(frames) < 64:
        raise ValueError("Episode has fewer than 64 synchronized frames")
    return frames


def simulate(rows, horizon):
    gaps = []
    previous = None
    for row in rows:
        tick = math.ceil(row["ready_s"] * 20)
        if previous is not None:
            gaps.append(max(0, tick - previous - horizon))
        previous = tick
    return dict(holds=sum(g > 0 for g in gaps), empty_ticks=sum(gaps),
                total_intervals=len(gaps), missing_ticks=gaps)


def phase(session, frames, vda, config, mode, count):
    vda.transform = None
    vda.frame_id_list, vda.frame_cache_list, vda.id = [], [], -1
    stamp0 = frames[31][0]
    stamps = [(f[0] - stamp0) * 1e-9 for f in frames]
    stream = torch.cuda.Stream(priority=0)
    events, rows = [], []

    def process(index):
        _, jpeg, feedback = frames[index]
        bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        rgb = model_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), config)
        boxed, _ = training_letterbox_rgb(rgb, config)
        with torch.inference_mode(), torch.cuda.stream(stream):
            depth = vda.infer_video_depth_one(boxed, input_size=518, device="cuda", fp32=False)
        depth = np.asarray(depth, dtype=np.float32)
        if depth.shape != (224, 224) or not np.isfinite(depth).all():
            raise ValueError("Invalid VDA output")
        return Observation({"head_rgb": rgb, "depth_m": depth}, feedback)

    for index in range(32):
        obs = process(index)
    start = time.perf_counter()
    elapsed = lambda: time.perf_counter() - start
    index = 31

    def advance():
        nonlocal index
        while True:
            now = elapsed()
            # At 20 Hz the replay source exposes the latest recorded frame.
            tick = math.floor(now * 20) / 20
            if tick > stamps[-1]:
                raise RuntimeError("Recording exhausted before end of replay")
            latest = bisect_right(stamps, tick) - 1
            if latest > index:
                break
            time.sleep(0.002)
        index = latest
        observation = process(index)
        events.append(dict(index=index, started=now, done=elapsed(), stamp=stamps[index]))
        return observation

    for i in range(count):
        if i and mode == "on_demand":
            obs = advance()
        elif i and events[-1]["index"] <= rows[-1]["frame"]:
            obs = advance()
        frame = index
        begin = elapsed()
        # A single engine worker runs policy, while this thread runs VDA.
        future = session.submit(InferenceRequest(obs, seed=0, sampler={"attention": "sdpa"}))
        done = []
        future._future.add_done_callback(lambda _, saved=done: saved.append(elapsed()))
        if mode != "on_demand":
            while not future.done():
                obs = advance()
        result = future.result()
        ready = done[0] if done else elapsed()
        actions = result.actions.values
        if actions.shape != (32, 14) or not np.isfinite(actions).all():
            raise ValueError("Invalid predicted action")
        rows.append(dict(frame=frame, source_s=stamps[frame], submit_s=begin, ready_s=ready,
                         policy_s=float(result.timings["inference_s"]), age_s=ready-stamps[frame],
                         action_sha256=hashlib.sha256(actions.tobytes()).hexdigest()))
    end = elapsed()
    stats = {}
    for key in ("policy_s", "age_s"):
        values = [r[key] for r in rows]
        stats[key] = dict(p50=float(np.median(values)), p95=float(np.percentile(values, 95)))
    stats.update(vda_fps=len(events)/end, executor32=simulate(rows, 32), executor24=simulate(rows, 24))
    return dict(summary=stats, rows=rows, vda_events=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("profile", "bag", "contract", "vda", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--modes", nargs="+", default=["concurrent", "priority", "on_demand"],
                        choices=["concurrent", "priority", "on_demand"])
    args = parser.parse_args()
    cfg = EngineConfig.read(args.profile)
    config = load_config(args.contract)
    frames = frames_from_bag(args.bag, config)
    duration = (frames[-1][0] - frames[31][0]) * 1e-9
    print("Synchronized frames:", len(frames), "available seconds:", duration, flush=True)
    if args.count < 2:
        raise ValueError("At least two requests per phase")
    cv2.setNumThreads(1)
    vda = load_vda(args.vda)
    obs = Observation({"head_rgb": np.zeros((512, 640, 3), dtype=np.uint8),
                       "depth_m": np.ones((224, 224), dtype=np.float32)}, frames[0][2])
    data = dict(profile=json.loads(args.profile.read_text()), recording=args.bag.name,
                executor_hz=20, warmed_frames=32, duration_s=duration, phases={})
    with cfg.load() as engine:
        engine.prepare([InferenceRequest(obs, seed=0, sampler={"attention": "sdpa"})])
        for mode in args.modes:
            priority = 0 if mode == "concurrent" else -1
            policy_stream = torch.cuda.Stream(priority=priority)
            engine._worker.submit(torch.cuda.set_stream, policy_stream).result()
            with engine.open_session() as session:
                with redirect_stdout(io.StringIO()):
                    result = phase(session, frames, vda, config, mode, args.count)
            result["priority"] = policy_stream.priority
            data["phases"][mode] = result
            print(mode, result["summary"], flush=True)
            tmp = args.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
            tmp.replace(args.out)


if __name__ == "__main__":
    main()
