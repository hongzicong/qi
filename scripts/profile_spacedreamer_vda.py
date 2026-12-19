"""Measure warm offline VDA/policy contention on one GPU, without robot I/O."""

import argparse
import io
import json
import multiprocessing as mp
from contextlib import redirect_stdout
from pathlib import Path
from threading import Event, Thread
import time
import numpy as np


def vda_worker(args, pipe, stop):
    import cv2
    import torch
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    from audit_spacedreamer_recordings import RGB
    from prepare_spacedreamer_observations import load_vda
    from spacedreamer_r1.contract import model_rgb, training_letterbox_rgb, load_config

    config = load_config(args.contract)
    with args.bag.open("rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        frames = []
        for _, _, _, msg in reader.iter_decoded_messages(topics=[RGB]):
            rgb = cv2.cvtColor(
                cv2.imdecode(
                    np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR
                ),
                cv2.COLOR_BGR2RGB,
            )
            frames.append(training_letterbox_rgb(model_rgb(rgb, config), config)[0])
            if len(frames) == 240:
                break
    cfg = load_vda(args.vda)
    with torch.inference_mode(), redirect_stdout(io.StringIO()):

        def step(i):
            cfg.infer_video_depth_one(
                frames[i % len(frames)], input_size=518, device="cuda", fp32=False
            )

        for i in range(12):
            step(i)
        pipe.send("ready")
        while pipe.recv() == "start":
            i = 0
            start = time.perf_counter()
            pipe.send("running")
            while not stop.is_set():
                step(i + 12)
                i += 1
            torch.cuda.synchronize()
            pipe.send(dict(frames=i, seconds=time.perf_counter() - start))


def summary(values):
    return dict(
        samples=values,
        p50=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
    )


def sample_load(stop, values):
    while not stop.wait(0.1):
        for p in Path("/sys/devices/platform").glob("*gpu/load"):
            values.append(float(p.read_text()) / 10)
            break


def main(args):
    from qi.configuration import EngineConfig
    from qi import InferenceRequest, Observation

    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    stop = ctx.Event()
    proc = ctx.Process(target=vda_worker, args=(args, child, stop), daemon=True)
    proc.start()
    child.close()

    def receive():
        if not parent.poll(180):
            raise RuntimeError("Depth worker timed out")
        return parent.recv()

    try:
        assert receive() == "ready"
        with np.load(args.obs) as d:
            request = InferenceRequest(
                Observation({k: d[k] for k in ("head_rgb", "depth_m")}, d["state"]),
                seed=0,
            )
        report = {}
        with EngineConfig.read(args.profile).load() as engine:
            engine.prepare([request])
            with engine.open_session() as session:
                for phase in ("vda", "policy", "concurrent"):
                    profile = args.capture_concurrent and phase == "concurrent"
                    if profile:
                        import torch
                        torch.cuda.cudart().cudaProfilerStart()
                    stop.clear()
                    if phase != "policy":
                        parent.send("start")
                        assert receive() == "running"
                    quit_sample = Event()
                    loads = []
                    t = Thread(target=sample_load, args=(quit_sample, loads))
                    t.start()
                    try:
                        samples = []
                        if phase == "vda":
                            time.sleep(args.seconds)
                        else:
                            for _ in range(args.repeats):
                                start = time.perf_counter()
                                session.infer(request)
                                samples.append(time.perf_counter() - start)
                    finally:
                        quit_sample.set()
                        t.join()
                    row = {"gpu_load_percent": summary(loads) if loads else None}
                    if samples:
                        row["policy_seconds"] = summary(samples)
                    if phase != "policy":
                        stop.set()
                        row["vda"] = receive()
                        row["vda"]["hz"] = row["vda"]["frames"] / row["vda"]["seconds"]
                    report[phase] = row
                    if profile:
                        torch.cuda.cudart().cudaProfilerStop()
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        stop.set()
        if proc.is_alive():
            parent.send("quit")
        proc.join(8)
        if proc.is_alive():
            proc.terminate()
            proc.join()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "obs", "bag", "contract", "vda", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("--seconds", type=float, default=10)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--capture-concurrent",action="store_true",help="Mark the concurrent phase for Nsight Systems")
    main(p.parse_args())
