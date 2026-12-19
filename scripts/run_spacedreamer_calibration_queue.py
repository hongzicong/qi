"""Run four-step W4/W8 video FFN calibration, serially on one Orin."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def run(args):
    inventory = json.loads(args.inventory.read_text())
    jobs = []
    for task in inventory:
        name = task["task"]
        splits = {e["episode"]: e["split"] for e in task["episodes"]}
        paths = [
            args.observations / name / "calibration" / (episode + ".npz")
            for episode, split in splits.items()
            if split == "calibration"
        ]
        if len(paths) != 7 or len(splits) != 10:
            raise ValueError(f"Unexpected episode split for {name}")
        for bits in (4, 8):
            jobs.append((name, bits, args.weights / name / "final_weights.pt", paths))
    if len({j[0] for j in jobs}) != 5:
        raise ValueError("Expected five distinct task checkpoints")
    while jobs:
        for index, (name, bits, weights, paths) in enumerate(jobs):
            out = args.output / name / f"w{bits}a8"
            if (out / "checkpoint.pt").is_file() and (
                out / "calibration.json"
            ).is_file():
                jobs.pop(index)
                break
            if not weights.is_file() or not all(path.is_file() for path in paths):
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable,
                "-Bu",
                str(Path(__file__).with_name("calibrate_spacedreamer.py")),
                "--weights",
                str(weights),
                "--bits",
                str(bits),
                "--input",
                *map(str, paths),
                "--site",
                "video_expert.blocks.*.ffn.0",
                "--site",
                "video_expert.blocks.*.ffn.2",
                "--probes",
                "8",
                "--output",
                str(out),
            ]
            print("Starting", name, bits, flush=True)
            with out.with_suffix(".log").open("a") as log:
                subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, check=True
                )
            jobs.pop(index)
            break
        else:
            if not args.wait:
                raise FileNotFoundError(
                    "Missing pinned weights or calibration observations"
                )
            time.sleep(20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory", "observations", "weights", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--wait",
        action="store_true",
        help="Wait for SHA-verified weights and published episode bundles",
    )
    run(p.parse_args())
