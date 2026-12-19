"""Expand week-two calibration and compare nested scopes using the same held-out data."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

import torch


SCOPES = {
    "video_attention": (240, ("video_expert.blocks.*.self_attn.*", "video_expert.blocks.*.cross_attn.*")),
    "action": (300, ("action_expert.blocks.*",)),
}


def call(cmd, log, output=None):
    print(time.strftime("%F %T"), log, flush=True)
    with log.open("a") as stream:
        subprocess.run([sys.executable, "-B", *cmd], stdout=output or stream, stderr=stream, check=True)


def load_component(path, task, bits, expected, inputs):
    report = json.loads((path / "calibration.json").read_text())
    if (sorted(report["inputs"]) != sorted(str(p) for p in inputs)
            or [report[k] for k in ("probes", "d_epochs", "gamma_epochs", "weight_bits")] != [8, 20, 30, bits]):
        raise ValueError(f"Different calibration recipe at {path}")
    ckpt = torch.load(path / "checkpoint.pt", weights_only=True, map_location="cpu")
    if (ckpt["format"] != f"jimmy_spacedreamer_w{bits}a8_v1" or ckpt["task"] != task
            or ckpt["steps"] != 4 or len(ckpt["sites"]) != expected):
        raise ValueError(f"Unexpected identity or number of sites at {path}")
    return ckpt


def evaluate(profile, tests, base, dst):
    cfg = dst / "profile.json"
    cfg.write_text(json.dumps(profile, indent=2) + "\n")
    csv_path = dst / "accuracy.csv"
    if not csv_path.exists():
        with csv_path.with_suffix(".tmp").open("w") as out:
            call(["-m", "qi.spacedreamer_bench", "acc", "--profile", cfg, "--input", *tests,
                  "--seeds", "0", "1", "2", "3", "4"], dst / "evaluation.log", out)
        csv_path.with_suffix(".tmp").replace(csv_path)

    def values(path):
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        keys = {(r["observation"], int(r["seed"]), int(r["valid_values"])) for r in rows}
        if len(keys) != 15 or len(rows) != 15:
            raise ValueError(path)
        return keys, statistics.mean(float(r["normalized_rmse"]) for r in rows)
    keys, ref = values(base)
    test_keys, rmse = values(csv_path)
    if keys != test_keys or not (0 <= rmse < float("inf") and ref > 0):
        raise ValueError("Mismatched observation/seed/label pairs or invalid metrics")
    result = dict(pairs=15, bf16=ref, rmse=rmse, ratio=rmse/ref, passed=rmse <= ref*1.05)
    (dst / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(dst, result, flush=True)


def expand(args, task, bits, scope):
    suite = args.previous / "heldout-eval"
    profile = json.loads((suite / f"{task}-bf16.json").read_text())
    inputs = sorted((args.observations / task / "calibration").glob("*.npz"))
    tests = sorted((args.observations / task / "test").glob("*.npz"))
    if len(inputs) != 7 or len(tests) != 3 or {p.stem for p in inputs} & {p.stem for p in tests}:
        raise ValueError(f"Invalid split: {task}")
    tag = f"w{bits}a8"
    folder = args.out / task / tag
    dst = folder / scope
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "result.json").exists():
        return
    if shutil.disk_usage(dst).free < 32 * 2**30:
        raise RuntimeError("Insufficient free space for another calibration and merged checkpoint")
    if not (dst / "calibration.json").exists():
        patterns = [arg for pattern in SCOPES[scope][1] for arg in ("--site", pattern)]
        call([Path(__file__).with_name("calibrate_spacedreamer.py"),
              "--weights", profile["model"]["checkpoint"], "--input", *inputs, *patterns,
              "--output", dst, "--bits", str(bits), "--probes", "8", "--d-epochs", "20",
              "--gamma-epochs", "30"], dst / "calibration.log")
    merged = dst / "merged.pt"
    if not merged.exists():
        bundle = load_component(args.previous / "calibration" / task / tag, task, bits, 60, inputs)
        for name, (count, _) in SCOPES.items():
            new = load_component(folder / name, task, bits, count, inputs)
            if bundle["weights_sha256"] != new["weights_sha256"]:
                raise ValueError("Different bases")
            bundle["sites"].extend(new["sites"])
            if name == scope:
                break
        expected = 300 if scope == "video_attention" else 600
        if len(set(s["module_name"] for s in bundle["sites"])) != expected:
            raise ValueError("Incorrect coverage")
        torch.save(bundle, merged.with_suffix(".tmp"))
        merged.with_suffix(".tmp").replace(merged)
        del new, bundle
    profile["precision"] = dict(default=f"int{bits}", scheme="steerquant_native", calibration=str(merged))
    profile["execution"].update(mode="cuda_graph", warmup=1)
    evaluate(profile, tests, suite / f"{task}-bf16-acc.csv", dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("observations", "previous", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--bits", nargs="+", type=int, choices=(4, 8), default=[4, 8])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for task in args.tasks:
            for scope in SCOPES:
                for bits in args.bits:
                    expand(args, task, bits, scope)


if __name__ == "__main__":
    main()
