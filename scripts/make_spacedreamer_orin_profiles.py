"""Write offline BF16, sparse SteerQuant, and fused profiles for one active task."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

from spacedreamer_tasks import DEFAULT_BITS

TEMPLATE = Path(__file__).resolve().parents[1] / "configs/engine/spacedreamer_stack_cups_orin_bf16.json"


def profiles(task, release, calibration, output, bits=None, keep=48):
    """Paths are relative to each profile so that the whole tree can be moved."""
    if task not in DEFAULT_BITS or type(keep) is not int or not 1 <= keep < 64:
        raise ValueError("Expected an active task and a per-frame keep budget of 1 to 63")
    bits = DEFAULT_BITS[task] if bits is None else bits
    if bits not in (4, 8):
        raise ValueError("Expected W4A8 or W8A8")
    dense = json.loads(TEMPLATE.read_text())
    dense["model"].update(
        variant=task, checkpoint=os.path.relpath(release / task / "final_weights.pt", output)
    )
    dense["execution"].update(mode="cuda_graph", warmup=1)
    previous = deepcopy(dense)
    previous["precision"] = dict(
        default=f"int{bits}", scheme="steerquant_native", calibration=os.path.relpath(calibration, output)
    )
    previous["reuse"] = dict(name="sparse_wam", parameters=dict(keep=keep))
    fused = deepcopy(previous)
    previous["reuse"]["parameters"]["fused_rope"] = False
    fused["reuse"]["parameters"].update(fused_sparse=True, fused_ffn="both")
    return {"bf16": dense, "previous": previous, "fused": fused}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=DEFAULT_BITS, required=True)
    parser.add_argument("--release", type=Path, required=True, help="Pinned 20-epoch release root")
    parser.add_argument("--calibration", type=Path, required=True, help="Matching SteerQuant checkpoint.pt")
    parser.add_argument("--bits", type=int, choices=(4, 8), help="Default W8 for zipper, W4 for cups/charger")
    parser.add_argument("--keep", type=int, default=48)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = profiles(args.task, args.release, args.calibration, args.out, args.bits, args.keep)
    args.out.mkdir(parents=True, exist_ok=True)
    for tag, cfg in files.items():
        path = args.out / f"{args.task}-{tag}.json"
        with path.open("x") as handle:
            json.dump(cfg, handle, indent=2)
            handle.write("\n")
        print(path)


if __name__ == "__main__":
    main()
