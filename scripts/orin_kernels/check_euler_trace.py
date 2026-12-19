"""Compare Euler arithmetic with one recorded four-step cup_20 BF16 trace."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from qi.models.spacedreamer.alignment import SHAPES
from qi.models.spacedreamer.dense import CHECKPOINT_SHA, REVISION
from qi.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler


def check(trace, config, device):
    metadata = json.loads(str(trace["metadata"]))
    identity = metadata["identity"]
    if (identity["revision"], identity["checkpoint"], identity["steps"], identity["dtype"]) != (
        REVISION, CHECKPOINT_SHA, 4, "bfloat16"
    ):
        raise ValueError("Expected a four-step BF16 trace from the pinned cup_20 checkpoint")

    def tensor(name):
        values = trace[name]
        if (metadata["dtypes"][name] != "bfloat16" or values.shape != SHAPES[name]
                or values.dtype != np.float32 or not np.isfinite(values).all()):
            raise ValueError(f"Invalid recorded BF16 tensor at {name}")
        return torch.from_numpy(values).to(device=device, dtype=torch.bfloat16)

    rgb, depth = tensor("condition.rgb"), tensor("condition.depth")

    def restore_frame(video):
        video[:, :48, :1] = rgb
        video[:, 48:96, :1] = depth

    rows = []
    for stream in ("video", "action"):
        solver = WanContinuousFlowMatchScheduler(shift=config[f"{stream}_shift"])
        times, deltas = solver.build_inference_schedule(4, device, torch.bfloat16)
        sample = tensor(f"noise.{stream}")
        if stream == "video":
            restore_frame(sample)
        for step, (time, delta) in enumerate(zip(times, deltas, strict=True)):
            prefix = f"step.{step}"
            expected_time = tensor(f"{prefix}.t.{stream}")
            torch.testing.assert_close(time.reshape(1), expected_time, rtol=0, atol=0)
            velocity = tensor(f"{prefix}.velocity.{stream}")
            expected = tensor(f"{prefix}.updated.{stream}")
            baseline = solver.step(velocity, delta, sample)
            # FlashRT gpu_euler_step uses FP32 state/dt and FP16 velocity.
            # Model that arithmetic, then cast back at the BF16 model boundary.
            candidate = torch.addcmul(sample.float(), velocity.half().float(), delta.float()).bfloat16()
            if stream == "video":
                restore_frame(baseline)
                restore_frame(candidate)
            rows.append(dict(stream=stream, step=step, delta=delta.item(), elements=expected.numel(),
                             baseline_different=(baseline != expected).sum().item(),
                             fp32_update_different=(candidate != expected).sum().item(),
                             fp32_update_max_abs=(candidate.float() - expected.float()).abs().max().item()))
            # Reset to the captured input to isolate this step from earlier errors.
            sample = expected
    return dict(identity=identity, evaluator=str(device), torch=str(torch.__version__), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("training_config", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    with np.load(args.trace, allow_pickle=False) as trace, torch.inference_mode():
        result = check(trace, json.loads(args.training_config.read_text()), torch.device(args.device))
    print(json.dumps(result, indent=2))
    return int(any(row["baseline_different"] for row in result["rows"]))


if __name__ == "__main__":
    raise SystemExit(main())
