"""Run one offline path per process, or compare two saved traces on CPU."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from qi import InferenceRequest, Observation
from qi.configuration import EngineConfig
from qi.models.spacedreamer.alignment import Trace, compare
from qi.models.spacedreamer.dense import CHECKPOINT_SHA, load_policy


def reference(config, observation, seed):
    import torch
    _, policy = load_policy(config.model.checkpoint, config.device.device)
    import joint_rgb_geometry_action_diffusion as sampler

    for _ in range(config.execution.warmup):
        policy.infer_action(observation.cameras["head_rgb"], observation.state,
                            depth_m=observation.cameras["depth_m"], seed=seed, num_inference_steps=4)
    trace = Trace()
    noises = iter(("noise.video", "noise.action"))

    class SamplingTorch:
        def __getattr__(self, name):
            return getattr(torch, name)

        def randn(self, *args, **kwargs):
            value = torch.randn(*args, **kwargs)
            trace.record(next(noises), value)
            return value

    original = policy.infer_action_latents
    def observe_conditions(rgb, depth, state, context, mask, **options):
        trace.conditions(rgb, depth, state, context, mask)
        return original(rgb, depth, state, context, mask, **options)

    step = 0
    def observe_forward(module, args, kwargs, output):
        nonlocal step
        video, vt, _ = args
        if step:
            trace.updated(step - 1, video, kwargs["action_tokens"])
        trace.prediction(step, vt, kwargs["action_timestep"], output)
        step += 1

    with ExitStack() as scoped:
        # Only the dedicated reference process observes the unchanged upstream sampler.
        scoped.enter_context(patch.object(sampler, "torch", SamplingTorch()))
        scoped.enter_context(patch.object(policy, "infer_action_latents", observe_conditions))
        scoped.callback(policy.model.register_forward_hook(observe_forward, with_kwargs=True).remove)
        actions, result = policy.infer_action(observation.cameras["head_rgb"], observation.state,
                                              depth_m=observation.cameras["depth_m"], seed=seed,
                                              num_inference_steps=4, return_latents=True)
    if step != 4:
        raise ValueError(f"Expected four model forwards, observed {step}")
    trace.updated(3, torch.cat([result[key] for key in ("rgb", "depth", "point")], dim=1), result["action"])
    trace.record("action.normalized", result["action"][0].float())
    trace.record("action.physical", actions)
    return trace


def run_qi(config, observation, seed):
    request = InferenceRequest(observation, seed=seed, sampler={"num_inference_steps": 4, "alignment_trace": True})
    with config.load() as engine:
        engine.prepare([request])
        with engine.open_session() as session:
            result = session.infer(request)
    trace = result.cache_stats["alignment"]
    trace.record("action.physical", result.actions.values)
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("reference", "qi"):
        sub = modes.add_parser(mode)
        sub.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] /
                         "configs/engine/spacedreamer_stack_cups_orin_bf16.json")
        sub.add_argument("--observation", required=True, type=Path)
        sub.add_argument("--output", required=True, type=Path)
        sub.add_argument("--seed", default=0, type=int)
    diff = modes.add_parser("compare")
    diff.add_argument("left", type=Path)
    diff.add_argument("right", type=Path)
    diff.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.mode == "compare":
        report = compare(args.left, args.right)
        text = json.dumps(report, indent=2)
        if args.report:
            args.report.write_text(text + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "points"}))
        return 0 if report["exact"] else 1

    import torch
    config = EngineConfig.read(args.config)
    with np.load(args.observation, allow_pickle=False) as data:
        observation = Observation(cameras={k: data[k] for k in ("head_rgb", "depth_m")}, state=data["state"])
    identity = dict(revision=config.model.revision, checkpoint=CHECKPOINT_SHA,
                    observation_sha256=hashlib.sha256(args.observation.read_bytes()).hexdigest(),
                    seed=args.seed, steps=4, dtype="bfloat16", torch=str(torch.__version__),
                    device=torch.cuda.get_device_name(config.device.device), cuda=torch.version.cuda)
    trace = (reference if args.mode == "reference" else run_qi)(config, observation, args.seed)
    trace.save(args.output, identity)
    print(f"{args.mode}: saved {len(trace.arrays)} points to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
