"""Four-step joint video/geometry and action sampling, with external metric depth."""
from pathlib import Path
import hashlib
import importlib
import json
import sys

import numpy as np

REVISION = "4f097b0fed816316fdaa62b3dbdb4d6c73d427ef"
CHECKPOINT_SHA = "322568d6f49af9d5dec538b20486826a7ac6352b9e1abbcd9870112423cd1570"
MANIFEST_SHA = "ba90973d22e300c4b698adc9b2700bb8b22956c929431c4cca74d2e3b707a3f6"


def load_policy(checkpoint, device):
    path = Path(checkpoint).absolute()
    task = path.parent
    if path.name != "final_weights.pt":
        raise ValueError("Expected task/final_weights.pt")
    root = task.parent
    manifest = (root / "release_manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA:
        raise ValueError("Expected the pinned five-task 20-epoch release manifest")
    release = json.loads(manifest)
    if task.name not in release["tasks"]:
        raise ValueError("Unknown task for the pinned release")
    rows = {entry["path"]: entry for entry in release["files"]}
    for rel in (f"{task.name}/checkpoint_metadata.json", f"{task.name}/training_config.json",
                f"{task.name}/reference_norm_stats.json", f"{task.name}/text_context.pt",
                "runtime/spacedreamer_galexea.py"):
        if hashlib.sha256((root / rel).read_bytes()).hexdigest() != rows[rel]["sha256"]:
            raise ValueError(f"Release asset differs: {rel}")
    runtime = (root / "runtime").resolve()
    if str(runtime) not in sys.path[:1]:
        sys.path.insert(0, str(runtime))
    upstream = importlib.import_module("spacedreamer_galexea")
    if Path(upstream.__file__).resolve() != runtime / "spacedreamer_galexea.py":
        raise RuntimeError("Another SpaceDreamer release is already imported")
    # The pinned loader verifies the full weight hash against checkpoint_metadata.
    return upstream, upstream.SpaceDreamerGalaxea(task, device=device, verify_checkpoint=True)


def infer_dense(upstream, policy, obs, seed, trace=None, stages=None, *, graph=None, sparse=None):
    import torch
    from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

    device, dtype = policy.device, policy.dtype
    def predict(first, video, vt, context, action, state_z, at, mask):
        if sparse is not None:
            return sparse.predict(first, video, vt, context, action, state_z, at, mask)
        return policy.model(
            video, vt, context, action_tokens=action, initial_state=state_z,
            action_timestep=at, context_mask=mask, fuse_vae_embedding_in_latents=True,
        )

    events = []
    def mark(name):
        if stages is not None:
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream(device))
            events.append((name, event))
    mark("start")
    state = np.asarray(obs.state, dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Expected finite physical state[14]")
    rgb, depth = upstream.observation_pixels(
        obs.cameras["head_rgb"], obs.cameras["depth_m"], source_hw=tuple(policy.config["source_video_hw"])
    )
    with torch.inference_mode():
        mark("preprocess")
        rgb_z = policy.vae.single_encode(rgb.to(device, dtype), device=device)
        mark("rgb_vae")
        depth_z = policy.vae.single_encode(depth.to(device, dtype), device=device)
        mark("depth_vae")
        context, mask = policy.text_context(obs.prompt or None)
        state_z = torch.from_numpy(upstream.normalize(state, policy.norm["state"]))[None].to(device, dtype)
        generator = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
        video = torch.randn((1, 144, 9, 16, 16), device=device, dtype=dtype, generator=generator)
        action = torch.randn((1, 32, 14), device=device, dtype=dtype, generator=generator)
        if trace is not None:
            trace.conditions(rgb_z, depth_z, state_z, context, mask)
            trace.record("noise.video", video)
            trace.record("noise.action", action)

        def condition_frame_zero():
            video[:, :48, :1] = rgb_z
            video[:, 48:96, :1] = depth_z

        condition_frame_zero()
        video_solver = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=policy.config["video_shift"])
        action_solver = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=policy.config["action_shift"])
        video_ts, video_dt = video_solver.build_inference_schedule(4, device, dtype)
        action_ts, action_dt = action_solver.build_inference_schedule(4, device, dtype)
        mark("conditioning")
        for i in range(4):
            if hasattr(policy, "qi_schedule"):
                state_index, device_step = policy.qi_schedule
                state_index.set(i)
                device_step.fill_(i)
            vt, at = video_ts[i].expand(1), action_ts[i].expand(1)
            inputs = (video, vt, context, action, state_z, at, mask)
            pred = predict(i == 0, *inputs) if graph is None else graph.run(i, predict, *inputs)
            if trace is not None:
                trace.prediction(i, vt, at, pred)
            video = video_solver.step(pred["video"], video_dt[i], video)
            action = action_solver.step(pred["action"], action_dt[i], action)
            condition_frame_zero()
            if trace is not None:
                trace.updated(i, video, action)
            mark(f"denoise_{i}")
        normalized = action[0].float().cpu().numpy()
        physical = upstream.denormalize(normalized, policy.norm["actions"]).astype(np.float32)
        if physical.shape != (32, 14) or not np.isfinite(normalized).all() or not np.isfinite(physical).all():
            raise FloatingPointError("Invalid normalized or physical action chunk")
        if trace is not None:
            trace.record("action.normalized", normalized)
        mark("decode")
        if stages is not None:
            events[-1][1].synchronize()
            stages.update({name + "_seconds": start.elapsed_time(end) / 1000
                           for (_, start), (name, end) in zip(events, events[1:])})
        return physical
