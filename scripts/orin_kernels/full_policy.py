"""Offline paired BF16 eager policy with native SDPA or all-visible FA2."""

from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median
import time
from unittest.mock import patch
import numpy as np
import torch
from qi.configuration import EngineConfig
from qi.models.spacedreamer.dense import load_policy, infer_dense
from qi import Observation

out = Path("/output")
torch.ops.load_library(str(out / "build/ops.so"))
cfg = EngineConfig.read("configs/engine/spacedreamer_stack_cups_orin_bf16.json")
up, p = load_policy(cfg.model.checkpoint, cfg.device.device)
p._load_vae()
from fastwam.models.wan22 import mot, wan_video_dit

with np.load("/obs.npz") as f:
    obs = Observation({"head_rgb": f["head_rgb"], "depth_m": f["depth_m"]}, f["state"])

baseline = wan_video_dit.flash_attention
allowed = set()


def verify(q, k, v, num_heads, ctx_mask=None, **kwargs):
    if ctx_mask is not None and not ctx_mask.all().item():
        raise ValueError("The fixed recording includes a mask requiring general SDPA")
    allowed.add((q.size(1), k.size(1)))
    return baseline(q, k, v, num_heads, ctx_mask, **kwargs)


def fa2(q, k, v, num_heads, ctx_mask=None, **kwargs):
    if (q.size(1), k.size(1)) not in allowed:
        raise ValueError("Unexpected attention layout")
    q, k, v = (t.reshape(1, -1, num_heads, 128).contiguous() for t in (q, k, v))
    y = torch.empty_like(q)
    lse = torch.empty((1, num_heads, q.size(1)), device=q.device, dtype=torch.float32)
    torch.ops.qi_orin.attention_out(q, k, v, y, lse)
    return y.flatten(2)


def run(fn):
    with ExitStack() as scope:
        for mod in (mot, wan_video_dit):
            scope.enter_context(patch.object(mod, "flash_attention", fn))
        torch.cuda.synchronize()
        start = time.perf_counter()
        actions = infer_dense(up, p, obs, 0)
        torch.cuda.synchronize()
        return time.perf_counter() - start, actions


def nomask(q, k, v, num_heads, ctx_mask=None, **kwargs):
    if (q.size(1), k.size(1)) not in allowed:
        raise ValueError("Unexpected attention layout")
    return baseline(q, k, v, num_heads, None, **kwargs)


results = {"sdpa": [], "sdpa_nomask": [], "fa2": []}
_, ref = run(verify)
run(fa2)
run(nomask)
routes = [("sdpa", baseline), ("sdpa_nomask", nomask), ("fa2", fa2)]
for i in range(9):
    offset = i % 3
    for name, fn in routes[offset:] + routes[:offset]:
        sec, actions = run(fn)
        results[name].append(sec)
        assert np.isfinite(actions).all()
        np.save(out / (name + "_actions.npy"), actions)
a = np.load(out / "fa2_actions.npy").astype(float) - ref
summary = dict(
    seconds=results,
    max_abs=float(abs(a).max()),
    rmse=float(np.sqrt(np.mean(a * a))),
    bf16_repeat_exact=bool(np.array_equal(ref, np.load(out / "sdpa_actions.npy"))),
    shapes=sorted(allowed),
)
summary["p50_seconds"] = {key: median(times) for key, times in results.items()}
summary["action_deltas"] = {}
for route in results:
    delta = np.load(out / (route + "_actions.npy")).astype(float) - ref
    summary["action_deltas"][route] = dict(
        max_joint_rad=float(np.abs(np.delete(delta, [6, 13], axis=1)).max()),
        max_gripper_native=float(np.abs(delta[:, [6, 13]]).max()),
    )
(out / "policy_three_way.json").write_text(json.dumps(summary, indent=2))
print(summary)
