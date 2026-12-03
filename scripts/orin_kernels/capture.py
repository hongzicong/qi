"""Inventory the four denoise forwards and save one real operand set per shape."""

from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch
import hashlib
import json

import numpy as np
import torch
from qi.configuration import EngineConfig
from qi.models.spacedreamer.dense import load_policy

out = Path("/output/capture")
out.mkdir(exist_ok=True)
cfg = EngineConfig.read("configs/engine/spacedreamer_stack_cups_orin_bf16.json")
_, policy = load_policy(cfg.model.checkpoint, cfg.device.device)
from fastwam.models.wan22 import mot, wan_video_dit

counts = Counter()
sites = defaultdict(Counter)
weights = set()


def linear(name):
    def observe(module, args):
        x = args[0].reshape(-1, module.in_features)
        m, k = x.shape
        n = module.out_features
        key = f"linear_{m}_{k}_{n}_{int(module.bias is not None)}"
        counts[key] += 1
        sites[key][name] += 1
        if key not in weights:
            weights.add(key)
            torch.save(
                (
                    x.detach().cpu(),
                    module.weight.detach().cpu(),
                    None if module.bias is None else module.bias.detach().cpu(),
                ),
                out / (key + ".pt"),
            )

    return observe


original = wan_video_dit.flash_attention


def attention(q, k, v, num_heads, ctx_mask=None, **kwargs):
    key = f"attention_{q.size(1)}_{k.size(1)}"
    counts[key] += 1
    if key not in weights:
        weights.add(key)
        torch.save(
            (
                q.detach().cpu(),
                k.detach().cpu(),
                v.detach().cpu(),
                num_heads,
                None if ctx_mask is None else ctx_mask.cpu(),
            ),
            out / (key + ".pt"),
        )
    return original(q, k, v, num_heads, ctx_mask, **kwargs)


handles = [
    mod.register_forward_pre_hook(linear(name))
    for name, mod in policy.model.named_modules()
    if isinstance(mod, torch.nn.Linear)
]
with (
    np.load("/obs.npz") as obs,
    patch.object(wan_video_dit, "flash_attention", attention),
    patch.object(mot, "flash_attention", attention),
):
    y = policy.infer_action(
        obs["head_rgb"],
        obs["state"],
        depth_m=obs["depth_m"],
        seed=0,
        num_inference_steps=4,
    )
    np.save(out / "actions.npy", y)
for handle in handles:
    handle.remove()
(out / "inventory.json").write_text(
    json.dumps(
        dict(
            counts=counts,
            sites=sites,
            observation_sha256=hashlib.sha256(
                Path("/obs.npz").read_bytes()
            ).hexdigest(),
        ),
        indent=2,
    )
)
print(dict(counts))
