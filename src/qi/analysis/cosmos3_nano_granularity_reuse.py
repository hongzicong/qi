"""Cosmos3 Nano generation-tower targets for temporal activation reuse."""

from __future__ import annotations

import re
from collections import Counter

from torch import nn

from qi.analysis.cosmos_activation_tiles import LinearTarget, role_manifest


TARGET_ROLES = {
    "gen_self_qkv",
    "gen_self_o",
    "gen_ffn_w1",
    "gen_ffn_w2",
}

_TARGET = re.compile(
    r"^net\.language_model\.model\.layers\.(\d+)"
    r"(?:\._orig_mod)?\."
    r"(self_attn|mlp_moe_gen)\."
    r"(q_proj_moe_gen|k_proj_moe_gen|v_proj_moe_gen|o_proj_moe_gen|"
    r"gate_proj|up_proj|down_proj)$"
)


def classify_cosmos3_nano_linear(name: str) -> tuple[str, str] | None:
    """Return the allocation role and shared-input group for a Nano Linear."""

    match = _TARGET.match(name)
    if match is None:
        return None
    layer, family, leaf = match.groups()
    prefix = f"nano.layers.{layer}"
    if family == "self_attn":
        if leaf in {"q_proj_moe_gen", "k_proj_moe_gen", "v_proj_moe_gen"}:
            return "gen_self_qkv", prefix + ".self_qkv"
        if leaf == "o_proj_moe_gen":
            return "gen_self_o", prefix + ".self_o"
        return None
    if leaf in {"gate_proj", "up_proj"}:
        return "gen_ffn_w1", prefix + ".ffn_w1"
    if leaf == "down_proj":
        return "gen_ffn_w2", prefix + ".ffn_w2"
    return None


def discover_cosmos3_nano_linear_targets(model: nn.Module) -> list[LinearTarget]:
    """Discover the time-varying generation-tower QKVO and FFN projections."""

    targets: list[LinearTarget] = []
    seen: set[int] = set()
    for name, module in model.named_modules(remove_duplicate=False):
        if not isinstance(module, nn.Linear) or id(module) in seen:
            continue
        classification = classify_cosmos3_nano_linear(name)
        if classification is None:
            continue
        seen.add(id(module))
        role, shared_group = classification
        targets.append(
            LinearTarget(
                name=name,
                role=role,
                module=module,
                shared_group=shared_group,
            )
        )
    return targets


def cosmos3_nano_target_manifest(
    model: nn.Module, targets: list[LinearTarget] | None = None
) -> dict:
    selected = (
        discover_cosmos3_nano_linear_targets(model)
        if targets is None
        else list(targets)
    )
    payload = role_manifest(selected)
    payload["target_shared_group_count"] = len(
        {target.shared_group or target.name for target in selected}
    )
    payload["role_counts"] = dict(
        sorted(Counter(target.role for target in selected).items())
    )
    return payload


def validate_cosmos3_nano_target_manifest(manifest: dict) -> None:
    expected = {
        "unique_linear_count": 252,
        "target_shared_group_count": 144,
        "role_counts": {
            "gen_ffn_w1": 72,
            "gen_ffn_w2": 36,
            "gen_self_o": 36,
            "gen_self_qkv": 108,
        },
    }
    failures = {
        key: {"actual": manifest.get(key), "expected": value}
        for key, value in expected.items()
        if manifest.get(key) != value
    }
    if failures:
        raise RuntimeError(f"unexpected Cosmos3 Nano target manifest: {failures}")


__all__ = [
    "TARGET_ROLES",
    "classify_cosmos3_nano_linear",
    "cosmos3_nano_target_manifest",
    "discover_cosmos3_nano_linear_targets",
    "validate_cosmos3_nano_target_manifest",
]
