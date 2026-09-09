"""FastWAM-Joint target discovery for temporal activation reuse experiments."""

from __future__ import annotations

import re
from collections import Counter

from torch import nn

from qi.analysis.cosmos_activation_tiles import LinearTarget, role_manifest


TARGET_BASE_ROLES = {
    "ffn_w1",
    "ffn_w2",
    "self_qkv",
    "self_o",
    "cross_q",
    "cross_o",
}
EXPERTS = ("video", "action")

_BLOCK_LINEAR = re.compile(
    r"^mixtures\.(video|action)\.blocks\.(\d+)\."
    r"(self_attn|cross_attn|ffn)\.(q|k|v|o|0|2)$"
)


def split_fastwam_role(role: str) -> tuple[str, str]:
    expert, separator, base_role = role.partition(".")
    if not separator or expert not in EXPERTS or base_role not in TARGET_BASE_ROLES:
        raise ValueError(f"invalid FastWAM-Joint allocation role: {role!r}")
    return expert, base_role


def classify_fastwam_joint_linear(name: str) -> tuple[str, str | None] | None:
    """Classify one MoT Linear name into an expert-specific allocation pool."""

    match = _BLOCK_LINEAR.match(name)
    if match is None:
        return None
    expert, layer, family, leaf = match.groups()
    prefix = f"mixtures.{expert}.blocks.{layer}"
    if family == "self_attn":
        if leaf in {"q", "k", "v"}:
            return f"{expert}.self_qkv", prefix + ".self_attn.qkv"
        if leaf == "o":
            return f"{expert}.self_o", None
        return None
    if family == "cross_attn":
        if leaf == "q":
            return f"{expert}.cross_q", None
        if leaf == "o":
            return f"{expert}.cross_o", None
        # Cross-attention K/V consume request-constant context and are an exact
        # cache opportunity rather than a temporal-delta oracle target.
        return None
    if family == "ffn":
        if leaf == "0":
            return f"{expert}.ffn_w1", None
        if leaf == "2":
            return f"{expert}.ffn_w2", None
    return None


def discover_fastwam_joint_linear_targets(model: nn.Module) -> list[LinearTarget]:
    """Return time-varying MoT Linear targets from a FastWAM-Joint model or MoT."""

    mot = getattr(model, "mot", model)
    targets: list[LinearTarget] = []
    seen: set[int] = set()
    for name, module in mot.named_modules(remove_duplicate=False):
        if not isinstance(module, nn.Linear) or id(module) in seen:
            continue
        classification = classify_fastwam_joint_linear(name)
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


def fastwam_joint_target_manifest(
    model: nn.Module,
    targets: list[LinearTarget] | None = None,
) -> dict:
    mot = getattr(model, "mot", model)
    targets = (
        discover_fastwam_joint_linear_targets(mot)
        if targets is None
        else list(targets)
    )
    payload = role_manifest(targets)
    payload["target_shared_group_count"] = len(
        {target.shared_group or target.name for target in targets}
    )
    payload["expert_counts"] = dict(
        sorted(Counter(split_fastwam_role(target.role)[0] for target in targets).items())
    )
    payload["base_role_counts"] = dict(
        sorted(Counter(split_fastwam_role(target.role)[1] for target in targets).items())
    )
    payload["excluded_constant_context_linear_count"] = sum(
        isinstance(module, nn.Linear)
        and re.match(
            r"^mixtures\.(video|action)\.blocks\.\d+\.cross_attn\.(k|v)$",
            name,
        )
        is not None
        for name, module in mot.named_modules(remove_duplicate=False)
    )
    return payload


def validate_release_target_manifest(manifest: dict) -> None:
    expected_role_counts = {
        "cross_o": 60,
        "cross_q": 60,
        "ffn_w1": 60,
        "ffn_w2": 60,
        "self_o": 60,
        "self_qkv": 180,
    }
    checks = {
        "unique_linear_count": (manifest.get("unique_linear_count"), 480),
        "target_shared_group_count": (
            manifest.get("target_shared_group_count"),
            360,
        ),
        "excluded_constant_context_linear_count": (
            manifest.get("excluded_constant_context_linear_count"),
            120,
        ),
        "base_role_counts": (manifest.get("base_role_counts"), expected_role_counts),
        "expert_counts": (
            manifest.get("expert_counts"),
            {"action": 240, "video": 240},
        ),
    }
    failures = {
        key: {"actual": actual, "expected": expected}
        for key, (actual, expected) in checks.items()
        if actual != expected
    }
    if failures:
        raise RuntimeError(f"unexpected FastWAM-Joint target manifest: {failures}")


__all__ = [
    "EXPERTS",
    "TARGET_BASE_ROLES",
    "classify_fastwam_joint_linear",
    "discover_fastwam_joint_linear_targets",
    "fastwam_joint_target_manifest",
    "split_fastwam_role",
    "validate_release_target_manifest",
]
