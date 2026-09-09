from __future__ import annotations

import pytest
from torch import nn

from qi.analysis.fastwam_joint_granularity_reuse import (
    classify_fastwam_joint_linear,
    discover_fastwam_joint_linear_targets,
    fastwam_joint_target_manifest,
    split_fastwam_role,
)


class TinyAttention(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.o = nn.Linear(width, width, bias=False)


class TinyBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.self_attn = TinyAttention(width)
        self.cross_attn = TinyAttention(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 2 * width, bias=False),
            nn.GELU(),
            nn.Linear(2 * width, width, bias=False),
        )


class TinyExpert(nn.Module):
    def __init__(self, width: int, layers: int):
        super().__init__()
        self.blocks = nn.ModuleList([TinyBlock(width) for _ in range(layers)])


class TinyMoT(nn.Module):
    def __init__(self, layers: int = 2):
        super().__init__()
        self.mixtures = nn.ModuleDict(
            {
                "video": TinyExpert(8, layers),
                "action": TinyExpert(4, layers),
            }
        )


def test_classifier_groups_qkv_and_excludes_constant_cross_kv():
    assert classify_fastwam_joint_linear(
        "mixtures.video.blocks.3.self_attn.q"
    ) == ("video.self_qkv", "mixtures.video.blocks.3.self_attn.qkv")
    assert classify_fastwam_joint_linear(
        "mixtures.action.blocks.2.cross_attn.q"
    ) == ("action.cross_q", None)
    assert classify_fastwam_joint_linear(
        "mixtures.action.blocks.2.cross_attn.k"
    ) is None
    assert classify_fastwam_joint_linear(
        "mixtures.action.blocks.2.cross_attn.v"
    ) is None
    assert classify_fastwam_joint_linear(
        "mixtures.video.blocks.1.ffn.0"
    ) == ("video.ffn_w1", None)
    assert split_fastwam_role("action.self_o") == ("action", "self_o")
    with pytest.raises(ValueError, match="invalid FastWAM"):
        split_fastwam_role("self_o")


def test_discovery_separates_expert_pools_and_reports_exact_cache_targets():
    model = TinyMoT(layers=2)
    targets = discover_fastwam_joint_linear_targets(model)
    manifest = fastwam_joint_target_manifest(model, targets)

    # Per expert/layer: self Q/K/V/O + cross Q/O + two FFN matrices.
    assert manifest["unique_linear_count"] == 2 * 2 * 8
    # Q/K/V share one activation group; the other five calls are separate.
    assert manifest["target_shared_group_count"] == 2 * 2 * 6
    assert manifest["expert_counts"] == {"action": 16, "video": 16}
    assert manifest["base_role_counts"] == {
        "cross_o": 4,
        "cross_q": 4,
        "ffn_w1": 4,
        "ffn_w2": 4,
        "self_o": 4,
        "self_qkv": 12,
    }
    assert manifest["excluded_constant_context_linear_count"] == 2 * 2 * 2
    assert manifest["unsupported"] == []

