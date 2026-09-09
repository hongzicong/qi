from __future__ import annotations

import numpy as np
import torch
from torch import nn

from qi.analysis.cosmos_activation_tiles import (
    ActivationTileController,
    ActivationTileSpec,
    FFNWeightPermutation,
    action_metrics,
    balanced_coactivation_permutation,
    classify_linear_role,
    discover_linear_targets,
    mask_activation_tiles,
    role_manifest,
)


class FakeAttention(nn.Module):
    def __init__(self, width: int, context: int | None = None):
        super().__init__()
        source = width if context is None else context
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(source, width, bias=False)
        self.v_proj = nn.Linear(source, width, bias=False)
        self.output_proj = nn.Linear(width, width, bias=False)


class FakeMLP(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.layer1 = nn.Linear(width, hidden, bias=False)
        self.activation = nn.GELU()
        self.layer2 = nn.Linear(hidden, width, bias=False)

    def forward(self, value):
        return self.layer2(self.activation(self.layer1(value)))


class FakeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = FakeAttention(8)
        self.cross_attn = FakeAttention(8, context=4)
        self.mlp = FakeMLP(8, 16)
        self.adaln_modulation_self_attn = nn.Sequential(
            nn.SiLU(), nn.Linear(8, 2, bias=False), nn.Linear(2, 24, bias=False)
        )


class FakeCosmos(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([FakeBlock()])
        self.t_embedder = nn.Sequential(nn.Linear(1, 8), nn.SiLU(), nn.Linear(8, 8))


def test_role_classifier_and_manifest():
    model = FakeCosmos()
    targets = discover_linear_targets(model)
    manifest = role_manifest(targets)
    assert manifest["unique_linear_count"] == 14
    assert manifest["unsupported"] == []
    assert manifest["role_counts"] == {
        "adaln_in": 1,
        "adaln_out": 1,
        "cross_kv": 2,
        "cross_o": 1,
        "cross_q": 1,
        "ffn_w1": 1,
        "ffn_w2": 1,
        "self_o": 1,
        "self_qkv": 3,
        "time_mlp": 2,
    }
    assert classify_linear_role("net.blocks.3.mlp.layer2")[0] == "ffn_w2"


def test_spatial_keep_one_is_exact_and_half_budget_is_physical():
    value = torch.randn(1, 3, 3, 5, 8)
    dense_spec = ActivationTileSpec("ffn_w1", 1.0, 4, spatial_tile=(2, 2))
    dense = mask_activation_tiles(value, dense_spec)
    assert dense.masked is value
    assert torch.equal(dense.masked, value)
    assert dense.active_tile_ratio == 1.0
    assert dense.padded_elements > 0

    half_spec = ActivationTileSpec("ffn_w1", 0.5, 4, spatial_tile=(2, 2))
    half = mask_activation_tiles(value, half_spec)
    assert half.active_tile_ratio == 0.5
    assert half.active_tiles * 2 == half.physical_tiles


def test_flattened_cosmos_spatial_tokens_use_spatial_tiles():
    value = torch.randn(1, 9 * 14 * 14, 8)
    spec = ActivationTileSpec("self_qkv", 0.5, 4, spatial_tile=(2, 2))
    result = mask_activation_tiles(value, spec)
    assert result.masked.shape == value.shape
    assert result.physical_tiles == 1 * 9 * 7 * 7 * 2
    assert result.active_tile_ratio == 0.5


def test_sequence_weighted_score_selects_expected_channel_tile():
    value = torch.tensor([[[4.0, 0.0, 1.0, 1.0]]])
    weight = torch.tensor([[0.01, 0.01, 10.0, 10.0]])
    spec = ActivationTileSpec(
        "cross_kv", 0.5, channel_tile=2, row_tile=1, scorer="weighted_l2"
    )
    result = mask_activation_tiles(value, spec, weight)
    assert torch.equal(result.masked, torch.tensor([[[0.0, 0.0, 1.0, 1.0]]]))


def test_controller_shares_qkv_mask_and_restores():
    model = FakeCosmos()
    original = model.blocks[0].self_attn.q_proj.forward
    controller = ActivationTileController(
        {
            "self_qkv": ActivationTileSpec(
                "self_qkv", 0.5, channel_tile=4, spatial_tile=(1, 1)
            )
        }
    )
    manifest = controller.install(model)
    assert manifest["role_counts"]["self_qkv"] == 3
    value = torch.randn(1, 2, 2, 2, 8)
    controller.begin_request()
    q = model.blocks[0].self_attn.q_proj(value)
    k = model.blocks[0].self_attn.k_proj(value)
    v = model.blocks[0].self_attn.v_proj(value)
    assert q.shape == k.shape == v.shape == value.shape
    summary = controller.request_summary()
    assert summary["forward_count"] == 3
    assert summary["active_tile_ratio"] == 0.5
    # Q/K/V share one mask, so metadata is charged once rather than three times.
    assert summary["index_bytes"] == 64
    assert summary["bitmask_bytes"] == 8
    assert summary["active_index_u16_bytes"] == 16
    controller.restore()
    assert model.blocks[0].self_attn.q_proj.forward.__func__ is original.__func__


def test_ffn_free_permutation_preserves_dense_output_and_restores():
    torch.manual_seed(3)
    model = nn.Module()
    model.mlp = FakeMLP(4, 8)
    target = discover_linear_targets(model)
    value = torch.randn(2, 4)
    dense = model.mlp(value)
    old_w1 = model.mlp.layer1.weight
    old_w2 = model.mlp.layer2.weight
    permutation = torch.tensor([5, 1, 7, 0, 3, 6, 2, 4])
    with FFNWeightPermutation(target, {"mlp.layer2": permutation}):
        candidate = model.mlp(value)
        assert torch.allclose(candidate, dense, atol=1e-6, rtol=1e-6)
    assert model.mlp.layer1.weight is old_w1
    assert model.mlp.layer2.weight is old_w2


def test_balanced_permutation_is_valid_and_deterministic():
    signature = torch.tensor(
        [
            [10.0, 0.0],
            [9.0, 0.0],
            [0.0, 8.0],
            [0.0, 7.0],
            [5.0, 5.0],
            [4.0, 4.0],
            [3.0, 1.0],
            [1.0, 3.0],
        ]
    )
    first = balanced_coactivation_permutation(signature, tile=2)
    second = balanced_coactivation_permutation(signature, tile=2)
    assert torch.equal(first, second)
    assert sorted(first.tolist()) == list(range(8))


def test_action_metrics():
    reference = np.array([[1.0, -1.0], [0.0, 1.0]], dtype=np.float32)
    same = action_metrics(reference, reference.copy())
    assert same == {
        "mae": 0.0,
        "rmse": 0.0,
        "cosine": 1.0,
        "gripper_sign_agreement": 1.0,
    }
