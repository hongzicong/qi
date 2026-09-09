from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from qi.analysis.cosmos_activation_tiles import discover_linear_targets
from qi.analysis.cosmos_temporal_reuse import (
    TemporalActivationReuseController,
    TemporalChannelSignatureCollector,
    TemporalReuseSpec,
    apply_input_permutation,
    cochange_permutation,
    five_step_arithmetic_ceiling,
    grouped_permutations,
    permute_weight_columns,
    refresh_temporal_tiles,
    refresh_temporal_tiles_static,
    stability_permutation,
)
from scripts.analyze_cosmos_temporal_reuse import build_module_specs
from scripts.derive_cosmos_temporal_reuse_policy import choose_groups


class TinyAttention(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.q_proj = nn.Linear(width, width, bias=True)
        self.k_proj = nn.Linear(width, width, bias=True)
        self.v_proj = nn.Linear(width, width, bias=True)
        self.output_proj = nn.Linear(width, width, bias=True)


class TinyBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.self_attn = TinyAttention(width)
        self.cross_attn = TinyAttention(width)
        self.mlp = nn.Module()
        self.mlp.layer1 = nn.Linear(width, 2 * width, bias=True)
        self.mlp.layer2 = nn.Linear(2 * width, width, bias=True)


class TinyModel(nn.Module):
    def __init__(self, width: int = 8):
        super().__init__()
        self.blocks = nn.ModuleList([TinyBlock(width)])


def spec(
    role: str,
    reuse: float,
    *,
    row: int = 2,
    channel: int = 2,
    scorer: str = "delta_l2",
    mode: str = "delta",
    steps: tuple[float, ...] = (),
) -> TemporalReuseSpec:
    return TemporalReuseSpec(
        role=role,
        reuse_ratio=reuse,
        row_tile=row,
        channel_tile=channel,
        scorer=scorer,
        mode=mode,
        step_reuse_ratios=steps,
    )


def test_refresh_temporal_tiles_full_refresh_is_current():
    cached = torch.zeros(3, 5)
    current = torch.arange(15, dtype=torch.float32).reshape(3, 5)
    result = refresh_temporal_tiles(current, cached, spec("ffn_w1", 0.0))
    assert torch.equal(result.approximation, current)
    assert torch.equal(result.refreshed_delta, current)
    assert result.actual_reuse_ratio == 0.0
    assert result.delta_l2_coverage == 1.0
    assert result.padded_elements == 9


def test_refresh_temporal_tiles_full_reuse_keeps_cache():
    cached = torch.randn(4, 8)
    current = torch.randn(4, 8)
    result = refresh_temporal_tiles(current, cached, spec("ffn_w1", 1.0))
    assert torch.equal(result.approximation, cached)
    assert torch.count_nonzero(result.refreshed_delta) == 0
    assert result.actual_reuse_ratio == 1.0
    assert result.refreshed_tiles == 0


def test_refresh_temporal_tiles_selects_largest_delta_block():
    cached = torch.zeros(2, 4)
    current = torch.tensor([[1.0, 1.0, 9.0, 9.0], [1.0, 1.0, 9.0, 9.0]])
    result = refresh_temporal_tiles(
        current,
        cached,
        spec("ffn_w1", 0.5, row=2, channel=2),
    )
    assert torch.equal(
        result.approximation,
        torch.tensor([[0.0, 0.0, 9.0, 9.0], [0.0, 0.0, 9.0, 9.0]]),
    )
    assert result.actual_reuse_ratio == 0.5
    assert result.delta_l2_coverage > 0.98


def test_static_tile_order_reuses_calibration_selected_block():
    cached = torch.zeros(2, 4)
    current = torch.tensor([[9.0, 9.0, 1.0, 1.0], [9.0, 9.0, 1.0, 1.0]])
    result = refresh_temporal_tiles_static(
        current,
        cached,
        spec("ffn_w1", 0.5, row=2, channel=2),
        stable_order=torch.tensor([[0, 1]]),
    )
    assert torch.equal(
        result.approximation,
        torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]]),
    )
    assert result.actual_reuse_ratio == 0.5


def test_static_tile_order_rejects_non_permutation():
    with pytest.raises(ValueError, match="permutation"):
        refresh_temporal_tiles_static(
            torch.ones(2, 4),
            torch.zeros(2, 4),
            spec("ffn_w1", 0.5, row=2, channel=2),
            stable_order=torch.tensor([[0, 0]]),
        )


def test_weighted_refresh_requires_weight():
    with pytest.raises(ValueError, match="requires"):
        refresh_temporal_tiles(
            torch.ones(2, 4),
            torch.zeros(2, 4),
            spec("ffn_w1", 0.5, scorer="weighted_delta_l2"),
        )


def test_permutation_preserves_linear_algebra():
    torch.manual_seed(3)
    value = torch.randn(5, 8)
    weight = torch.randn(6, 8)
    bias = torch.randn(6)
    permutation = torch.tensor([7, 2, 5, 1, 6, 0, 4, 3])
    expected = F.linear(value, weight, bias)
    actual = F.linear(
        apply_input_permutation(value, permutation),
        permute_weight_columns(weight, permutation),
        bias,
    )
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_temporal_controller_delta_matches_reference_and_bias_once():
    torch.manual_seed(4)
    model = TinyModel(width=4)
    layer = model.blocks[0].mlp.layer1
    controller = TemporalActivationReuseController(
        role_specs={"ffn_w1": spec("ffn_w1", 0.5, row=2, channel=2)}
    )
    controller.install(model)
    controller.begin_request()
    x0 = torch.randn(2, 4)
    x1 = torch.randn(2, 4)
    weight = layer.weight.detach().clone()
    bias = layer.bias.detach().clone()
    y0 = layer(x0)
    tile = refresh_temporal_tiles(
        x1,
        x0,
        spec("ffn_w1", 0.5, row=2, channel=2),
        reuse_ratio=0.5,
    )
    expected = y0 + F.linear(tile.refreshed_delta, weight, bias=None)
    actual = layer(x1)
    torch.testing.assert_close(actual, expected)
    rows = controller.request_rows()
    assert [row["mode"] for row in rows] == ["dense_warmup", "delta_reuse"]
    assert rows[-1]["actual_reuse_ratio"] == 0.5
    controller.restore()


def test_reuse_zero_uses_exact_dense_fast_path():
    torch.manual_seed(5)
    model = TinyModel(width=4)
    layer = model.blocks[0].mlp.layer1
    controller = TemporalActivationReuseController(
        role_specs={"ffn_w1": spec("ffn_w1", 0.0)}
    )
    controller.install(model)
    controller.begin_request()
    for _ in range(3):
        value = torch.randn(2, 4)
        expected = F.linear(value, layer.weight, layer.bias)
        actual = layer(value)
        assert torch.equal(actual, expected)
    assert [row["mode"] for row in controller.request_rows()] == [
        "dense_warmup",
        "dense_refresh",
        "dense_refresh",
    ]
    controller.restore()


def test_step_specific_reuse_ratios():
    policy = spec("ffn_w1", 0.0, steps=(0.25, 0.5, 0.75, 1.0))
    assert [policy.ratio_for_step(step) for step in range(6)] == [
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
        1.0,
    ]


def test_module_policy_builds_independent_layer_specs():
    model = TinyModel(width=4)
    targets = discover_linear_targets(model)
    target = next(item for item in targets if item.role == "ffn_w1")
    payload = {
        "module_reuse_ratios": {target.name: 0.5},
        "row_tile": 128,
        "channel_tile": 128,
        "scorer": "weighted_delta_l2",
        "step_reuse_ratios": [],
    }
    specs = build_module_specs(payload, targets, TemporalReuseSpec)
    assert list(specs) == [target.name]
    assert specs[target.name].reuse_ratio == 0.5
    assert specs[target.name].role == "ffn_w1"


def test_adaptive_policy_selection_stops_at_requested_saved_work():
    groups = [
        {"group": "a", "logical_flops": 100.0, "saved_flops": 50.0},
        {"group": "b", "logical_flops": 100.0, "saved_flops": 50.0},
        {"group": "c", "logical_flops": 100.0, "saved_flops": 50.0},
    ]
    chosen = choose_groups(groups, target_average_reuse=0.25)
    assert [group["group"] for group in chosen] == ["a", "b"]


def test_exact_context_cache_hits_same_tensor_and_misses_new_pointer():
    torch.manual_seed(6)
    model = TinyModel(width=4)
    layer = model.blocks[0].cross_attn.k_proj
    controller = TemporalActivationReuseController(
        role_specs={
            "cross_kv": spec("cross_kv", 1.0, mode="exact"),
        }
    )
    controller.install(model)
    controller.begin_request()
    context = torch.randn(3, 4)
    first = layer(context)
    second = layer(context)
    third = layer(context.clone())
    assert torch.equal(first, second)
    torch.testing.assert_close(first, third)
    assert [row["mode"] for row in controller.request_rows()] == [
        "exact_cache_warmup",
        "exact_cache_hit",
        "exact_cache_miss",
    ]
    controller.restore()


def test_exact_context_cache_accepts_inference_tensor():
    model = TinyModel(width=4)
    layer = model.blocks[0].cross_attn.k_proj
    controller = TemporalActivationReuseController(
        role_specs={"cross_kv": spec("cross_kv", 1.0, mode="exact")}
    )
    controller.install(model)
    controller.begin_request()
    with torch.inference_mode():
        context = torch.randn(3, 4)
        first = layer(context)
        second = layer(context)
    assert torch.equal(first, second)
    assert [row["mode"] for row in controller.request_rows()] == [
        "exact_cache_warmup",
        "exact_cache_hit",
    ]
    controller.restore()


def test_request_boundary_invalidates_exact_cache():
    model = TinyModel(width=4)
    layer = model.blocks[0].cross_attn.v_proj
    controller = TemporalActivationReuseController(
        role_specs={"cross_kv": spec("cross_kv", 1.0, mode="exact")}
    )
    controller.install(model)
    value = torch.randn(3, 4)
    controller.begin_request()
    layer(value)
    layer(value)
    assert controller.request_summary()["by_role"]["cross_kv"]["exact_cache_hits"] == 1
    controller.begin_request()
    layer(value)
    assert controller.request_rows()[0]["mode"] == "exact_cache_warmup"
    controller.restore()


def test_qkv_fixed_reorder_shares_one_online_gather_per_step():
    torch.manual_seed(7)
    model = TinyModel(width=8)
    attention = model.blocks[0].self_attn
    value = torch.randn(2, 8)
    expected = [
        attention.q_proj(value),
        attention.k_proj(value),
        attention.v_proj(value),
    ]
    targets = discover_linear_targets(model)
    group = next(
        target.shared_group
        for target in targets
        if target.name.endswith("self_attn.q_proj")
    )
    permutation = torch.arange(7, -1, -1)
    controller = TemporalActivationReuseController(
        role_specs={
            "self_qkv": spec("self_qkv", 0.0, mode="dense"),
        },
        permutations={group: permutation},
    )
    controller.install(model)
    controller.begin_request()
    actual = [
        attention.q_proj(value),
        attention.k_proj(value),
        attention.v_proj(value),
    ]
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-6)
    summary = controller.request_summary()
    expected_gather_traffic = 2 * value.numel() * value.element_size()
    assert summary["gather_bytes"] == expected_gather_traffic
    assert sum(row["shared_gather_reuse"] for row in controller.request_rows()) == 2
    controller.restore()


def test_qkv_delta_shares_refresh_mask():
    model = TinyModel(width=8)
    attention = model.blocks[0].self_attn
    controller = TemporalActivationReuseController(
        role_specs={
            "self_qkv": spec("self_qkv", 0.5, row=2, channel=2),
        }
    )
    controller.install(model)
    controller.begin_request()
    for value in (torch.randn(2, 8), torch.randn(2, 8)):
        attention.q_proj(value)
        attention.k_proj(value)
        attention.v_proj(value)
    delta_rows = [row for row in controller.request_rows() if row["mode"] == "delta_reuse"]
    assert len(delta_rows) == 3
    assert sum(row["shared_mask_reuse"] for row in delta_rows) == 2
    assert sum(row["bitmask_bytes"] for row in delta_rows) == delta_rows[0]["bitmask_bytes"]
    controller.restore()


def test_controller_restores_original_weights_and_forward():
    model = TinyModel(width=4)
    layer = model.blocks[0].self_attn.q_proj
    old_weight = layer.weight
    old_forward = layer.forward
    targets = discover_linear_targets(model)
    group = next(
        target.shared_group
        for target in targets
        if target.name.endswith("self_attn.q_proj")
    )
    controller = TemporalActivationReuseController(
        role_specs={"self_qkv": spec("self_qkv", 0.0, mode="dense")},
        permutations={group: torch.arange(3, -1, -1)},
    )
    controller.install(model)
    assert layer.weight is not old_weight
    controller.restore()
    assert layer.weight is old_weight
    assert layer.forward == old_forward


def test_signature_permutations_are_complete_and_grouped():
    torch.manual_seed(8)
    model = TinyModel(width=4)
    targets = discover_linear_targets(model)
    roles = {"self_qkv"}
    collector = TemporalChannelSignatureCollector(targets, roles)
    collector.install()
    collector.begin_request()
    attention = model.blocks[0].self_attn
    for scale in (1.0, 1.2, 1.8):
        value = scale * torch.randn(2, 4)
        attention.q_proj(value)
        attention.k_proj(value)
        attention.v_proj(value)
    signatures = collector.finalize()
    collector.remove()
    permutations = grouped_permutations(targets, signatures, "stability")
    group = next(iter(permutations))
    assert torch.equal(torch.sort(permutations[group]).values, torch.arange(4))
    assert len(signatures) == 3


def test_stability_and_cochange_permutations():
    signature = torch.tensor(
        [
            [0.1, 0.1],
            [5.0, 0.0],
            [0.0, 4.0],
            [1.0, 1.0],
        ]
    )
    stable = stability_permutation(signature)
    assert stable[0].item() == 0
    cochange = cochange_permutation(signature)
    assert torch.equal(torch.sort(cochange).values, torch.arange(4))


def test_five_step_arithmetic_ceiling():
    result = five_step_arithmetic_ceiling(
        {"ffn_w1": 20.0, "self_qkv": 10.0},
        total_request_flops=100.0,
        role_reuse_ratios={"ffn_w1": 0.5, "self_qkv": 1.0},
    )
    assert result["warmup_factor"] == 0.8
    assert math.isclose(result["saved_flops"], 16.0)
    assert math.isclose(result["request_arithmetic_ceiling_pct"], 16.0)
