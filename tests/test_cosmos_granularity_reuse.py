from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from qi.analysis.cosmos_granularity_reuse import (
    DenseTraceGranularityController,
    GranularityReuseSpec,
    PackedMask,
    expand_packed_mask,
    post_warmup_refresh_ratio,
    post_warmup_scheduled_keep_count,
    scheduled_keep_count,
)


class TinyMLPBlock(nn.Module):
    def __init__(self, width: int = 4):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.layer1 = nn.Linear(width, width, bias=True)


class TinyStack(nn.Module):
    def __init__(self, blocks: int = 4, width: int = 4):
        super().__init__()
        self.blocks = nn.ModuleList([TinyMLPBlock(width) for _ in range(blocks)])


class TinyQKVBlock(nn.Module):
    def __init__(self, width: int = 4):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(width, width, bias=False)
        self.self_attn.k_proj = nn.Linear(width, width, bias=False)
        self.self_attn.v_proj = nn.Linear(width, width, bias=False)


class TinyQKV(nn.Module):
    def __init__(self, width: int = 4):
        super().__init__()
        self.blocks = nn.ModuleList([TinyQKVBlock(width)])


def _run_stack(model: TinyStack, values: list[list[torch.Tensor]]) -> list[torch.Tensor]:
    outputs = []
    for step_values in values:
        for block, value in zip(model.blocks, step_values):
            outputs.append(block.mlp.layer1(value))
    return outputs


def test_full_request_budget_conversion_and_schedule():
    assert post_warmup_refresh_ratio(0.5) == pytest.approx(0.375)
    assert post_warmup_refresh_ratio(0.75) == pytest.approx(0.6875)
    assert [scheduled_keep_count(28, 0.5, step) for step in range(5)] == [
        28,
        11,
        11,
        10,
        10,
    ]
    assert [scheduled_keep_count(28, 0.75, step) for step in range(5)] == [
        28,
        20,
        19,
        19,
        19,
    ]
    assert sum(scheduled_keep_count(28, 0.5, step) for step in range(5)) == 70
    assert sum(scheduled_keep_count(28, 0.75, step) for step in range(5)) == 105


def test_budget_rejects_less_than_dense_warmup():
    with pytest.raises(ValueError, match="total_compute_ratio"):
        post_warmup_refresh_ratio(0.1)


def test_post_warmup_reuse_budget_is_fixed_in_each_later_step():
    assert [
        post_warmup_scheduled_keep_count(28, 0.5, step)
        for step in range(5)
    ] == [28, 14, 14, 14, 14]
    assert [
        post_warmup_scheduled_keep_count(28, 0.75, step)
        for step in range(5)
    ] == [28, 7, 7, 7, 7]
    reuse_50 = GranularityReuseSpec(
        "element", post_warmup_reuse_ratio=0.5
    )
    reuse_75 = GranularityReuseSpec(
        "element", post_warmup_reuse_ratio=0.75
    )
    assert reuse_50.target_full_request_compute_ratio == pytest.approx(0.6)
    assert reuse_75.target_full_request_compute_ratio == pytest.approx(0.4)
    assert reuse_50.target_post_warmup_refresh_ratio == pytest.approx(0.5)
    assert reuse_75.target_post_warmup_refresh_ratio == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("reuse_ratio", "refresh_count", "full_compute_ratio"),
    [(0.85, 15, 0.32), (0.9, 10, 0.28), (0.95, 5, 0.24)],
)
def test_aggressive_post_warmup_reuse_schedule(
    reuse_ratio: float,
    refresh_count: int,
    full_compute_ratio: float,
):
    assert [
        post_warmup_scheduled_keep_count(100, reuse_ratio, step)
        for step in range(5)
    ] == [100, refresh_count, refresh_count, refresh_count, refresh_count]
    spec = GranularityReuseSpec(
        "element", post_warmup_reuse_ratio=reuse_ratio
    )
    assert spec.target_full_request_compute_ratio == pytest.approx(
        full_compute_ratio
    )


def test_aggressive_linear_call_schedule_uses_nearest_representable_count():
    assert [
        post_warmup_scheduled_keep_count(28, 0.85, step)
        for step in range(5)
    ] == [28, 4, 4, 4, 4]
    assert [
        post_warmup_scheduled_keep_count(28, 0.9, step)
        for step in range(5)
    ] == [28, 3, 3, 3, 3]
    assert [
        post_warmup_scheduled_keep_count(28, 0.95, step)
        for step in range(5)
    ] == [28, 1, 1, 1, 1]


def test_budget_requires_exactly_one_explicit_semantics():
    with pytest.raises(ValueError, match="exactly one"):
        GranularityReuseSpec("element").validate()
    with pytest.raises(ValueError, match="exactly one"):
        GranularityReuseSpec(
            "element",
            total_compute_ratio=0.5,
            post_warmup_reuse_ratio=0.5,
        ).validate()


def test_packed_mask_roundtrip_and_expansion():
    mask = torch.tensor([[True, False], [False, True]])
    packed = PackedMask.from_bool(mask)
    assert torch.equal(packed.unpack("cpu"), mask)
    expanded = expand_packed_mask(
        packed,
        "tile",
        rows=3,
        width=3,
        row_tile=2,
        channel_tile=2,
        device="cpu",
    )
    assert torch.equal(
        expanded,
        torch.tensor(
            [
                [True, True, False],
                [True, True, False],
                [False, False, True],
            ]
        ),
    )


@pytest.mark.parametrize("granularity", ["linear_call", "token", "tile", "element"])
def test_100_percent_replay_matches_dense(granularity: str):
    torch.manual_seed(12)
    dense = TinyStack()
    replay = copy.deepcopy(dense)
    values = [
        [torch.randn(3, 4) for _ in replay.blocks]
        for _step in range(5)
    ]
    expected = _run_stack(dense, values)
    controller = DenseTraceGranularityController(
        GranularityReuseSpec(
            granularity=granularity,
            total_compute_ratio=1.0,
            row_tile=2,
            channel_tile=2,
        )
    )
    manifest = controller.install(replay)
    assert manifest["target_shared_group_count"] == 4
    controller.begin_trace()
    _run_stack(replay, values)
    plan = controller.finalize_trace()
    assert plan.planned_compute_ratio == pytest.approx(1.0)
    controller.begin_replay(plan)
    actual = _run_stack(replay, values)
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-6)
    assert controller.replay_summary()["actual_logical_compute_ratio"] == pytest.approx(1.0)
    controller.restore()


def test_element_plan_refreshes_largest_weighted_delta():
    model = TinyStack(blocks=1, width=4)
    layer = model.blocks[0].mlp.layer1
    with torch.no_grad():
        layer.weight.fill_(1.0)
    values = []
    for step in range(5):
        value = torch.zeros(2, 4)
        if step:
            value[0, 0] = 10.0 * step
            value[1, 3] = 1.0 * step
        values.append([value])
    controller = DenseTraceGranularityController(
        GranularityReuseSpec("element", 0.5, row_tile=2, channel_tile=2)
    )
    controller.install(model)
    controller.begin_trace()
    _run_stack(model, values)
    plan = controller.finalize_trace()
    group = next(iter(controller._group_targets))
    first = plan.masks[(group, 1)].unpack("cpu")
    assert first[0, 0]
    assert first[1, 3]
    assert first.sum().item() == scheduled_keep_count(8, 0.5, 1)
    controller.restore()


@pytest.mark.parametrize(
    ("reuse_ratio", "full_compute_ratio"),
    [(0.5, 0.6), (0.75, 0.4)],
)
def test_post_warmup_reuse_plan_and_replay_accounting(
    reuse_ratio: float,
    full_compute_ratio: float,
):
    model = TinyStack(blocks=1, width=4)
    values = [
        [torch.randn(2, 4)]
        for _step in range(5)
    ]
    controller = DenseTraceGranularityController(
        GranularityReuseSpec(
            "element",
            post_warmup_reuse_ratio=reuse_ratio,
            row_tile=2,
            channel_tile=2,
        )
    )
    controller.install(model)
    controller.begin_trace()
    _run_stack(model, values)
    plan = controller.finalize_trace()
    assert plan.planned_compute_ratio == pytest.approx(full_compute_ratio)
    controller.begin_replay(plan)
    _run_stack(model, values)
    summary = controller.replay_summary()
    assert summary["actual_logical_compute_ratio"] == pytest.approx(
        full_compute_ratio
    )
    assert summary["actual_post_warmup_logical_reuse_ratio"] == pytest.approx(
        reuse_ratio
    )
    controller.restore()


def test_tile_budget_uses_effective_edge_costs():
    torch.manual_seed(15)
    model = TinyStack(blocks=4, width=3)
    values = [
        [torch.randn(3, 3) for _block in model.blocks]
        for _step in range(5)
    ]
    controller = DenseTraceGranularityController(
        GranularityReuseSpec(
            "tile",
            0.5,
            row_tile=2,
            channel_tile=2,
        )
    )
    controller.install(model)
    controller.begin_trace()
    _run_stack(model, values)
    plan = controller.finalize_trace()
    assert abs(plan.planned_compute_ratio - 0.5) <= 0.006
    assert all(mask.device_mask is not None for mask in plan.masks.values())
    assert all(mask.packed.size == 0 for mask in plan.masks.values())
    controller.restore()


def test_linear_call_budget_selects_high_delta_blocks():
    model = TinyStack(blocks=4, width=2)
    with torch.no_grad():
        for block in model.blocks:
            block.mlp.layer1.weight.fill_(1.0)
    values = []
    for step in range(5):
        values.append(
            [torch.full((1, 2), float(step * scale)) for scale in (1, 2, 3, 4)]
        )
    controller = DenseTraceGranularityController(
        GranularityReuseSpec("linear_call", 0.5)
    )
    controller.install(model)
    controller.begin_trace()
    _run_stack(model, values)
    plan = controller.finalize_trace()
    selected_step1 = sorted(
        group
        for (group, step), mask in plan.masks.items()
        if step == 1 and mask.selected_units
    )
    assert len(selected_step1) == 2
    assert selected_step1[0].startswith("blocks.2")
    assert selected_step1[1].startswith("blocks.3")
    assert plan.planned_compute_ratio == pytest.approx(0.5)
    controller.restore()


def test_qkv_uses_one_shared_mask_and_delta():
    torch.manual_seed(13)
    model = TinyQKV(width=4)
    attention = model.blocks[0].self_attn
    values = [torch.randn(2, 4) for _ in range(5)]
    controller = DenseTraceGranularityController(
        GranularityReuseSpec("token", 0.75)
    )
    manifest = controller.install(model)
    assert manifest["unique_linear_count"] == 3
    assert manifest["target_shared_group_count"] == 1
    controller.begin_trace()
    for value in values:
        attention.q_proj(value)
        attention.k_proj(value)
        attention.v_proj(value)
    plan = controller.finalize_trace()
    assert len(plan.masks) == 4
    controller.begin_replay(plan)
    for value in values:
        attention.q_proj(value)
        attention.k_proj(value)
        attention.v_proj(value)
    rows = controller.replay_rows()
    assert len(rows) == 5
    assert all(row["role"] == "self_qkv" for row in rows)
    controller.restore()


def test_replay_bias_is_only_in_cached_output():
    torch.manual_seed(14)
    model = TinyStack(blocks=1, width=2)
    layer = model.blocks[0].mlp.layer1
    values = [[torch.zeros(1, 2)] for _ in range(5)]
    values[1][0] = torch.tensor([[10.0, 1.0]])
    controller = DenseTraceGranularityController(
        GranularityReuseSpec("element", 0.5)
    )
    controller.install(model)
    controller.begin_trace()
    _run_stack(model, values)
    plan = controller.finalize_trace()
    controller.begin_replay(plan)
    first = layer(values[0][0])
    second = layer(values[1][0])
    group = next(iter(controller._group_targets))
    mask = expand_packed_mask(
        plan.masks[(group, 1)],
        "element",
        rows=1,
        width=2,
        row_tile=128,
        channel_tile=128,
        device="cpu",
    )
    expected = first + F.linear(values[1][0] * mask, layer.weight, bias=None)
    torch.testing.assert_close(second, expected)
    controller.restore()
