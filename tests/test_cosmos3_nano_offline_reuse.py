from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from qi.analysis.cosmos3_droid_offline import (
    IMAGE_KEYS,
    build_sample_manifest,
    select_balanced_episodes,
    select_frame_offset,
)
from qi.analysis.cosmos3_nano_granularity_reuse import (
    classify_cosmos3_nano_linear,
    cosmos3_nano_target_manifest,
    discover_cosmos3_nano_linear_targets,
    validate_cosmos3_nano_target_manifest,
)
from qi.analysis.cosmos_granularity_reuse import (
    DenseTraceGranularityController,
    GranularityReuseSpec,
)


class TinyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj_moe_gen = nn.Linear(4, 4, bias=False)
        self.k_proj_moe_gen = nn.Linear(4, 2, bias=False)
        self.v_proj_moe_gen = nn.Linear(4, 2, bias=False)
        self.o_proj_moe_gen = nn.Linear(4, 4, bias=False)


class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(4, 8, bias=False)
        self.up_proj = nn.Linear(4, 8, bias=False)
        self.down_proj = nn.Linear(8, 4, bias=False)


class TinyNanoLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = TinyAttention()
        self.mlp_moe_gen = TinyMLP()


class TinyNano(nn.Module):
    def __init__(self, layers: int = 36):
        super().__init__()
        self.net = nn.Module()
        self.net.language_model = nn.Module()
        self.net.language_model.model = nn.Module()
        self.net.language_model.model.layers = nn.ModuleList(
            [TinyNanoLayer() for _ in range(layers)]
        )


def _episode(index: int, inst: str, *, length: int = 100) -> dict:
    row = {
        "episode_index": index,
        "episode_id": f"{inst}/success/episode-{index}",
        "tasks": [f"task {index} | alternate {index}"],
        "length": length,
        "data/chunk_index": 0,
        "data/file_index": index // 10,
    }
    for offset, key in enumerate(IMAGE_KEYS):
        row[f"videos/{key}/chunk_index"] = 0
        row[f"videos/{key}/file_index"] = offset * 100 + index // 5
        row[f"videos/{key}/from_timestamp"] = float(index * 10)
        row[f"videos/{key}/to_timestamp"] = float(index * 10 + length / 15)
    return row


def test_nano_target_discovery_and_manifest():
    model = TinyNano()
    targets = discover_cosmos3_nano_linear_targets(model)
    manifest = cosmos3_nano_target_manifest(model, targets)
    validate_cosmos3_nano_target_manifest(manifest)
    assert len(targets) == 252
    assert manifest["target_shared_group_count"] == 144
    qkv = [target for target in targets if target.role == "gen_self_qkv"]
    assert len({target.shared_group for target in qkv}) == 36


def test_nano_classifier_accepts_compiled_orig_mod_name():
    assert classify_cosmos3_nano_linear(
        "net.language_model.model.layers.7._orig_mod.self_attn.q_proj_moe_gen"
    ) == ("gen_self_qkv", "nano.layers.7.self_qkv")
    assert (
        classify_cosmos3_nano_linear(
            "net.language_model.model.layers.7._orig_mod.mlp.gate_proj"
        )
        is None
    )


def test_balanced_selection_and_manifest_are_deterministic():
    episodes = [
        *[_episode(index, "A") for index in range(20)],
        *[_episode(100 + index, "B") for index in range(20)],
    ]
    selected = select_balanced_episodes(episodes, count=10, seed=42)
    again = select_balanced_episodes(episodes, count=10, seed=42)
    assert [row["episode_index"] for row in selected] == [
        row["episode_index"] for row in again
    ]
    assert {row["episode_id"].split("/")[0] for row in selected} == {"A", "B"}
    manifest = build_sample_manifest(selected, seed=42)
    assert manifest["sample_count"] == 10
    assert manifest["institution_counts"] == {"A": 5, "B": 5}
    assert all(0 <= select_frame_offset(row) <= row["length"] - 32 for row in selected)


class TinyReuseStack(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 4, bias=False) for _ in range(4)])


def _targets(model: TinyReuseStack):
    from qi.analysis.cosmos_activation_tiles import LinearTarget

    return [
        LinearTarget(
            name=f"layers.{index}",
            role="role",
            module=module,
            shared_group=None,
        )
        for index, module in enumerate(model.layers)
    ]


def _trace(model, controller, values):
    controller.begin_trace()
    outputs = []
    for step_values in values:
        outputs.extend(layer(value) for layer, value in zip(model.layers, step_values))
    return outputs


@pytest.mark.parametrize("granularity", ["linear_call", "token", "tile", "element"])
def test_multi_budget_trace_matches_independent_plans(granularity: str):
    torch.manual_seed(123)
    base = TinyReuseStack()
    values = [
        [torch.randn(3, 4) for _ in base.layers]
        for _ in range(4)
    ]
    specs = tuple(
        GranularityReuseSpec(
            granularity,
            post_warmup_reuse_ratio=ratio,
            row_tile=2,
            channel_tile=2,
            denoising_steps=4,
        )
        for ratio in (0.5, 0.75, 0.9, 0.95)
    )
    multi_model = copy.deepcopy(base)
    multi = DenseTraceGranularityController(specs[0], trace_specs=specs)
    multi.install_targets(_targets(multi_model))
    _trace(multi_model, multi, values)
    multi_plans = multi.finalize_traces()
    multi.restore()

    for spec, multi_plan in zip(specs, multi_plans):
        model = copy.deepcopy(base)
        controller = DenseTraceGranularityController(spec)
        controller.install_targets(_targets(model))
        _trace(model, controller, values)
        plan = controller.finalize_trace()
        assert plan.planned_logical_flops == multi_plan.planned_logical_flops
        assert plan.planned_physical_flops == multi_plan.planned_physical_flops
        for key, mask in plan.masks.items():
            other = multi_plan.masks[key]
            torch.testing.assert_close(mask.unpack("cpu"), other.unpack("cpu"))
        controller.restore()


def test_cfg_calls_keep_guidance_lanes_separate():
    torch.manual_seed(7)
    model = TinyReuseStack()
    spec = GranularityReuseSpec(
        "token",
        post_warmup_reuse_ratio=0.5,
        denoising_steps=4,
        calls_per_denoising_step=2,
    )
    controller = DenseTraceGranularityController(spec)
    controller.install_targets(_targets(model))
    values = []
    for denoise_step in range(4):
        for lane in range(2):
            values.append(
                [
                    torch.full((3, 4), 100.0 * lane + denoise_step + layer)
                    for layer in range(4)
                ]
            )
    _trace(model, controller, values)
    plan = controller.finalize_trace()
    assert len(plan.masks) == 4 * 6
    controller.begin_replay(plan)
    for call_values in values:
        for layer, value in zip(model.layers, call_values):
            layer(value)
    rows = controller.replay_rows()
    assert [row["denoise_step"] for row in rows[:8]] == [0] * 8
    assert {row["guidance_lane"] for row in rows} == {0, 1}
    assert sum(row["denoise_step"] == 0 for row in rows) == 8
    controller.restore()
