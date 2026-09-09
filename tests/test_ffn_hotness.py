from __future__ import annotations

import numpy as np
import torch

from qi.analysis.ffn_hotness import (
    DynamicFFNOracleController,
    DynamicFFNHotColdController,
    DynamicFFNOracleObserver,
    FFNHotnessObserver,
    FFNInterventionController,
    FFNRelativeErrorObserver,
    binarize_gripper,
    gini_coefficient,
    jaccard_index,
    lorenz_curve,
)
from qi.models.wan22.wan_video_dit import DiTBlock
from qi.analysis.whole_ffn_sparsity import (
    WholeFFNOracleController,
    WholeFFNRouter,
    WholeFFNRouterController,
    WholeFFNSelectionConfig,
    execute_selected_full_ffn,
    residual_drop_greedy_block_masks,
)
from qi.analysis.dynamic_ffn_v2 import (
    SIGNATURE_SCHEMA,
    build_block_artifact,
)
from qi.analysis.ffn_granularity import (
    GranularityFrontierConfig,
    GranularityFrontierObserver,
)


def _block() -> DiTBlock:
    torch.manual_seed(7)
    return DiTBlock(
        hidden_dim=4,
        attn_head_dim=2,
        num_heads=2,
        ffn_dim=8,
        eps=1e-6,
    ).eval()


def test_distribution_metrics() -> None:
    population, cumulative = lorenz_curve(np.ones(4))
    np.testing.assert_allclose(population, cumulative)
    assert abs(gini_coefficient(np.ones(4))) < 1e-12
    assert gini_coefficient(np.array([0.0, 0.0, 0.0, 1.0])) == 0.75
    assert jaccard_index({1, 2}, {2, 3}) == 1 / 3
    assert jaccard_index(set(), set()) == 1.0


def test_observer_preserves_full_ffn_and_records_stats() -> None:
    block = _block()
    x = torch.randn(1, 3, 4)
    gate = torch.ones(1, 4)
    expected = block.ffn(x)
    original_keys = set(block.state_dict())

    observer = FFNHotnessObserver((0.25, 0.5))
    block.set_ffn_observer(observer, expert_name="action", layer_idx=0)
    observer.begin_query(query_id="q0", task="toy")
    actual = block.run_ffn(x, gate)
    observer.end_query()

    torch.testing.assert_close(actual, expected)
    assert set(block.state_dict()) == original_keys
    payload = observer.export()
    assert payload["layers"]["action.00"]["event_count"] == 3
    assert payload["layers"]["action.00"]["call_count"] == 1
    assert len(payload["queries"]) == 1


def test_hot_only_100_percent_and_exact_residual_match_full_output() -> None:
    block = _block()
    x = torch.randn(1, 3, 4)
    gate = torch.ones(1, 4)
    expected = block.ffn(x)
    ranking = {("action", 0): torch.arange(8)}

    for mode in ("hot_only", "hot_plus_exact_cold"):
        controller = FFNInterventionController(
            ranking,
            ratio=1.0,
            mode=mode,
            target_experts=("action",),
        )
        block.set_ffn_observer(controller, expert_name="action", layer_idx=0)
        actual = block.run_ffn(x, gate)
        torch.testing.assert_close(actual, expected)


def test_hot_plus_exact_cold_reconstructs_for_partial_set() -> None:
    block = _block()
    x = torch.randn(1, 3, 4)
    gate = torch.ones(1, 4)
    expected = block.ffn(x)
    controller = FFNInterventionController(
        {("action", 0): torch.tensor([7, 3, 1, 0, 2, 4, 5, 6])},
        ratio=0.25,
        mode="hot_plus_exact_cold",
        target_experts=("action",),
    )
    block.set_ffn_observer(controller, expert_name="action", layer_idx=0)
    actual = block.run_ffn(x, gate)
    torch.testing.assert_close(actual, expected)


def test_relative_error_observer_scans_all_ratios() -> None:
    block = _block()
    x = torch.randn(1, 3, 4)
    gate = torch.ones(1, 4)
    expected = block.ffn(x)
    observer = FFNRelativeErrorObserver(
        {"weight_norm": {("action", 0): torch.arange(8)}},
        action_token_positions=(0, 1, 2),
    )
    block.set_ffn_observer(observer, expert_name="action", layer_idx=0)
    actual = block.run_ffn(x, gate)

    torch.testing.assert_close(actual, expected)
    rows = observer.summary_rows()
    assert len(rows) == 1
    assert rows[0]["samples"] == 3
    assert 1 <= rows[0]["required_5pct_median"] <= 100
    assert rows[0]["mean_error_p040"] >= 0.0


def _oracle_inputs() -> tuple[torch.Tensor, torch.nn.Linear, torch.Tensor]:
    activation = torch.tensor(
        [[[10.0, 9.0, 1.0, 0.0], [0.0, 1.0, 9.0, 10.0]]]
    )
    output = torch.nn.Linear(4, 2, bias=True)
    with torch.no_grad():
        output.weight.fill_(1.0)
        output.bias.copy_(torch.tensor([0.25, -0.5]))
    gate = torch.ones(1, 2)
    return activation, output, gate


def test_dynamic_controller_uses_fixed_count_with_token_varying_identity() -> None:
    activation, output, gate = _oracle_inputs()
    controller = DynamicFFNOracleController(
        method="contribution",
        ratio=0.5,
        target_experts=("action",),
    )
    controller.begin_query("q0")
    actual = controller.process_ffn(
        expert_name="action",
        layer_idx=0,
        ffn_input=torch.zeros(1, 2, 2),
        activation=activation,
        output_linear=output,
        gate_mlp=gate,
    )
    mask = controller.last_masks[("action", 0)]
    assert mask.sum(dim=1).tolist() == [2, 2]
    assert not torch.equal(mask[0], mask[1])
    expected = output(activation * mask.unsqueeze(0))
    torch.testing.assert_close(actual, expected)


def test_dynamic_controller_supports_fixed_per_layer_ratios() -> None:
    activation, output, gate = _oracle_inputs()
    controller = DynamicFFNOracleController(
        method="activation",
        ratio={("action", 0): 0.25, ("action", 1): 0.75},
        target_experts=("action",),
    )
    controller.begin_query("q0")
    for layer_idx in (0, 1):
        controller.process_ffn(
            expert_name="action",
            layer_idx=layer_idx,
            ffn_input=torch.zeros(1, 2, 2),
            activation=activation,
            output_linear=output,
            gate_mlp=gate,
        )
    assert controller.last_masks[("action", 0)].sum(dim=1).tolist() == [1, 1]
    assert controller.last_masks[("action", 1)].sum(dim=1).tolist() == [3, 3]


def test_dynamic_controller_100_percent_matches_dense() -> None:
    activation, output, gate = _oracle_inputs()
    controller = DynamicFFNOracleController(
        method="contribution",
        ratio=1.0,
        target_experts=("action",),
    )
    controller.begin_query("q0")
    actual = controller.process_ffn(
        expert_name="action",
        layer_idx=0,
        ffn_input=torch.zeros(1, 2, 2),
        activation=activation,
        output_linear=output,
        gate_mlp=gate,
    )
    torch.testing.assert_close(actual, output(activation))
    assert controller.last_masks[("action", 0)].all()


def test_dynamic_observer_preserves_dense_and_records_oracle_metrics() -> None:
    activation, output, gate = _oracle_inputs()
    observer = DynamicFFNOracleObserver(
        (0.5, 1.0),
        method="contribution",
        target_experts=("action",),
    )
    observer.begin_query(
        query_id="q0",
        task="toy",
        demo_id="demo_0",
        frame_index=0,
        phase_fraction=0.0,
    )
    actual = observer.process_ffn(
        expert_name="action",
        layer_idx=0,
        ffn_input=torch.zeros(1, 2, 2),
        activation=activation,
        output_linear=output,
        gate_mlp=gate,
    )
    observer.end_query()
    torch.testing.assert_close(actual, output(activation))
    payload = observer.export()
    layer = payload["layers"]["action.00"]
    assert int(layer["selection_frequency"]["p050"].sum()) == 4
    assert int(layer["selection_frequency"]["p100"].sum()) == 8
    assert layer["metrics"]["p100"]["error_sum"] == 0.0
    assert payload["queries"][0]["rows"][0]["samples"] == 2


def test_gripper_binarization_uses_denormalized_half_threshold() -> None:
    values = np.asarray([0.0, 0.49, 0.5, 1.0], dtype=np.float32)
    assert binarize_gripper(values).tolist() == [False, False, True, True]



def test_hot_cold_tail_matches_expanded_topk() -> None:
    activation, output, gate = _oracle_inputs()
    expanded = DynamicFFNOracleController(
        method="contribution",
        ratio=0.5,
        target_experts=("action",),
    )
    expanded.begin_query("q0")
    expected = expanded.process_ffn(
        expert_name="action",
        layer_idx=0,
        ffn_input=torch.zeros(1, 2, 2),
        activation=activation,
        output_linear=output,
        gate_mlp=gate,
    )

    controller = DynamicFFNHotColdController(
        hot_method="contribution",
        hot_ratio=0.25,
        cold_method="tail_same_score",
        cold_ratio=0.25,
        target_experts=("action",),
    )
    controller.begin_query("q0")
    actual = controller.process_ffn(
        expert_name="action",
        layer_idx=0,
        ffn_input=torch.zeros(1, 2, 2),
        activation=activation,
        output_linear=output,
        gate_mlp=gate,
    )
    hot = controller.last_hot_masks[("action", 0)]
    cold = controller.last_cold_masks[("action", 0)]
    total = controller.last_total_masks[("action", 0)]
    assert not (hot & cold).any()
    assert hot.sum(dim=1).tolist() == [1, 1]
    assert cold.sum(dim=1).tolist() == [1, 1]
    torch.testing.assert_close(total, expanded.last_masks[("action", 0)])
    torch.testing.assert_close(actual, expected)


def test_residual_marginal_selects_signed_cold_correction() -> None:
    activation = torch.tensor([[[10.0, 9.0, 8.0, 7.0]]])
    output = torch.nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        output.weight.copy_(torch.tensor([
            [1.0, 0.0, -1.125, 0.0],
            [0.0, 100.0, 0.0, -900.0 / 7.0],
        ]))
    gate = torch.ones(1, 2)
    expected = output(activation)

    tail = DynamicFFNHotColdController(
        hot_method="activation",
        hot_ratio=0.25,
        cold_method="tail_same_score",
        cold_ratio=0.25,
    )
    tail.begin_query("q0")
    tail_output = tail.process_ffn(
        expert_name="action",
        layer_idx=0,
        ffn_input=torch.zeros(1, 1, 2),
        activation=activation,
        output_linear=output,
        gate_mlp=gate,
    )

    residual = DynamicFFNHotColdController(
        hot_method="activation",
        hot_ratio=0.25,
        cold_method="residual_marginal",
        cold_ratio=0.25,
    )
    residual.begin_query("q0")
    residual_output = residual.process_ffn(
        expert_name="action",
        layer_idx=0,
        ffn_input=torch.zeros(1, 1, 2),
        activation=activation,
        output_linear=output,
        gate_mlp=gate,
    )
    assert residual.last_cold_masks[("action", 0)][0].tolist() == [
        False, False, True, False
    ]
    assert torch.linalg.vector_norm(residual_output - expected) < 1e-6
    assert torch.linalg.vector_norm(tail_output - expected) > 100.0


def test_hot_plus_all_greedy_cold_reconstructs_dense() -> None:
    activation, output, gate = _oracle_inputs()
    controller = DynamicFFNHotColdController(
        hot_method="activation",
        hot_ratio=0.25,
        cold_method="residual_greedy_batched",
        cold_ratio=0.75,
        greedy_block_ratio=0.25,
        collect_metrics=True,
    )
    controller.begin_query("q0", task="toy")
    actual = controller.process_ffn(
        expert_name="action",
        layer_idx=0,
        ffn_input=torch.zeros(1, 2, 2),
        activation=activation,
        output_linear=output,
        gate_mlp=gate,
    )
    rows = controller.end_query()
    hot = controller.last_hot_masks[("action", 0)]
    cold = controller.last_cold_masks[("action", 0)]
    assert not (hot & cold).any()
    assert hot.sum(dim=1).tolist() == [1, 1]
    assert cold.sum(dim=1).tolist() == [3, 3]
    assert (hot | cold).all()
    torch.testing.assert_close(actual, output(activation))
    assert rows[0]["total_full_union"] == 1.0
    payload = controller.export()
    assert payload["layers"]["action.00"]["error_sum"] == 0.0


def test_selected_whole_ffn_matches_dense_activation_mask_with_bias() -> None:
    block = _block()
    x = torch.randn(1, 3, 4)
    mask = torch.tensor([
        [True, True, False, False, True, True, False, False],
        [True, True, False, False, True, True, False, False],
        [False, False, True, True, False, False, True, True],
    ])
    activation = block.ffn[1](block.ffn[0](x))
    expected = block.ffn[2](activation * mask.unsqueeze(0))
    actual = execute_selected_full_ffn(
        ffn_input=x,
        input_linear=block.ffn[0],
        activation_fn=block.ffn[1],
        output_linear=block.ffn[2],
        neuron_mask=mask,
    )
    torch.testing.assert_close(actual, expected)


def test_whole_ffn_oracle_hook_is_dense_exact_at_100_percent() -> None:
    block = _block()
    x = torch.randn(1, 3, 4)
    gate = torch.ones(1, 4)
    expected = block.ffn(x)
    original_keys = set(block.state_dict())
    controller = WholeFFNOracleController(
        WholeFFNSelectionConfig(
            method="contribution",
            keep_ratio=1.0,
            token_group_size=3,
            neuron_block_size=2,
        )
    )
    block.set_ffn_observer(controller, expert_name="action", layer_idx=0)
    controller.begin_query("q0", task="toy")
    actual = block.run_ffn(x, gate)
    query_union = controller.end_query()
    torch.testing.assert_close(actual, expected)
    assert controller.last_masks[("action", 0)].all()
    assert query_union == [
        {"expert": "action", "layer": 0, "full_union": 1.0}
    ]
    assert set(block.state_dict()) == original_keys


def test_whole_ffn_oracle_uses_chunk_shared_fixed_block_budget() -> None:
    block = _block()
    x = torch.randn(1, 3, 4)
    gate = torch.ones(1, 4)
    controller = WholeFFNOracleController(
        WholeFFNSelectionConfig(
            method="residual_greedy",
            keep_ratio=0.5,
            token_group_size=3,
            neuron_block_size=2,
        ),
        capture_router_data=True,
        tile_sizes=(2, 4),
    )
    block.set_ffn_observer(controller, expert_name="action", layer_idx=0)
    controller.begin_query("q0", task="toy")
    block.run_ffn(x, gate)
    controller.end_query()
    mask = controller.last_masks[("action", 0)]
    assert mask.sum(dim=1).tolist() == [4, 4, 4]
    assert torch.equal(mask[0], mask[1])
    assert torch.equal(mask[1], mask[2])
    payload = controller.export()
    assert len(payload["router_records"]) == 1
    assert payload["router_records"][0]["target_blocks"].sum().item() == 2
    assert payload["layers"]["action.00"]["tile_active_mean"]["2"] == 0.5


class _ForwardForbiddenLinear(torch.nn.Linear):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        raise AssertionError("Router selection must not run dense W1")


def test_whole_ffn_router_selects_before_w1_and_keeps_fixed_blocks() -> None:
    block = _block()
    guarded_w1 = _ForwardForbiddenLinear(4, 8, bias=True)
    guarded_w1.load_state_dict(block.ffn[0].state_dict())
    router = WholeFFNRouter(4, 4, kind="linear")
    with torch.no_grad():
        router.net.weight.zero_()
        router.net.bias.copy_(torch.tensor([4.0, 3.0, 2.0, 1.0]))
    controller = WholeFFNRouterController(
        {("action", 0): router},
        keep_ratio=0.5,
        token_group_size=3,
        neuron_block_size=2,
    )
    x = torch.randn(1, 3, 4)
    controller.begin_query("q0")
    output = controller.process_full_ffn(
        expert_name="action",
        layer_idx=0,
        ffn_input=x,
        input_linear=guarded_w1,
        activation_fn=block.ffn[1],
        output_linear=block.ffn[2],
        gate_mlp=torch.ones(1, 4),
    )
    controller.end_query()
    assert output.shape == (1, 3, 4)
    mask = controller.last_masks[("action", 0)]
    assert mask.sum(dim=1).tolist() == [4, 4, 4]
    assert mask[:, :4].all()
    assert not mask[:, 4:].any()


def test_dynamic_v2_block_artifact_is_an_exact_partition() -> None:
    signatures = {
        "schema": SIGNATURE_SCHEMA,
        "layers": {
            "action.00": {
                "expert": "action",
                "layer": 0,
                "activation_signature": torch.randn(8, 4),
                "output_signature": torch.randn(8, 3),
                "score_mean": torch.ones(8),
                "top_frequency": torch.arange(8),
                "groups": 4,
                "calls": 4,
            }
        },
    }
    artifact = build_block_artifact(
        signatures,
        block_sizes=(2,),
        methods=("original", "random", "co_selection", "cancellation"),
        seed=7,
    )
    values = artifact["layers"]["action.00"]["blocks"]["2"]
    for blocks in values.values():
        assert blocks.shape == (4, 2)
        torch.testing.assert_close(
            torch.sort(blocks.flatten()).values,
            torch.arange(8),
        )


def test_whole_ffn_oracle_supports_arbitrary_signed_blocks() -> None:
    block = _block()
    x = torch.randn(1, 3, 4)
    gate = torch.ones(1, 4)
    assignments = torch.tensor([
        [0, 7],
        [1, 6],
        [2, 5],
        [3, 4],
    ])
    controller = WholeFFNOracleController(
        WholeFFNSelectionConfig(
            method="signed_marginal",
            keep_ratio=0.5,
            token_group_size=3,
            neuron_block_size=2,
        ),
        block_assignments={("action", 0): assignments},
    )
    block.set_ffn_observer(controller, expert_name="action", layer_idx=0)
    controller.begin_query("q0")
    output = block.run_ffn(x, gate)
    controller.end_query()
    mask = controller.last_masks[("action", 0)]
    assert output.shape == x.shape
    assert mask.sum(dim=1).tolist() == [4, 4, 4]
    selected = set(torch.nonzero(mask[0], as_tuple=False).flatten().tolist())
    assert any(selected == set(row.tolist()) | set(other.tolist())
               for index, row in enumerate(assignments)
               for other in assignments[index + 1:])
    layer = controller.export()["layers"]["action.00"]
    assert layer["call_unique_block_ratio_mean"] == 0.5
    assert layer["call_summed_block_read_ratio_mean"] == 0.5


def test_whole_ffn_metrics_allow_token_count_changes() -> None:
    block = _block()
    gate = torch.ones(1, 4)
    controller = WholeFFNOracleController(
        WholeFFNSelectionConfig(
            method="activation",
            keep_ratio=0.5,
            token_group_size=3,
            neuron_block_size=2,
        ),
        target_experts=("video",),
    )
    block.set_ffn_observer(controller, expert_name="video", layer_idx=0)
    controller.begin_query("q0")
    block.run_ffn(torch.randn(1, 3, 4), gate)
    block.run_ffn(torch.randn(1, 6, 4), gate)
    controller.end_query()
    layer = controller.export()["layers"]["video.00"]
    assert layer["samples"] == 9


def _block_mask_output(
    activation: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor,
    block_indices: torch.Tensor,
    block_mask: torch.Tensor,
) -> torch.Tensor:
    neurons = block_indices[block_mask].flatten()
    return (
        activation.index_select(1, neurons)
        @ weight.index_select(1, neurons).transpose(0, 1)
    ) * gate


def test_residual_drop_multi_ratio_masks_are_exact_and_nested() -> None:
    activation = torch.arange(1, 17, dtype=torch.float32).reshape(2, 8)
    weight = torch.eye(8)
    gate = torch.ones(2, 8)
    blocks = torch.arange(8).reshape(8, 1)
    masks, _ = residual_drop_greedy_block_masks(
        activation=activation,
        gate=gate,
        weight=weight,
        block_indices=blocks,
        kept_blocks=(8, 6, 4),
        greedy_batch_ratio=0.125,
        swap_refinement_steps=0,
    )
    assert {kept: int(mask.sum()) for kept, mask in masks.items()} == {
        8: 8,
        6: 6,
        4: 4,
    }
    assert not (masks[4] & ~masks[6]).any()
    assert not (masks[6] & ~masks[8]).any()

    full = (activation @ weight.transpose(0, 1)) * gate
    errors = {
        kept: float(
            (_block_mask_output(
                activation, weight, gate, blocks, mask
            ) - full).square().sum()
        )
        for kept, mask in masks.items()
    }
    assert errors[8] <= errors[6] <= errors[4]


def test_residual_drop_multi_ratio_matches_independent_batch_one() -> None:
    torch.manual_seed(11)
    activation = torch.randn(2, 8)
    weight = torch.randn(4, 8)
    gate = torch.randn(2, 4)
    blocks = torch.arange(8).reshape(8, 1)
    combined, _ = residual_drop_greedy_block_masks(
        activation=activation,
        gate=gate,
        weight=weight,
        block_indices=blocks,
        kept_blocks=(6, 4, 2),
        greedy_batch_ratio=0.125,
        swap_refinement_steps=0,
    )
    for kept in (6, 4, 2):
        independent, _ = residual_drop_greedy_block_masks(
            activation=activation,
            gate=gate,
            weight=weight,
            block_indices=blocks,
            kept_blocks=(kept,),
            greedy_batch_ratio=0.125,
            swap_refinement_steps=0,
        )
        torch.testing.assert_close(combined[kept], independent[kept])


def test_residual_drop_joint_selection_beats_one_shot_signed_score() -> None:
    activation = torch.ones(1, 3)
    weight = torch.tensor([[100.0, -99.0, 10.0]])
    gate = torch.ones(1, 1)
    blocks = torch.arange(3).reshape(3, 1)
    outputs = activation[:, :, None] * weight.transpose(0, 1)[None, :, :]
    full = outputs.sum(dim=1)
    signed_scores = (
        2.0 * (outputs * full[:, None, :]).sum(dim=(0, 2))
        - outputs.square().sum(dim=(0, 2))
    )
    one_shot = torch.zeros(3, dtype=torch.bool)
    one_shot[torch.topk(signed_scores, k=2).indices] = True
    joint, _ = residual_drop_greedy_block_masks(
        activation=activation,
        gate=gate,
        weight=weight,
        block_indices=blocks,
        kept_blocks=(2,),
        greedy_batch_ratio=1.0 / 3.0,
        swap_refinement_steps=0,
    )
    one_shot_error = (
        _block_mask_output(
            activation, weight, gate, blocks, one_shot
        ) - full
    ).square().sum()
    joint_error = (
        _block_mask_output(
            activation, weight, gate, blocks, joint[2]
        ) - full
    ).square().sum()
    assert joint_error < one_shot_error


def test_residual_drop_swap_refinement_never_worsens_error() -> None:
    torch.manual_seed(19)
    activation = torch.randn(3, 12)
    weight = torch.randn(5, 12)
    gate = torch.randn(3, 5)
    blocks = torch.arange(12).reshape(6, 2)
    base, _ = residual_drop_greedy_block_masks(
        activation=activation,
        gate=gate,
        weight=weight,
        block_indices=blocks,
        kept_blocks=(4,),
        greedy_batch_ratio=1.0 / 6.0,
        swap_refinement_steps=0,
    )
    refined, _ = residual_drop_greedy_block_masks(
        activation=activation,
        gate=gate,
        weight=weight,
        block_indices=blocks,
        kept_blocks=(4,),
        greedy_batch_ratio=1.0 / 6.0,
        swap_refinement_steps=32,
    )
    full = (activation @ weight.transpose(0, 1)) * gate
    base_error = (
        _block_mask_output(
            activation, weight, gate, blocks, base[4]
        ) - full
    ).square().sum()
    refined_error = (
        _block_mask_output(
            activation, weight, gate, blocks, refined[4]
        ) - full
    ).square().sum()
    assert refined[4].sum() == base[4].sum() == 4
    assert refined_error <= base_error + 1e-5


def test_residual_drop_controller_is_dense_exact_at_100_percent() -> None:
    block = _block()
    x = torch.randn(1, 3, 4)
    gate = torch.ones(1, 4)
    expected = block.ffn(x)
    controller = WholeFFNOracleController(
        WholeFFNSelectionConfig(
            method="residual_drop_greedy",
            keep_ratio=1.0,
            token_group_size=3,
            neuron_block_size=2,
        ),
        tile_sizes=(2, 4),
    )
    block.set_ffn_observer(controller, expert_name="action", layer_idx=0)
    controller.begin_query("q0")
    actual = block.run_ffn(x, gate)
    controller.end_query()
    torch.testing.assert_close(actual, expected)
    layer = controller.export()["layers"]["action.00"]
    assert layer["logical_keep_ratio_mean"] == 1.0
    assert layer["tile_active_mean"]["2"] == 1.0


def test_granularity_frontier_observer_preserves_dense_output() -> None:
    block = _block()
    x = torch.randn(1, 3, 4)
    gate = torch.ones(1, 4)
    expected = block.ffn(x)
    observer = GranularityFrontierObserver(
        GranularityFrontierConfig(
            block_sizes=(1, 2),
            keep_ratios=(0.5, 1.0),
            sample_layers=(0,),
            sample_steps=(0,),
            greedy_batch_ratio=0.25,
            swap_refinement_steps=0,
            physical_tile_size=2,
        )
    )
    block.set_ffn_observer(observer, expert_name="action", layer_idx=0)
    observer.begin_query("q0", task="toy")
    actual = block.run_ffn(x, gate)
    observer.end_query()
    torch.testing.assert_close(actual, expected)
    rows = observer.export()["rows"]
    assert len(rows) == 8
    dense_rows = [
        row for row in rows if row["requested_keep_ratio"] == 1.0
    ]
    assert len(dense_rows) == 4
    assert all(row["ffn_relative_error_max"] == 0.0 for row in dense_rows)
    assert all(row["physical_tile_active_ratio"] == 1.0 for row in dense_rows)
