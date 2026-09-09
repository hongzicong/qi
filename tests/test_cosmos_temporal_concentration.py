from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from qi.analysis.cosmos_activation_tiles import LinearTarget
from qi.analysis.cosmos_temporal_concentration import (
    ConcentrationCandidate,
    ContributionSignatureAccumulator,
    HiddenBasisLinearSpec,
    TemporalDeltaStream,
    actual_channel_reuse,
    attention_value_output_permuted_parameters,
    combined_weight_energy,
    concentration_candidates,
    contribution_permutation,
    ffn_pair_permuted_parameters,
    global_hidden_basis_permuted_parameters,
    hidden_basis_affine_parameters,
    inverse_permutation,
    matched_loss_reuse,
    reuse_tile_count,
    reused_energy_fraction,
    restore_hidden_basis,
    static_tile_order,
    tile_contribution_energy,
)


def test_weighted_fullsort_is_low_to_high_contribution():
    temporal = torch.tensor(
        [
            [1.0, 1.0],
            [4.0, 4.0],
            [3.0, 3.0],
            [2.0, 2.0],
        ]
    )
    weight = torch.tensor([1.0, 10.0, 1.0, 1.0])
    permutation = contribution_permutation(
        temporal,
        weight,
        ConcentrationCandidate("full", "weighted"),
    )
    assert permutation.tolist() == [0, 3, 2, 1]


def test_microblock_permutation_moves_only_complete_contiguous_blocks():
    torch.manual_seed(7)
    temporal = torch.rand(64, 4)
    weight = torch.rand(64)
    permutation = contribution_permutation(
        temporal,
        weight,
        ConcentrationCandidate(
            "block16",
            "weighted",
            microblock=16,
            bucket_count=8,
        ),
    )
    chunks = permutation.reshape(-1, 16)
    torch.testing.assert_close(
        chunks - chunks[:, :1],
        torch.arange(16).expand_as(chunks),
    )
    assert sorted((chunks[:, 0] // 16).tolist()) == [0, 1, 2, 3]


def test_local4_channel_sorts_inside_fixed_contiguous_quarters():
    temporal = torch.tensor(
        [[8.0], [1.0], [7.0], [2.0], [6.0], [3.0], [5.0], [4.0]]
    )
    permutation = contribution_permutation(
        temporal,
        torch.ones(8),
        ConcentrationCandidate(
            "local4",
            "weighted",
            local_partitions=4,
        ),
    )
    assert permutation.tolist() == [1, 0, 3, 2, 5, 4, 7, 6]
    for partition, members in enumerate(permutation.reshape(4, 2)):
        assert sorted(members.tolist()) == [2 * partition, 2 * partition + 1]


def test_local4_channel_ties_are_deterministic_and_preserve_linear_algebra():
    candidate = ConcentrationCandidate(
        "local4",
        "weighted",
        local_partitions=4,
    )
    identity = contribution_permutation(
        torch.ones(8, 4),
        torch.ones(8),
        candidate,
    )
    assert identity.tolist() == list(range(8))

    temporal = torch.rand(8, 4)
    weight_energy = torch.rand(8)
    permutation = contribution_permutation(temporal, weight_energy, candidate)
    activation = torch.randn(3, 8, dtype=torch.float64)
    weight = torch.randn(5, 8, dtype=torch.float64)
    torch.testing.assert_close(
        F.linear(activation.index_select(1, permutation), weight.index_select(1, permutation)),
        F.linear(activation, weight),
    )


def test_local4_channel_rejects_width_not_divisible_by_four():
    with pytest.raises(ValueError, match="must be divisible"):
        contribution_permutation(
            torch.ones(6, 2),
            torch.ones(6),
            ConcentrationCandidate(
                "local4",
                "weighted",
                local_partitions=4,
            ),
        )


def test_exact_reuse_accounts_for_integer_tiles_instead_of_nominal_ratio():
    assert reuse_tile_count(8, 0.609375) == 4
    assert actual_channel_reuse(2048, 256, 0.609375) == 0.5
    assert reuse_tile_count(32, 0.609375) == 19
    assert actual_channel_reuse(8192, 256, 0.609375) == 0.59375


def test_prefix_candidates_cover_locality_and_microblock_grid():
    candidates = {candidate.candidate_id: candidate for candidate in concentration_candidates()}
    local = candidates["CEM_local4_microblock16_prefix"]
    assert local.tile_selection == "prefix"
    assert local.local_partitions == 4
    assert local.microblock == 16

    temporal = torch.arange(64, 0, -1, dtype=torch.float32).reshape(64, 1)
    permutation = contribution_permutation(
        temporal,
        torch.ones(64),
        local,
    )
    for partition, members in enumerate(permutation.reshape(4, 16)):
        assert sorted(members.tolist()) == list(range(16 * partition, 16 * (partition + 1)))


def test_ffn_pair_prepack_is_exact_without_runtime_activation_gather():
    torch.manual_seed(17)
    activation = torch.randn(5, 4, dtype=torch.float64)
    first_weight = torch.randn(8, 4, dtype=torch.float64)
    first_bias = torch.randn(8, dtype=torch.float64)
    second_weight = torch.randn(3, 8, dtype=torch.float64)
    permutation = torch.tensor([4, 1, 7, 3, 0, 6, 2, 5])

    packed_first, packed_second, packed_bias = ffn_pair_permuted_parameters(
        first_weight,
        second_weight,
        permutation,
        first_bias,
    )
    dense = F.linear(F.gelu(F.linear(activation, first_weight, first_bias)), second_weight)
    packed = F.linear(
        F.gelu(F.linear(activation, packed_first, packed_bias)),
        packed_second,
    )
    torch.testing.assert_close(packed, dense)


def test_attention_value_output_head_local_prepack_is_exact():
    torch.manual_seed(23)
    activation = torch.randn(5, 4, dtype=torch.float64)
    value_weight = torch.randn(8, 4, dtype=torch.float64)
    output_weight = torch.randn(3, 8, dtype=torch.float64)
    permutation = torch.tensor([1, 0, 3, 2, 5, 4, 7, 6])

    packed_value, packed_output = attention_value_output_permuted_parameters(
        value_weight,
        output_weight,
        permutation,
        heads=2,
        head_dim=4,
    )
    dense = F.linear(F.linear(activation, value_weight), output_weight)
    packed = F.linear(F.linear(activation, packed_value), packed_output)
    torch.testing.assert_close(packed, dense)

    with pytest.raises(ValueError, match="head-local"):
        attention_value_output_permuted_parameters(
            value_weight,
            output_weight,
            torch.tensor([4, 1, 2, 3, 0, 5, 6, 7]),
            heads=2,
            head_dim=4,
        )


def test_global_hidden_basis_is_exact_through_residual_attention_and_ffn():
    torch.manual_seed(29)
    hidden = 4
    permutation = torch.tensor([2, 0, 3, 1])
    activation = torch.randn(5, hidden, dtype=torch.float64)
    norm_weight = torch.randn(hidden, dtype=torch.float64)
    norm_bias = torch.randn(hidden, dtype=torch.float64)
    q_weight = torch.randn(6, hidden, dtype=torch.float64)
    q_bias = torch.randn(6, dtype=torch.float64)
    o_weight = torch.randn(hidden, 6, dtype=torch.float64)
    o_bias = torch.randn(hidden, dtype=torch.float64)
    first_weight = torch.randn(7, hidden, dtype=torch.float64)
    first_bias = torch.randn(7, dtype=torch.float64)
    second_weight = torch.randn(hidden, 7, dtype=torch.float64)
    second_bias = torch.randn(hidden, dtype=torch.float64)

    normalized = F.layer_norm(
        activation,
        (hidden,),
        norm_weight,
        norm_bias,
    )
    attention = F.linear(
        torch.tanh(F.linear(normalized, q_weight, q_bias)),
        o_weight,
        o_bias,
    )
    residual = activation + attention
    dense = residual + F.linear(
        F.gelu(
            F.linear(
                F.layer_norm(residual, (hidden,), norm_weight, norm_bias),
                first_weight,
                first_bias,
            )
        ),
        second_weight,
        second_bias,
    )

    packed_norm_weight, packed_norm_bias = hidden_basis_affine_parameters(
        norm_weight,
        norm_bias,
        permutation,
    )
    packed_q_weight, packed_q_bias = global_hidden_basis_permuted_parameters(
        q_weight,
        q_bias,
        permutation,
        HiddenBasisLinearSpec(input_hidden=True),
    )
    packed_o_weight, packed_o_bias = global_hidden_basis_permuted_parameters(
        o_weight,
        o_bias,
        permutation,
        HiddenBasisLinearSpec(output_hidden=True),
    )
    packed_first_weight, packed_first_bias = (
        global_hidden_basis_permuted_parameters(
            first_weight,
            first_bias,
            permutation,
            HiddenBasisLinearSpec(input_hidden=True),
        )
    )
    packed_second_weight, packed_second_bias = (
        global_hidden_basis_permuted_parameters(
            second_weight,
            second_bias,
            permutation,
            HiddenBasisLinearSpec(output_hidden=True),
        )
    )
    packed_activation = activation.index_select(-1, permutation)
    packed_normalized = F.layer_norm(
        packed_activation,
        (hidden,),
        packed_norm_weight,
        packed_norm_bias,
    )
    packed_attention = F.linear(
        torch.tanh(F.linear(packed_normalized, packed_q_weight, packed_q_bias)),
        packed_o_weight,
        packed_o_bias,
    )
    packed_residual = packed_activation + packed_attention
    packed = packed_residual + F.linear(
        F.gelu(
            F.linear(
                F.layer_norm(
                    packed_residual,
                    (hidden,),
                    packed_norm_weight,
                    packed_norm_bias,
                ),
                packed_first_weight,
                packed_first_bias,
            )
        ),
        packed_second_weight,
        packed_second_bias,
    )
    torch.testing.assert_close(packed, dense.index_select(-1, permutation))
    torch.testing.assert_close(restore_hidden_basis(packed, permutation), dense)


def test_global_hidden_basis_chunked_output_and_parameter_restore_are_exact():
    torch.manual_seed(31)
    hidden = 4
    chunks = 3
    permutation = torch.tensor([2, 0, 3, 1])
    condition = torch.randn(2, 5, dtype=torch.float64)
    weight = torch.randn(chunks * hidden, 5, dtype=torch.float64)
    bias = torch.randn(chunks * hidden, dtype=torch.float64)
    chunk_spec = HiddenBasisLinearSpec(output_hidden_chunks=chunks)
    packed_weight, packed_bias = global_hidden_basis_permuted_parameters(
        weight,
        bias,
        permutation,
        chunk_spec,
    )
    dense = F.linear(condition, weight, bias).reshape(2, chunks, hidden)
    packed = F.linear(condition, packed_weight, packed_bias).reshape(
        2, chunks, hidden
    )
    torch.testing.assert_close(packed, dense.index_select(-1, permutation))

    restored_weight, restored_bias = global_hidden_basis_permuted_parameters(
        packed_weight,
        packed_bias,
        inverse_permutation(permutation),
        chunk_spec,
    )
    torch.testing.assert_close(restored_weight, weight)
    torch.testing.assert_close(restored_bias, bias)


def test_combined_weight_energy_adds_shared_qkv_columns():
    q = nn.Linear(4, 2, bias=False)
    k = nn.Linear(4, 3, bias=False)
    v = nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        q.weight.fill_(1.0)
        k.weight.fill_(2.0)
        v.weight.fill_(3.0)
    targets = {
        "block.self.qkv": [
            LinearTarget("q", "self_qkv", q, "block.self.qkv"),
            LinearTarget("k", "self_qkv", k, "block.self.qkv"),
            LinearTarget("v", "self_qkv", v, "block.self.qkv"),
        ]
    }
    energy = combined_weight_energy(targets)["block.self.qkv"]
    torch.testing.assert_close(energy, torch.full((4,), 23.0))


def test_tile_energy_and_static_reuse_are_exact():
    delta = torch.tensor(
        [
            [1.0, 1.0, 3.0, 3.0],
            [1.0, 1.0, 3.0, 3.0],
        ]
    )
    energy = tile_contribution_energy(
        delta,
        torch.ones(4),
        torch.arange(4),
        row_tile=2,
        channel_tile=2,
    )
    torch.testing.assert_close(energy, torch.tensor([[4.0, 36.0]]))
    order = static_tile_order(energy)
    assert order.tolist() == [[0, 1]]
    assert reused_energy_fraction(energy, order, 0.5) == 0.1


def test_matched_loss_reuse_selects_largest_admissible_ratio():
    curve = {0.0: 0.0, 0.25: 0.01, 0.5: 0.04, 0.75: 0.2}
    assert matched_loss_reuse(curve, 0.04) == 0.5


def test_delta_stream_reports_four_inter_step_deltas():
    layer = nn.Linear(4, 3)
    targets = {
        "layer": [LinearTarget("layer", "ffn_w1", layer, None)],
    }
    accumulator = ContributionSignatureAccumulator()
    stream = TemporalDeltaStream(targets, accumulator.observe)
    stream.install()
    stream.begin_request()
    for step in range(5):
        layer(torch.full((2, 4), float(step)))
    stream.remove()
    signature = accumulator.finalize()["layer"]
    assert signature.shape == (4, 4)
    torch.testing.assert_close(signature, torch.full((4, 4), 2.0))
