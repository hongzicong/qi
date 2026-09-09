from __future__ import annotations

import pytest
import torch
from torch import nn

from qi.analysis.cosmos_activation_tiles import LinearTarget
from qi.analysis.cosmos_reuse_motivation import (
    TemporalMotivationStream,
    active_run_counts,
    hybrid_scores,
    hybrid_weight_grid,
    mask_churn,
    mask_fragmentation,
    mask_jaccard,
    mask_retention,
    normalize_rows,
    pack_channel_energy,
    relative_tile_delta,
    reuse_mask_from_order,
    reuse_mask_from_scores,
    reused_energy_fraction,
    sampled_row_channel_energy,
    score_spearman,
    task_bootstrap_mean_ci,
)


def test_reuse_mask_uses_low_scores_and_true_means_cached():
    scores = torch.tensor([[4.0, 1.0, 3.0, 2.0]])
    mask = reuse_mask_from_scores(scores, 0.5)
    assert mask.tolist() == [[False, True, False, True]]
    assert reused_energy_fraction(scores, mask) == pytest.approx(3.0 / 10.0)
    order = torch.tensor([[1, 3, 2, 0]])
    torch.testing.assert_close(reuse_mask_from_order(order, 0.5), mask)


def test_mask_overlap_churn_rank_and_fragmentation():
    left = torch.tensor([[True, True, False, False, True, False]])
    right = torch.tensor([[True, False, True, False, True, False]])
    assert mask_jaccard(left, right) == pytest.approx(0.5)
    assert mask_churn(left, right) == pytest.approx(2.0 / 6.0)
    assert score_spearman(
        torch.tensor([[1.0, 2.0, 3.0]]),
        torch.tensor([[2.0, 4.0, 6.0]]),
    ) == pytest.approx(1.0)
    metrics = mask_fragmentation(left)
    assert metrics["reuse_runs_mean"] == 2.0
    assert metrics["active_runs_mean"] == 2.0
    assert metrics["reuse_prefix_fraction_mean"] == pytest.approx(2.0 / 6.0)


def test_mask_retention_and_active_run_counts():
    reference = torch.tensor(
        [[True, False, True, False, False, True], [True, True, False, False, True, True]]
    )
    target = torch.tensor(
        [[True, True, False, False, False, True], [False, True, False, True, False, True]]
    )
    assert mask_retention(reference, target) == pytest.approx(4.0 / 6.0)
    assert active_run_counts(reference).tolist() == [2, 1]
    assert mask_retention(torch.zeros((1, 2)), torch.zeros((1, 2))) == 1.0
    with pytest.raises(ValueError, match="shapes"):
        mask_retention(torch.zeros((1, 2)), torch.zeros((2, 1)))


def test_task_bootstrap_mean_ci_is_equal_task_and_deterministic():
    first = task_bootstrap_mean_ci({2: 0.8, 0: 0.2, 1: 0.5}, samples=1000, seed=7)
    second = task_bootstrap_mean_ci({0: 0.2, 1: 0.5, 2: 0.8}, samples=1000, seed=7)
    assert first == second
    assert first[0] == pytest.approx(0.5)
    assert first[1] <= first[0] <= first[2]


def test_sampled_energy_is_exact_when_all_rows_are_sampled():
    delta = torch.arange(1, 17, dtype=torch.float32).reshape(4, 4)
    weight = torch.tensor([1.0, 2.0, 3.0, 4.0])
    sampled = sampled_row_channel_energy(delta, weight, row_tile=4, sample_rows=4)
    expected = delta.square().sum(dim=0, keepdim=True) * weight
    torch.testing.assert_close(sampled, expected)


def test_channel_pack_relative_delta_and_row_normalization():
    channels = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    packed = pack_channel_energy(channels, torch.tensor([3, 2, 1, 0]), 2)
    torch.testing.assert_close(packed, torch.tensor([[7.0, 3.0]]))
    relative = relative_tile_delta(
        torch.tensor([[1.0, 9.0]]), torch.tensor([[4.0, 9.0]])
    )
    torch.testing.assert_close(relative, torch.tensor([[0.5, 1.0]]))
    torch.testing.assert_close(
        normalize_rows(torch.tensor([[1.0, 3.0]])),
        torch.tensor([[0.25, 0.75]]),
    )


def test_hybrid_grid_and_scores_are_calibration_frozen_combinations():
    grid = hybrid_weight_grid(0.25)
    assert len(grid) == 15
    assert (0.25, 0.5, 0.25) in grid
    prior = torch.tensor([[1.0, 3.0]])
    previous = torch.tensor([[3.0, 1.0]])
    sampled = torch.tensor([[2.0, 2.0]])
    result = hybrid_scores(prior, previous, sampled, (0.25, 0.5, 0.25))
    torch.testing.assert_close(result.sum(dim=1), torch.ones(1))
    with pytest.raises(ValueError, match="sum to one"):
        hybrid_scores(prior, previous, sampled, (0.5, 0.5, 0.5))


def test_temporal_stream_is_passive_and_emits_four_transitions():
    module = nn.Linear(4, 3, bias=False)
    target = LinearTarget("linear", "ffn_w1", module, "shared")
    observed = []
    stream = TemporalMotivationStream(
        {"shared": [target]},
        lambda group, step, current, previous, delta: observed.append(
            (group, step, current.clone(), previous.clone(), delta.clone())
        ),
    )
    stream.install()
    stream.begin_request()
    outputs = []
    inputs = []
    for step in range(5):
        value = torch.full((2, 4), float(step))
        inputs.append(value)
        outputs.append(module(value))
    stream.end_request()
    stream.remove()

    assert [row[1] for row in observed] == [0, 1, 2, 3]
    for transition, row in enumerate(observed):
        torch.testing.assert_close(row[2], inputs[transition + 1])
        torch.testing.assert_close(row[3], inputs[transition])
        torch.testing.assert_close(row[4], torch.ones_like(inputs[0]))
    for value, output in zip(inputs, outputs):
        torch.testing.assert_close(output, nn.functional.linear(value, module.weight))


def test_temporal_stream_rejects_incomplete_request():
    module = nn.Linear(2, 2)
    target = LinearTarget("linear", "ffn_w1", module, None)
    stream = TemporalMotivationStream({"linear": [target]}, lambda *args: None)
    stream.install()
    stream.begin_request()
    module(torch.ones(1, 2))
    with pytest.raises(RuntimeError, match="unexpected denoise call counts"):
        stream.end_request()
    stream.remove()
