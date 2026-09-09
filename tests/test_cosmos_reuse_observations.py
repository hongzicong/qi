from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from qi.analysis.cosmos_activation_tiles import LinearTarget
from qi.analysis.cosmos_reuse_motivation import (
    AnchoredActivationStream,
    element_reuse_mask,
    expand_tile_reuse_grid,
    flatten_activation,
    normalized_absolute_change,
    reuse_relative_l2,
    tile_reuse_grid,
    tile_score_grid,
)
from scripts.analyze_cosmos_reuse_observations import (
    equal_task_summary,
    plot_observation_1,
    plot_observation_2,
    validate_pair_protocol,
)


def make_pair(split, task, episode, base, offset=16):
    left = SimpleNamespace(task_id=task, episode_id=episode)
    right = SimpleNamespace(task_id=task, episode_id=episode)
    return {
        "pair_id": f"{split}:{episode}:{base}",
        "task_id": task,
        "episode_id": episode,
        "base_step": base,
        "next_step": base + offset,
        "split": split,
        "samples": (left, right),
    }


def test_pair_protocol_requires_exact_offset_and_episode_disjointness():
    calibration = [make_pair("calibration", 0, "task0:demo_1", 20)]
    heldout = [make_pair("test", 0, "task0:demo_6", 30)]
    validate_pair_protocol(calibration, heldout, 16)

    with pytest.raises(RuntimeError, match="offset"):
        validate_pair_protocol(
            [make_pair("calibration", 0, "task0:demo_1", 20, offset=15)],
            heldout,
            16,
        )
    with pytest.raises(RuntimeError, match="leakage"):
        validate_pair_protocol(
            calibration,
            [make_pair("test", 0, "task0:demo_1", 30)],
            16,
        )


def test_equal_task_summary_does_not_overweight_task_sample_count():
    rows = [
        {"task_id": 0, "error": 0.0},
        {"task_id": 0, "error": 1.0},
        {"task_id": 1, "error": 0.25},
    ]
    summary = equal_task_summary(rows, "error", bootstrap_samples=100, seed=3)
    assert summary["mean"] == pytest.approx(0.375)
    assert summary["task_count"] == 2


def test_element_mask_uses_exact_lowest_global_budget():
    scores = torch.tensor([[8.0, 1.0, 7.0, 2.0], [6.0, 3.0, 5.0, 4.0]])
    mask = element_reuse_mask(scores, 0.25)
    assert mask.sum().item() == 2
    assert mask.tolist() == [
        [False, True, False, True],
        [False, False, False, False],
    ]


def test_tile_scores_handle_partial_rows_and_expand_without_padding():
    scores = torch.tensor(
        [
            [1.0, 1.0, 4.0, 4.0],
            [1.0, 1.0, 4.0, 4.0],
            [2.0, 2.0, 8.0, 8.0],
        ]
    )
    grid = tile_score_grid(scores, row_tile=2, channel_tile=2)
    torch.testing.assert_close(
        grid,
        torch.tensor([[1.0, 4.0], [2.0, 8.0]]),
    )
    tile_mask = tile_reuse_grid(
        scores, reuse_ratio=0.5, row_tile=2, channel_tile=2
    )
    assert tile_mask.tolist() == [[True, False], [True, False]]
    expanded = expand_tile_reuse_grid(
        tile_mask, scores.shape, row_tile=2, channel_tile=2
    )
    assert expanded.shape == scores.shape
    assert expanded.tolist() == [
        [True, True, False, False],
        [True, True, False, False],
        [True, True, False, False],
    ]
    assert expanded.float().mean().item() == pytest.approx(0.5)


def test_reuse_error_and_normalized_element_change_match_definition():
    anchor = torch.tensor([[[1.0, 1.0], [1.0, 1.0]]])
    current = torch.tensor([[[2.0, 1.0], [3.0, 1.0]]])
    delta = current - anchor
    matrix = flatten_activation(current)
    assert matrix.shape == (2, 2)
    change = normalized_absolute_change(current, anchor)
    torch.testing.assert_close(change, torch.tensor([[1.0, 0.0], [2.0, 0.0]]))
    mask = torch.tensor([[True, False], [False, False]])
    expected = 1.0 / torch.linalg.vector_norm(current.float()).item()
    assert reuse_relative_l2(delta, current, mask) == pytest.approx(expected)


def test_anchored_stream_uses_step_zero_for_gaps_1_2_and_4():
    module = nn.Linear(4, 3, bias=False)
    target = LinearTarget("linear", "ffn_w2", module, None)
    observed = []
    stream = AnchoredActivationStream(
        target,
        lambda step, current, anchor, delta: observed.append(
            (step, current.clone(), anchor.clone(), delta.clone())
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

    assert [row[0] for row in observed] == [1, 2, 3, 4]
    for step, current, anchor, delta in observed:
        torch.testing.assert_close(current, inputs[step])
        torch.testing.assert_close(anchor, inputs[0])
        torch.testing.assert_close(delta, torch.full_like(inputs[0], float(step)))
    for value, output in zip(inputs, outputs):
        torch.testing.assert_close(output, nn.functional.linear(value, module.weight))


def test_anchored_stream_rejects_incomplete_request():
    module = nn.Linear(2, 2)
    target = LinearTarget("linear", "ffn_w2", module, None)
    stream = AnchoredActivationStream(target, lambda *args: None)
    stream.install()
    stream.begin_request()
    module(torch.ones(1, 2))
    with pytest.raises(RuntimeError, match="unexpected denoise call count"):
        stream.end_request()
    stream.remove()


def test_two_figures_are_generated_from_full_element_matrices(tmp_path):
    first = {
        1: np.zeros((3, 8), dtype=np.float32),
        2: np.ones((3, 8), dtype=np.float32),
        4: np.full((3, 8), 2.0, dtype=np.float32),
    }
    second = {
        "element": np.ones((3, 8), dtype=np.float32),
        "tile": np.full((3, 8), 2.0, dtype=np.float32),
    }
    plot_observation_1(tmp_path, first, "heldout-sample", 0.995)
    plot_observation_2(
        tmp_path,
        second,
        {"element": 0.01, "tile": 0.02},
        "heldout-sample",
        0.995,
    )
    assert (tmp_path / "observation_1_element_delta_heatmaps.png").is_file()
    assert (tmp_path / "observation_1_element_delta_heatmaps.pdf").is_file()
    assert (tmp_path / "observation_2_offline_mask_error_heatmaps.png").is_file()
    assert (tmp_path / "observation_2_offline_mask_error_heatmaps.pdf").is_file()
