from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from evaluate_cosmos_reuse_granularity import (  # noqa: E402
    action_metrics,
    reuse_target_tolerance,
    validate_formal_ratio,
)
from summarize_cosmos_reuse_granularity import (  # noqa: E402
    condition_names,
    exact_binomial_ci,
    normalize_ratios,
    paired_success_statistics,
    stratified_bootstrap_ci,
)


def test_action_metrics_separate_continuous_and_gripper():
    dense = np.zeros((2, 7), dtype=np.float32)
    sparse = np.zeros((2, 7), dtype=np.float32)
    dense[:, -1] = 1
    sparse[:, -1] = np.asarray([1, -1])
    sparse[:, 0] = np.asarray([0.6, -0.6])
    result = action_metrics(dense, sparse)
    assert result["continuous_mae"] == pytest.approx(0.1)
    assert result["continuous_rmse"] == pytest.approx(np.sqrt(0.06))
    assert result["gripper_sign_agreement"] == pytest.approx(0.5)


def test_paired_success_statistics_use_episode_pairing():
    dense = {"a": True, "b": True, "c": False, "d": False}
    candidate = {"a": True, "b": False, "c": True, "d": False}
    tasks = {"a": 0, "b": 0, "c": 1, "d": 1}
    result = paired_success_statistics(
        dense,
        candidate,
        tasks,
        samples=2_000,
        rng=np.random.default_rng(195),
    )
    assert result["success_delta"] == pytest.approx(0.0)
    assert result["mcnemar_dense_only"] == 1
    assert result["mcnemar_candidate_only"] == 1
    assert result["mcnemar_exact_pvalue"] == pytest.approx(1.0)


def test_stratified_bootstrap_and_exact_interval_are_bounded():
    values = {"a": 0.0, "b": 2.0, "c": 10.0, "d": 12.0}
    tasks = {"a": 0, "b": 0, "c": 1, "d": 1}
    low, high = stratified_bootstrap_ci(
        values,
        tasks,
        samples=2_000,
        rng=np.random.default_rng(195),
    )
    assert low <= np.mean(list(values.values())) <= high
    success_low, success_high = exact_binomial_ci(97, 100)
    assert 0.0 < success_low < 0.97 < success_high <= 1.0


def test_aggressive_ratio_condition_matrix_is_complete():
    ratios = normalize_ratios([0.95, 0.5, 0.9, 0.75, 0.85, 0.9])
    assert ratios == (0.5, 0.75, 0.85, 0.9, 0.95)
    conditions = condition_names(ratios)
    assert len(conditions) == 21
    assert conditions[0] == "dense"
    for granularity in ("linear_call", "token", "tile", "element"):
        for ratio in (50, 75, 85, 90, 95):
            assert f"{granularity}_r{ratio}" in conditions


def test_formal_ratio_validation_and_quantization_tolerance():
    for ratio in (0.5, 0.75, 0.85, 0.9, 0.95):
        validate_formal_ratio(ratio)
    with pytest.raises(ValueError, match="formal post-warmup reuse ratios"):
        validate_formal_ratio(0.8)
    assert reuse_target_tolerance("linear_call") == pytest.approx(0.02)
    assert reuse_target_tolerance("tile") == pytest.approx(0.005)
