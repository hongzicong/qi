from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from summarize_cosmos_reuse_scale import (  # noqa: E402
    CONDITIONS,
    hierarchical_bootstrap_ci,
    paired_comparison,
    parse_run_spec,
    stage_decision,
)


def test_scale_condition_set_is_focused_and_complete():
    assert CONDITIONS == (
        "dense",
        "linear_call_r95",
        "tile_r95",
        "element_r95",
    )


def test_parse_run_spec_requires_label_and_path():
    label, path = parse_run_spec("seed195=/tmp/run")
    assert label == "seed195"
    assert path == Path("/tmp/run")
    with pytest.raises(ValueError, match="LABEL=PATH"):
        parse_run_spec("/tmp/run")


def test_hierarchical_bootstrap_contains_observed_mean():
    values = {
        "s1:t0:e0": 0.0,
        "s1:t0:e1": 1.0,
        "s1:t1:e0": 2.0,
        "s1:t1:e1": 3.0,
        "s2:t0:e0": 4.0,
        "s2:t0:e1": 5.0,
        "s2:t1:e0": 6.0,
        "s2:t1:e1": 7.0,
    }
    strata = {
        key: (key.split(":")[0], int(key.split(":")[1][1:]))
        for key in values
    }
    low, high = hierarchical_bootstrap_ci(
        values,
        strata,
        samples=3_000,
        rng=np.random.default_rng(195),
    )
    assert low <= np.mean(list(values.values())) <= high


def test_paired_comparison_direction_and_stage_trigger():
    strata = {f"e{i}": ("seed195", i // 2) for i in range(8)}
    dense = {f"e{i}": i not in {0, 1} for i in range(8)}
    tile = {f"e{i}": i not in {0, 2} for i in range(8)}
    element = {f"e{i}": i not in {0, 3} for i in range(8)}
    linear = {f"e{i}": i != 0 for i in range(8)}
    rng = np.random.default_rng(195)
    pairwise = [
        paired_comparison(
            name,
            candidate,
            "linear_call_r95",
            linear,
            strata,
            samples=2_000,
            rng=rng,
        )
        for name, candidate in (
            ("dense", dense),
            ("tile_r95", tile),
            ("element_r95", element),
        )
    ]
    assert all(row["success_delta"] == pytest.approx(0.125) for row in pairwise)
    decision = stage_decision(pairwise, run_count=1)
    assert decision["additional_seeds_required"]
    assert decision["stage"] == "A"
    final = stage_decision(pairwise, run_count=3)
    assert not final["additional_seeds_required"]
    assert final["stop_after_current_stage"]
