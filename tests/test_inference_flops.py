from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
import torch


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts/analyze_inference_flops.py"
SPEC = importlib.util.spec_from_file_location("analyze_inference_flops", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class TinyFFN(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer1 = torch.nn.Linear(4, 8)
        self.activation = torch.nn.GELU()
        self.layer2 = torch.nn.Linear(8, 4)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.layer2(self.activation(self.layer1(value)))


class TinyPolicy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = torch.nn.Linear(4, 4)
        self.ffn = TinyFFN()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.ffn(self.encoder(value))


def test_linear_fma_flops_uses_runtime_rows_and_two_flops_per_mac() -> None:
    module = torch.nn.Linear(4, 8)
    assert MODULE.linear_fma_flops(module, torch.ones(2, 3, 4)) == 2 * 6 * 4 * 8
    with pytest.raises(ValueError, match="in_features"):
        MODULE.linear_fma_flops(module, torch.ones(2, 3, 5))


def test_linear_counter_partitions_ffn_and_other_inclusively() -> None:
    model = TinyPolicy()
    counter = MODULE.LinearInvocationCounter(
        {
            "linear_ffn": [
                ("ffn.layer1", model.ffn.layer1),
                ("ffn.layer2", model.ffn.layer2),
            ],
            "linear_dit_non_ffn": [],
            "linear_other": [("encoder", model.encoder)],
        }
    )
    try:
        counter.begin(0)
        model(torch.ones(2, 4))
        totals = counter.end()
    finally:
        counter.close()

    assert totals["linear_ffn"] == 256
    assert totals["linear_other"] == 64
    assert totals["linear_dit_non_ffn"] == 0
    shape_rows = counter.shape_rows(repetitions=1)
    assert sum(int(row["flops_per_request"]) for row in shape_rows) == 320


def test_deterministic_validation_rejects_changed_request() -> None:
    base = {
        "supported_total_flops": 1000,
        "all_linear_flops": 700,
        "dit_linear_flops": 650,
        "ffn_linear_flops": 400,
        "linear_dit_non_ffn_flops": 250,
        "linear_other_flops": 50,
    }
    assert MODULE.validate_deterministic_repetitions([base, dict(base)]) == base
    changed = dict(base)
    changed["ffn_linear_flops"] += 1
    with pytest.raises(RuntimeError, match="not deterministic"):
        MODULE.validate_deterministic_repetitions([base, changed])


def test_time_estimates_keep_uniform_and_calibrated_methods_separate() -> None:
    eager = {
        "baseline_wall_ms": {"median": 200.0},
        "trace": {
            "request_gpu_ms": {"median": 100.0},
            "core_model_gpu_ms": {"median": 80.0},
            "all_linear_gpu_ms": {"median": 30.0},
        },
    }
    optimized = {
        "baseline_wall_ms": {"median": 100.0},
        "trace": {
            "request_gpu_ms": {"median": 50.0},
            "core_model_gpu_ms": {"median": 40.0},
        },
    }
    result = MODULE.build_time_estimates(
        40.0, eager, optimized, "all_linear_gpu_ms"
    )

    assert result["optimized_flops_uniform_estimate"]["gpu_ms"] == 20.0
    assert result["optimized_flops_uniform_estimate"]["e2e_share_pct"] == 20.0
    assert result["optimized_eager_core_scaled_estimate"]["gpu_ms"] == 15.0
    assert result["optimized_eager_core_scaled_estimate"]["e2e_share_pct"] == 15.0
    request_scaled = result[
        "optimized_eager_request_fraction_scaled_estimate"
    ]
    assert request_scaled["gpu_ms"] == 15.0
    assert request_scaled["e2e_share_pct"] == 15.0
    recommended = result["optimized_recommended_empirical_span"]
    assert recommended["e2e_share_pct_low"] == 15.0
    assert recommended["e2e_share_pct_high"] == 15.0
    wide = result["optimized_assumption_span_including_uniform_flops"]
    assert wide["e2e_share_pct_low"] == 15.0
    assert wide["e2e_share_pct_high"] == 20.0
