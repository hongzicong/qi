from __future__ import annotations

import importlib.util
import contextlib
from pathlib import Path
import sys

import numpy as np
import pytest
import torch


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts/profile_linear_ffn_time_share.py"
)
SPEC = importlib.util.spec_from_file_location(
    "profile_linear_ffn_time_share",
    SCRIPT_PATH,
)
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


class TinyDiT(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_projection = torch.nn.Linear(4, 4)
        self.ffn = TinyFFN()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.ffn(self.input_projection(value))


class TinyPolicy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = torch.nn.Linear(4, 4)
        self.dit = TinyDiT()


def _synthetic_rows(
    *,
    request_ns: float = 100_000_000,
    core_ns: float = 80_000_000,
) -> list[dict]:
    values = {
        "request": request_ns,
        "core_model": core_ns,
        "ffn": 30_000_000,
        "linear_ffn": 25_000_000,
        "linear_dit_non_ffn": 20_000_000,
        "linear_other": 5_000_000,
    }
    return [
        {
            "nvtx_range": f"LFTS|r000|{category}",
            "total_time_ns": value,
            "kernel_instances": 1,
            "kernel_name": "kernel",
        }
        for category, value in values.items()
    ]


def test_classify_linear_modules_partitions_all_linears() -> None:
    model = TinyPolicy()
    classified = MODULE.classify_linear_modules(
        model,
        [("dit.ffn", model.dit.ffn)],
        [("dit", model.dit)],
    )

    assert [name for name, _ in classified["linear_ffn"]] == [
        "dit.ffn.layer1",
        "dit.ffn.layer2",
    ]
    assert [name for name, _ in classified["linear_dit_non_ffn"]] == [
        "dit.input_projection"
    ]
    assert [name for name, _ in classified["linear_other"]] == ["encoder"]
    all_ids = [
        id(module)
        for entries in classified.values()
        for _, module in entries
    ]
    assert len(all_ids) == len(set(all_ids)) == 4


def test_parse_nsys_csv_ignores_unrelated_ranges() -> None:
    text = """Generating report...
"NVTX Range","Style","PID","TID","NVTX Inst","Kern Inst","Total Time (ns)","Avg (ns)","Kernel Name"
"unrelated","PushPop","1","1","1","1","99","99","other"
"LFTS|r000|request","PushPop","1","1","1","2","12,000","6000","gemm"
"""
    rows = MODULE.parse_nsys_nvtx_kernel_csv(text)
    assert rows == [
        {
            "nvtx_range": "LFTS|r000|request",
            "total_time_ns": 12000.0,
            "kernel_instances": 2,
            "kernel_name": "gemm",
        }
    ]


def test_aggregate_trace_rows_computes_overlapping_shares() -> None:
    rows = _synthetic_rows()
    rows.append(
        {
            "nvtx_range": "LFTS|r000|linear_ffn",
            "total_time_ns": 1_000_000,
            "kernel_instances": 2,
            "kernel_name": "second-gemm",
        }
    )
    metric = MODULE.aggregate_trace_rows(rows, expected_iterations=1)[0]

    assert metric["linear_ffn_gpu_ms"] == pytest.approx(26.0)
    assert metric["all_linear_gpu_ms"] == pytest.approx(51.0)
    assert metric["dit_linear_gpu_ms"] == pytest.approx(46.0)
    assert metric["dit_linear_over_core_pct"] == pytest.approx(57.5)
    assert metric["ffn_over_request_pct"] == pytest.approx(30.0)
    assert metric["request_kernel_instances"] == 1


def test_aggregate_rejects_missing_category() -> None:
    rows = [
        row
        for row in _synthetic_rows()
        if not row["nvtx_range"].endswith("linear_ffn")
    ]
    with pytest.raises(ValueError, match="missing categories"):
        MODULE.aggregate_trace_rows(rows, expected_iterations=1)


def test_aggregate_rejects_impossible_numerator() -> None:
    rows = _synthetic_rows(core_ns=40_000_000)
    with pytest.raises(ValueError, match="DiT Linear time exceeds"):
        MODULE.aggregate_trace_rows(rows, expected_iterations=1)


def test_validate_action_checks_shape_and_finiteness() -> None:
    MODULE.validate_action(np.zeros((32, 7), dtype=np.float32), (32, 7))
    with pytest.raises(RuntimeError, match="shape"):
        MODULE.validate_action(np.zeros((16, 7), dtype=np.float32), (32, 7))
    action = np.zeros((32, 7), dtype=np.float32)
    action[0, 0] = np.nan
    with pytest.raises(RuntimeError, match="NaN"):
        MODULE.validate_action(action, (32, 7))


def test_summarize_series_reports_quartiles() -> None:
    summary = MODULE.summarize_series([1.0, 2.0, 3.0, 4.0])
    assert summary["median"] == pytest.approx(2.5)
    assert summary["p25"] == pytest.approx(1.75)
    assert summary["p75"] == pytest.approx(3.25)


def test_module_cuda_graph_managers_replay_after_first_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qi.models.wan22.fastwam import (
        CUDAGraphManager,
        PrefillCUDAGraphManager,
        VaeEncodeCUDAGraphManager,
    )

    class FakeStream:
        def wait_stream(self, _other: object) -> None:
            return None

        def synchronize(self) -> None:
            return None

    class FakeGraph:
        def __init__(self) -> None:
            self.replay_calls = 0

        def replay(self) -> None:
            self.replay_calls += 1

        def reset(self) -> None:
            return None

    created_graphs: list[FakeGraph] = []

    def make_graph() -> FakeGraph:
        graph = FakeGraph()
        created_graphs.append(graph)
        return graph

    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    monkeypatch.setattr(torch.cuda, "current_stream", FakeStream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", make_graph)
    monkeypatch.setattr(
        torch.cuda, "graph", lambda _graph: contextlib.nullcontext()
    )

    vae_manager = VaeEncodeCUDAGraphManager(
        lambda videos, **_kwargs: torch.stack(videos), torch.device("cpu")
    )
    vae_manager.capture(
        image=torch.ones(1, 2),
        tiled=False,
        tile_size=(34, 34),
        tile_stride=(18, 16),
    )

    prefill_manager = PrefillCUDAGraphManager(
        lambda **kwargs: [
            {
                "k": kwargs["video_tokens"] + 1,
                "v": kwargs["video_tokens"] + 2,
            }
        ]
    )
    prefill_manager.capture(
        video_tokens=torch.ones(1, 2, 3),
        video_freqs=torch.ones(2, 1, 1),
        video_t_mod=torch.ones(1, 2, 3),
        video_context_payload={
            "context": torch.ones(1, 1, 3),
            "mask": torch.ones(1, 2, 1, dtype=torch.bool),
        },
        video_attention_mask=torch.ones(2, 2, dtype=torch.bool),
    )

    action_manager = CUDAGraphManager(
        lambda **kwargs: kwargs["action_tokens"] + 1
    )
    action_manager.update_persistent(
        context=torch.ones(1, 1, 3),
        context_mask=torch.ones(1, 1, dtype=torch.bool),
        video_kv_cache=[
            {"k": torch.ones(1, 2, 3), "v": torch.ones(1, 2, 3)}
        ],
        attention_mask=torch.ones(4, 4, dtype=torch.bool),
        video_seq_len=2,
    )
    action_manager.capture(
        action_pre={
            "tokens": torch.ones(1, 2, 3),
            "freqs": torch.ones(2, 1, 1),
            "t_mod": torch.ones(1, 2, 3),
            "context": torch.ones(1, 1, 3),
            "context_mask": torch.ones(1, 1, dtype=torch.bool),
        },
        attention_mask=torch.ones(4, 4, dtype=torch.bool),
        video_seq_len=2,
    )

    assert [graph.replay_calls for graph in created_graphs] == [1, 1, 1]


def test_parse_and_summarize_cuda_api_counts_graph_separately() -> None:
    text = """Generating report...
Time (%),Total Time (ns),Num Calls,Avg (ns),Name
50.0,"2,000",20,100.0,cudaLaunchKernel
25.0,"1,000",5,200.0,cuLaunchKernelEx
25.0,"1,000",2,500.0,cudaGraphLaunch_v10000
"""
    rows = MODULE.parse_nsys_cuda_api_csv(text)
    summary = MODULE.summarize_cuda_api(rows, iterations=2)

    assert summary["graph_launch_calls_per_request"] == pytest.approx(1.0)
    assert summary["ordinary_kernel_launch_calls_per_request"] == pytest.approx(
        12.5
    )
    assert summary["graph_launch_api_ms_per_request"] == pytest.approx(0.0005)


def test_aggregate_optimized_trace_rows_requires_request_and_core() -> None:
    rows = [
        {
            "nvtx_range": "LFTS|r000|request",
            "total_time_ns": 10_000_000,
            "kernel_instances": 10,
            "kernel_name": "kernel",
        },
        {
            "nvtx_range": "LFTS|r000|core_model",
            "total_time_ns": 6_000_000,
            "kernel_instances": 6,
            "kernel_name": "kernel",
        },
    ]
    metric = MODULE.aggregate_optimized_trace_rows(rows, 1)[0]

    assert metric["request_gpu_ms"] == pytest.approx(10.0)
    assert metric["core_model_gpu_ms"] == pytest.approx(6.0)
    assert metric["core_over_request_pct"] == pytest.approx(60.0)


def test_provenance_gate_withholds_subthreshold_coverage() -> None:
    rows = []
    for category in ("request", "core_model"):
        rows.extend(
            [
                {
                    "nvtx_range": f"LFTS|r000|{category}",
                    "total_time_ns": 4_000_000,
                    "kernel_instances": 1,
                    "kernel_name": "triton_poi_fused_test_0",
                },
                {
                    "nvtx_range": f"LFTS|r000|{category}",
                    "total_time_ns": 6_000_000,
                    "kernel_instances": 1,
                    "kernel_name": "external_gemm",
                },
            ]
        )
    summary, audit = MODULE.audit_provenance_coverage(
        rows, {"triton_poi_fused_test_0"}, 1
    )

    assert summary["categories"]["request"][
        "strict_compiler_name_coverage_pct"
    ]["median"] == pytest.approx(40.0)
    assert summary["coverage_pass"] is False
    assert summary["shares_published"] is False
    assert len(audit) == 4
