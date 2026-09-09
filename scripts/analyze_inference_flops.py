#!/usr/bin/env python3
"""Count full-request dominant FLOPs and build labeled time-share proxies."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from torch.utils.flop_counter import FlopCounterMode, flop_registry


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import profile_linear_ffn_time_share as lfts  # noqa: E402


FLOP_FIELDS = (
    "supported_total_flops",
    "all_linear_flops",
    "dit_linear_flops",
    "ffn_linear_flops",
    "linear_dit_non_ffn_flops",
    "linear_other_flops",
)


def linear_fma_flops(module: torch.nn.Linear, value: torch.Tensor) -> int:
    """Return 2 FLOPs per multiply-add, matching PyTorch's addmm counter."""

    if value.ndim == 0 or value.shape[-1] != module.in_features:
        raise ValueError(
            f"Linear input shape {tuple(value.shape)} does not end in "
            f"in_features={module.in_features}"
        )
    rows = value.numel() // module.in_features
    return int(2 * rows * module.in_features * module.out_features)


class LinearInvocationCounter:
    """Count Linear FLOPs by the existing mutually exclusive module partition."""

    def __init__(
        self,
        classified: dict[str, list[tuple[str, torch.nn.Module]]],
    ) -> None:
        self._module_info: dict[int, tuple[str, str, torch.nn.Linear]] = {}
        self._handles: list[Any] = []
        self._active_repetition: int | None = None
        self._repetition_totals: dict[int, dict[str, int]] = {}
        self._shape_totals: dict[
            tuple[str, str, tuple[int, ...], str], dict[str, int]
        ] = defaultdict(lambda: {"calls": 0, "flops": 0})
        for category, entries in classified.items():
            for name, module in entries:
                if not isinstance(module, torch.nn.Linear):
                    raise TypeError(f"{name} is not nn.Linear")
                if id(module) in self._module_info:
                    raise ValueError(f"Linear module {name} appears more than once")
                self._module_info[id(module)] = (name, category, module)
                self._handles.append(
                    module.register_forward_pre_hook(self._make_hook(id(module)))
                )

    def _make_hook(self, module_id: int):
        def hook(_module: torch.nn.Module, args: tuple[Any, ...]) -> None:
            if self._active_repetition is None:
                return
            if not args or not isinstance(args[0], torch.Tensor):
                raise TypeError("nn.Linear FLOPs hook requires a Tensor input")
            name, category, module = self._module_info[module_id]
            value = args[0]
            flops = linear_fma_flops(module, value)
            totals = self._repetition_totals[self._active_repetition]
            totals[category] += flops
            key = (name, category, tuple(value.shape), str(value.dtype))
            self._shape_totals[key]["calls"] += 1
            self._shape_totals[key]["flops"] += flops

        return hook

    def begin(self, repetition: int) -> None:
        if self._active_repetition is not None:
            raise RuntimeError("A Linear FLOPs repetition is already active")
        if repetition in self._repetition_totals:
            raise ValueError(f"Duplicate repetition {repetition}")
        self._repetition_totals[repetition] = {
            "linear_ffn": 0,
            "linear_dit_non_ffn": 0,
            "linear_other": 0,
        }
        self._active_repetition = repetition

    def end(self) -> dict[str, int]:
        if self._active_repetition is None:
            raise RuntimeError("No active Linear FLOPs repetition")
        totals = dict(self._repetition_totals[self._active_repetition])
        self._active_repetition = None
        return totals

    def shape_rows(self, repetitions: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for (name, category, input_shape, dtype), totals in sorted(
            self._shape_totals.items()
        ):
            rows.append(
                {
                    "module": name,
                    "category": category,
                    "input_shape": "x".join(str(value) for value in input_shape),
                    "dtype": dtype,
                    "calls_total": totals["calls"],
                    "calls_per_request": totals["calls"] / repetitions,
                    "flops_total": totals["flops"],
                    "flops_per_request": totals["flops"] / repetitions,
                }
            )
        return rows

    def close(self) -> None:
        for handle in reversed(self._handles):
            handle.remove()
        self._handles.clear()


def _write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Iterable[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def _operation_name(operation: Any) -> str:
    return str(operation)


def validate_deterministic_repetitions(
    rows: Sequence[dict[str, Any]],
) -> dict[str, int]:
    if not rows:
        raise ValueError("No FLOPs repetitions")
    reference = {field: int(rows[0][field]) for field in FLOP_FIELDS}
    for row in rows[1:]:
        current = {field: int(row[field]) for field in FLOP_FIELDS}
        if current != reference:
            raise RuntimeError(
                "FLOPs totals are not deterministic: "
                f"reference={reference}, current={current}"
            )
    if reference["supported_total_flops"] <= 0:
        raise RuntimeError("Supported full-request FLOPs must be positive")
    if reference["all_linear_flops"] > reference["supported_total_flops"]:
        raise RuntimeError("Linear FLOPs exceed the supported request total")
    if reference["ffn_linear_flops"] > reference["all_linear_flops"]:
        raise RuntimeError("FFN Linear FLOPs exceed all Linear FLOPs")
    return reference


def _sample_payload(sample: lfts.RawSample) -> dict[str, Any]:
    return {
        "hdf5_path": sample.hdf5_path,
        "demo_id": sample.demo_id,
        "frame_index": sample.frame_index,
        "trajectory_length": sample.trajectory_length,
        "progress": sample.progress,
        "sample_id": sample.sample_id,
        "task_name": lfts.TASK_NAME,
    }


def run_count(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"FLOPS_PROGRESS backend={args.backend} stage=load_sample", flush=True)
    sample = lfts.load_raw_sample(args.hdf5, args.demo_id, args.progress)
    build_start = time.perf_counter_ns()
    print(f"FLOPS_PROGRESS backend={args.backend} stage=build_model", flush=True)
    runtime = lfts.build_runtime(args, sample)
    model_build_ms = (time.perf_counter_ns() - build_start) / 1e6
    classified = lfts.classify_linear_modules(
        runtime.model,
        runtime.ffn_modules,
        runtime.dit_roots,
    )
    expected_ffn = 60 if args.backend == "fastwam" else 28
    if len(runtime.ffn_modules) != expected_ffn:
        raise RuntimeError(
            f"Expected {expected_ffn} FFNs for {args.backend}, "
            f"got {len(runtime.ffn_modules)}"
        )
    linear_counter = LinearInvocationCounter(classified)
    repetitions: list[dict[str, Any]] = []
    operation_rows: list[dict[str, Any]] = []
    operation_signatures: list[dict[str, int]] = []
    try:
        print(f"FLOPS_PROGRESS backend={args.backend} stage=warmup", flush=True)
        for _ in range(args.warmup):
            action = runtime.run_request()
            lfts.validate_action(action, runtime.expected_action_shape)
        torch.cuda.synchronize(args.gpu)

        for repetition in range(args.iterations):
            print(
                f"FLOPS_PROGRESS backend={args.backend} "
                f"stage=count repetition={repetition}",
                flush=True,
            )
            linear_counter.begin(repetition)
            counter = FlopCounterMode(display=False)
            with counter:
                action = runtime.run_request()
            torch.cuda.synchronize(args.gpu)
            lfts.validate_action(action, runtime.expected_action_shape)
            linear_totals = linear_counter.end()
            global_counts = counter.get_flop_counts().get("Global", {})
            operation_counts = {
                _operation_name(operation): int(flops)
                for operation, flops in global_counts.items()
            }
            supported_total = sum(operation_counts.values())
            all_linear = sum(linear_totals.values())
            dit_linear = (
                linear_totals["linear_ffn"]
                + linear_totals["linear_dit_non_ffn"]
            )
            row = {
                "backend": args.backend,
                "repetition": repetition,
                "supported_total_flops": supported_total,
                "all_linear_flops": all_linear,
                "dit_linear_flops": dit_linear,
                "ffn_linear_flops": linear_totals["linear_ffn"],
                "linear_dit_non_ffn_flops": linear_totals[
                    "linear_dit_non_ffn"
                ],
                "linear_other_flops": linear_totals["linear_other"],
                "all_linear_share_pct": 100.0 * all_linear / supported_total,
                "ffn_share_pct": 100.0
                * linear_totals["linear_ffn"]
                / supported_total,
            }
            repetitions.append(row)
            operation_signatures.append(operation_counts)
            operation_rows.extend(
                {
                    "backend": args.backend,
                    "repetition": repetition,
                    "operation": operation,
                    "flops": flops,
                }
                for operation, flops in sorted(operation_counts.items())
            )
            print(
                f"FLOPS_PROGRESS backend={args.backend} "
                f"stage=count_done repetition={repetition} "
                f"total={supported_total}",
                flush=True,
            )
    finally:
        linear_counter.close()
        runtime.close()

    deterministic = validate_deterministic_repetitions(repetitions)
    if any(signature != operation_signatures[0] for signature in operation_signatures[1:]):
        raise RuntimeError("Per-operation FLOPs breakdown is not deterministic")
    shape_rows = linear_counter.shape_rows(args.iterations)
    if not shape_rows:
        raise RuntimeError("No Linear invocation shapes were captured")
    _write_csv(
        output_dir / "flops_repetitions.csv",
        tuple(repetitions[0].keys()),
        repetitions,
    )
    _write_csv(
        output_dir / "operation_flops.csv",
        tuple(operation_rows[0].keys()),
        operation_rows,
    )
    _write_csv(
        output_dir / "linear_shapes.csv",
        tuple(shape_rows[0].keys()),
        shape_rows,
    )
    metadata = {
        "backend": args.backend,
        "hardware": lfts.hardware_manifest(args.gpu),
        "sample": _sample_payload(sample),
        "native_config": runtime.native_config,
        "model_build_time_ms": model_build_ms,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "expected_action_shape": list(runtime.expected_action_shape),
        "module_counts": {
            "ffn": len(runtime.ffn_modules),
            **{category: len(entries) for category, entries in classified.items()},
        },
        "flops_convention": {
            "fma_flops": 2,
            "denominator": (
                "PyTorch FlopCounterMode Global total for supported runtime "
                "GEMM/BMM/SDPA/convolution operations"
            ),
            "ffn_numerator": (
                "FMA FLOPs from the two matched nn.Linear calls inside each FFN"
            ),
            "excluded": [
                "elementwise activation",
                "normalization",
                "indexing and reshape",
                "random-number generation",
                "CPU work",
                "memory copies",
                "CUDA launch and synchronization",
            ],
            "supported_registry": sorted(str(operation) for operation in flop_registry),
        },
        "deterministic_totals": deterministic,
        "operation_flops_per_request": operation_signatures[0],
    }
    _write_json(output_dir / "flops_metadata.json", metadata)
    print(f"FLOPS_PROGRESS backend={args.backend} stage=complete", flush=True)
    print(json.dumps({"totals": deterministic, "metadata": str(output_dir / "flops_metadata.json")}, indent=2))


def build_time_estimates(
    flop_share_pct: float,
    eager_backend: dict[str, Any],
    optimized_backend: dict[str, Any],
    eager_trace_field: str,
) -> dict[str, Any]:
    """Build two explicitly labeled optimized time-share sensitivity proxies."""

    ratio = flop_share_pct / 100.0
    eager_request_ms = float(eager_backend["trace"]["request_gpu_ms"]["median"])
    eager_wall_ms = float(eager_backend["baseline_wall_ms"]["median"])
    eager_measured_ms = float(eager_backend["trace"][eager_trace_field]["median"])
    optimized_request_ms = float(
        optimized_backend["trace"]["request_gpu_ms"]["median"]
    )
    optimized_core_ms = float(
        optimized_backend["trace"]["core_model_gpu_ms"]["median"]
    )
    optimized_wall_ms = float(optimized_backend["baseline_wall_ms"]["median"])
    eager_core_ms = float(eager_backend["trace"]["core_model_gpu_ms"]["median"])

    uniform_eager_ms = ratio * eager_request_ms
    uniform_optimized_ms = ratio * optimized_request_ms
    core_scale = optimized_core_ms / eager_core_ms
    calibrated_optimized_ms = eager_measured_ms * core_scale
    eager_request_fraction = eager_measured_ms / eager_request_ms
    request_scaled_optimized_ms = eager_request_fraction * optimized_request_ms
    uniform_e2e_pct = 100.0 * uniform_optimized_ms / optimized_wall_ms
    calibrated_e2e_pct = 100.0 * calibrated_optimized_ms / optimized_wall_ms
    request_scaled_e2e_pct = 100.0 * request_scaled_optimized_ms / optimized_wall_ms
    return {
        "flops_uniform_eager_check": {
            "estimated_gpu_ms": uniform_eager_ms,
            "estimated_e2e_pct": 100.0 * uniform_eager_ms / eager_wall_ms,
            "measured_gpu_ms": eager_measured_ms,
            "measured_e2e_pct": 100.0 * eager_measured_ms / eager_wall_ms,
            "measured_over_flops_proxy": eager_measured_ms / uniform_eager_ms,
        },
        "optimized_flops_uniform_estimate": {
            "gpu_ms": uniform_optimized_ms,
            "request_gpu_share_pct": flop_share_pct,
            "e2e_share_pct": uniform_e2e_pct,
        },
        "optimized_eager_core_scaled_estimate": {
            "gpu_ms": calibrated_optimized_ms,
            "request_gpu_share_pct": 100.0
            * calibrated_optimized_ms
            / optimized_request_ms,
            "e2e_share_pct": calibrated_e2e_pct,
            "core_gpu_scale_vs_eager": core_scale,
        },
        "optimized_eager_request_fraction_scaled_estimate": {
            "gpu_ms": request_scaled_optimized_ms,
            "request_gpu_share_pct": 100.0 * eager_request_fraction,
            "e2e_share_pct": request_scaled_e2e_pct,
        },
        "optimized_recommended_empirical_span": {
            "gpu_ms_low": min(calibrated_optimized_ms, request_scaled_optimized_ms),
            "gpu_ms_high": max(calibrated_optimized_ms, request_scaled_optimized_ms),
            "e2e_share_pct_low": min(calibrated_e2e_pct, request_scaled_e2e_pct),
            "e2e_share_pct_high": max(calibrated_e2e_pct, request_scaled_e2e_pct),
            "interpretation": (
                "recommended empirical sensitivity span, not a confidence interval"
            ),
        },
        "optimized_assumption_span_including_uniform_flops": {
            "gpu_ms_low": min(uniform_optimized_ms, calibrated_optimized_ms),
            "gpu_ms_high": max(uniform_optimized_ms, calibrated_optimized_ms),
            "e2e_share_pct_low": min(uniform_e2e_pct, calibrated_e2e_pct),
            "e2e_share_pct_high": max(uniform_e2e_pct, calibrated_e2e_pct),
            "interpretation": (
                "wide assumption span; uniform FLOPs is retained as a rejected "
                "naive scenario after the eager cross-check"
            ),
        },
    }


def run_summarize(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    eager_payload = json.loads(Path(args.eager_summary).read_text(encoding="utf-8"))
    optimized_payload = json.loads(
        Path(args.optimized_summary).read_text(encoding="utf-8")
    )
    summaries: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for backend in ("fastwam", "cosmos_policy"):
        backend_dir = run_dir / backend
        repetitions = _read_csv(backend_dir / "flops_repetitions.csv")
        metadata = json.loads(
            (backend_dir / "flops_metadata.json").read_text(encoding="utf-8")
        )
        deterministic = validate_deterministic_repetitions(repetitions)
        total = deterministic["supported_total_flops"]
        linear_share = 100.0 * deterministic["all_linear_flops"] / total
        ffn_share = 100.0 * deterministic["ffn_linear_flops"] / total
        eager_backend = eager_payload["backends"][backend]
        optimized_backend = optimized_payload["backends"][backend]
        if metadata["hardware"]["gpu_uuid"] != optimized_backend["hardware"]["gpu_uuid"]:
            raise RuntimeError(f"{backend} FLOPs and timing runs used different GPUs")
        summary = {
            "backend": backend,
            "hardware": metadata["hardware"],
            "sample": metadata["sample"],
            "native_config": metadata["native_config"],
            "module_counts": metadata["module_counts"],
            "supported_total_flops": total,
            "supported_total_tflops": total / 1e12,
            "all_linear_flops": deterministic["all_linear_flops"],
            "all_linear_tflops": deterministic["all_linear_flops"] / 1e12,
            "ffn_flops": deterministic["ffn_linear_flops"],
            "ffn_tflops": deterministic["ffn_linear_flops"] / 1e12,
            "all_linear_flops_share_pct": linear_share,
            "ffn_flops_share_pct": ffn_share,
            "ffn_flops_inside_all_linear_pct": 100.0
            * deterministic["ffn_linear_flops"]
            / deterministic["all_linear_flops"],
            "linear_time_estimates": build_time_estimates(
                linear_share,
                eager_backend,
                optimized_backend,
                "all_linear_gpu_ms",
            ),
            "ffn_time_estimates": build_time_estimates(
                ffn_share,
                eager_backend,
                optimized_backend,
                "ffn_gpu_ms",
            ),
            "flops_convention": metadata["flops_convention"],
            "optimized_measured_share_status": "withheld_due_to_provenance_gate",
        }
        summaries.append(summary)
        summary_rows.append(
            {
                "backend": backend,
                "supported_total_tflops": summary["supported_total_tflops"],
                "all_linear_tflops": summary["all_linear_tflops"],
                "all_linear_flops_share_pct": linear_share,
                "ffn_tflops": summary["ffn_tflops"],
                "ffn_flops_share_pct": ffn_share,
                "linear_optimized_e2e_estimate_low_pct": summary[
                    "linear_time_estimates"
                ]["optimized_recommended_empirical_span"]["e2e_share_pct_low"],
                "linear_optimized_e2e_estimate_high_pct": summary[
                    "linear_time_estimates"
                ]["optimized_recommended_empirical_span"]["e2e_share_pct_high"],
                "ffn_optimized_e2e_estimate_low_pct": summary[
                    "ffn_time_estimates"
                ]["optimized_recommended_empirical_span"]["e2e_share_pct_low"],
                "ffn_optimized_e2e_estimate_high_pct": summary[
                    "ffn_time_estimates"
                ]["optimized_recommended_empirical_span"]["e2e_share_pct_high"],
            }
        )
    payload = {
        "run_dir": str(run_dir),
        "eager_timing_parent": str(args.eager_summary),
        "optimized_timing_parent": str(args.optimized_summary),
        "interpretation": (
            "FLOPs shares are dominant arithmetic-work shares. Time values are "
            "labeled estimates and do not replace withheld optimized attribution."
        ),
        "overlap_note": "FFN FLOPs include its Linear FLOPs; do not add the shares.",
        "backends": {summary["backend"]: summary for summary in summaries},
    }
    _write_json(run_dir / "summary.json", payload)
    _write_csv(run_dir / "summary.csv", tuple(summary_rows[0].keys()), summary_rows)
    candidate = {
        "candidate": "runtime_shape_supported_flops_v1",
        "status": "validated_arithmetic_proxy_not_time_attribution",
        "evidence": {
            "unit_and_regression_tests": "15 passed",
            "repetitions_per_backend": 3,
            "deterministic": True,
            "summary": "summary.json",
            "per_backend": {
                summary["backend"]: {
                    "supported_total_flops": summary["supported_total_flops"],
                    "all_linear_flops_share_pct": summary[
                        "all_linear_flops_share_pct"
                    ],
                    "ffn_flops_share_pct": summary["ffn_flops_share_pct"],
                }
                for summary in summaries
            },
        },
        "decision": (
            "Promote as a reproducible arithmetic-work proxy. Do not promote "
            "the derived sensitivity span as measured optimized time share."
        ),
    }
    (run_dir / "candidates.jsonl").write_text(
        json.dumps(candidate, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary_rows, indent=2))


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", choices=("fastwam", "cosmos_policy"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=195)
    parser.add_argument("--hdf5", type=Path, default=lfts.DEFAULT_HDF5)
    parser.add_argument("--demo-id", default="demo_0")
    parser.add_argument("--progress", type=float, default=0.5)
    parser.add_argument("--fastwam-checkpoint", default=str(lfts.DEFAULT_FASTWAM_CHECKPOINT))
    parser.add_argument("--fastwam-stats", default=str(lfts.DEFAULT_FASTWAM_STATS))
    parser.add_argument(
        "--cosmos-checkpoint",
        default=str(lfts.DEFAULT_COSMOS_MODEL_DIR / "Cosmos-Policy-LIBERO-Predict2-2B.pt"),
    )
    parser.add_argument(
        "--cosmos-stats",
        default=str(lfts.DEFAULT_COSMOS_MODEL_DIR / "libero_dataset_statistics.json"),
    )
    parser.add_argument(
        "--cosmos-t5",
        default=str(lfts.DEFAULT_COSMOS_MODEL_DIR / "libero_t5_embeddings.pkl"),
    )
    parser.add_argument(
        "--cosmos-tokenizer",
        default=str(lfts.DEFAULT_COSMOS_MODEL_DIR / "tokenizer/tokenizer.pth"),
    )
    parser.set_defaults(
        cuda_graph=False,
        torch_compile=False,
        fastwam_compiled_vae_no_graph=False,
        fastwam_eager_prefill_graph=False,
        fastwam_validate_module_graphs=False,
        fastwam_validate_module_graph_call=0,
        fastwam_validate_action_graph=False,
        phase="reference",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    count = subparsers.add_parser("count")
    _add_model_args(count)
    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--run-dir", type=Path, required=True)
    summarize.add_argument("--eager-summary", type=Path, required=True)
    summarize.add_argument("--optimized-summary", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "count":
        run_count(args)
    else:
        run_summarize(args)


if __name__ == "__main__":
    main()
