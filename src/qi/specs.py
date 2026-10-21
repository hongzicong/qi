"""Public, model-independent v2 contracts. Importing these never initializes CUDA."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping
from uuid import uuid4

import numpy as np


class UnsupportedConfiguration(ValueError):
    """A requested combination has no implementation; fallback is never implicit."""


class NeedsPrepare(RuntimeError):
    """A request was not admitted by Engine.prepare."""


class QueueFull(RuntimeError):
    """The engine has reached its configured in-flight request limit."""


class StaleResult(RuntimeError):
    """The originating session has been reset or closed."""


@dataclass(frozen=True)
class ActionSchema:
    names: tuple[str, ...]
    units: tuple[str, ...]
    frame: str
    representation: str
    gripper: str
    interval_s: float

    def __post_init__(self):
        object.__setattr__(self, "names", tuple(self.names))
        object.__setattr__(self, "units", tuple(self.units))
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("Action dimensions must have unique names")
        if len(self.units) != len(self.names):
            raise ValueError("Specify one unit per action dimension")
        if not self.frame or not self.gripper:
            raise ValueError("Action frame and gripper encoding must be explicit")
        if self.representation not in {"absolute", "delta", "mixed"}:
            raise ValueError("representation must be absolute, delta or mixed")
        if not np.isfinite(self.interval_s) or self.interval_s <= 0:
            raise ValueError("Action interval must be finite and positive")


@dataclass(frozen=True)
class ModelSpec:
    family: str
    variant: str
    checkpoint: str
    action_schema: ActionSchema
    native_config: str | Mapping[str, Any] | None = None
    norm_stats: str | None = None
    assets: Mapping[str, str] = field(default_factory=dict)
    revision: str | None = None

    def __post_init__(self):
        if not all((self.family, self.variant, self.checkpoint)):
            raise ValueError("family, variant and checkpoint are required")


@dataclass(frozen=True)
class DeviceSpec:
    device: str = "cuda:0"
    target: str = "sm90"
    memory_budget_gb: float | None = None

    def __post_init__(self):
        if self.memory_budget_gb is not None and (
            not np.isfinite(self.memory_budget_gb) or self.memory_budget_gb <= 0
        ):
            raise ValueError("memory_budget_gb must be finite and positive")


@dataclass(frozen=True)
class PrecisionSpec:
    default: str = "bf16"
    overrides: Mapping[str, str] = field(default_factory=dict)
    scheme: str | None = None
    calibration: str | None = None
    group_size: int = 128
    fp4_encoding: str | None = None

    def __post_init__(self):
        for value in (self.default, *self.overrides.values()):
            if value not in {"bf16", "fp16", "fp32", "int4", "int8", "fp8", "fp4"}:
                raise ValueError(f"Unknown precision: {value}")
        if self.group_size <= 0:
            raise ValueError("group_size must be positive")
        if "fp4" in (self.default, *self.overrides.values()) and not self.fp4_encoding:
            raise ValueError("FP4 requires an explicit encoding, e.g. nvfp4")


@dataclass(frozen=True)
class PrecisionRegion:
    pattern: str
    storage: str
    activation: str
    accumulation: str
    output: str
    granularity: str
    kernel: str
    group_size: int | None = None
    scale_layout: str | None = None
    calibration: str | None = None
    version: int = 1


@dataclass(frozen=True)
class PrecisionPlan:
    regions: tuple[PrecisionRegion, ...]
    version: int = 1


@dataclass(frozen=True)
class ExecutionSpec:
    mode: str = "eager"
    graph_cache_budget: int = 8
    warmup: int = 1
    max_pending_requests: int = 16

    def __post_init__(self):
        if self.mode not in {"eager", "compile", "cuda_graph", "compile_graph"}:
            raise ValueError(f"Unknown execution mode: {self.mode}")
        if self.graph_cache_budget < 1 or self.warmup < 1 or self.max_pending_requests < 1:
            raise ValueError("Preparation and submission budgets must be positive")


@dataclass(frozen=True)
class ReuseSpec:
    name: str = "none"
    version: str = "1"
    parameters: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Observation:
    cameras: Mapping[str, Any]
    state: Any
    prompt: str = ""
    timestamp: float = 0.0
    sequence_id: str = "default"
    sequence: int = 0
    schema: str = "unspecified"
    context: Any = None
    context_mask: Any = None

    def __post_init__(self):
        if not self.cameras:
            raise ValueError("At least one named camera is required")
        if self.sequence < 0 or not np.isfinite(self.timestamp):
            raise ValueError("Invalid observation sequence or timestamp")
        if (self.context is None) != (self.context_mask is None):
            raise ValueError("context and context_mask must be supplied together")


@dataclass(frozen=True)
class InferenceRequest:
    observation: Observation
    mode: str = "action"
    sampler: Mapping[str, Any] = field(default_factory=dict)
    seed: int | None = 0
    noise: Any = None
    request_id: str = field(default_factory=lambda: uuid4().hex)

    def __post_init__(self):
        if self.mode not in {"action", "video", "joint"} or not self.request_id:
            raise ValueError("Invalid inference mode or request id")
        if self.noise is not None and self.seed is not None:
            raise ValueError("Specify either seed or explicit noise")


@dataclass(frozen=True)
class ActionChunk:
    values: np.ndarray
    schema: ActionSchema
    observation_sequence: int
    observation_sequence_id: str
    generation: int
    session_id: str = ""

    def __post_init__(self):
        values = np.array(self.values, dtype=np.float32, copy=True)
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != len(self.schema.names):
            raise ValueError("Actions must have shape [T, len(schema.names)]")
        if not np.isfinite(values).all():
            raise ValueError("Non-finite action")
        values.flags.writeable = False
        object.__setattr__(self, "values", values)


@dataclass(frozen=True)
class InferenceResult:
    request_id: str
    actions: ActionChunk | None = None
    video: Any = None
    precision: str = "bf16"
    execution: str = "eager"
    cache_stats: Mapping[str, Any] = field(default_factory=dict)
    timings: Mapping[str, float] = field(default_factory=dict)
    precision_plan: PrecisionPlan | None = None


@dataclass(frozen=True)
class Capability:
    feature: str
    status: str
    reason: str = ""

    def __post_init__(self):
        if self.status not in {"implemented", "validated", "unsupported"}:
            raise ValueError("Invalid capability status")


@dataclass(frozen=True)
class CapabilityReport:
    model: str
    device: str
    capabilities: tuple[Capability, ...]

    def require(self, feature: str):
        entry = next((c for c in self.capabilities if c.feature == feature), None)
        if entry is None or entry.status == "unsupported":
            raise UnsupportedConfiguration(
                f"{self.model}: {feature}: {entry.reason if entry else 'not registered'}"
            )
