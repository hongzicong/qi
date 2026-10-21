"""Plugin boundaries. Implementations may use PyTorch, CUDA or isolated workers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

from qi.specs import (
    ActionChunk, CapabilityReport, DeviceSpec, InferenceRequest, ModelSpec,
    Observation, PrecisionSpec, ReuseSpec,
)


@dataclass(frozen=True)
class TokenLayout:
    modality_ranges: Mapping[str, tuple[int, int]]
    original_positions: Any
    signature: str


@dataclass(frozen=True)
class ForwardContext:
    chunk_id: str
    step: int
    cfg_branch: str
    stage: str
    layout: TokenLayout


@dataclass(frozen=True)
class PredictionContext:
    forward: ForwardContext
    stage: str  # branch_prediction or guided_velocity_before_solver


@dataclass(frozen=True)
class ReuseDecision:
    mode: str = "dense"
    indices: Any = None
    cache_references: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OpSpec:
    name: str
    shape: tuple[int, ...]
    precision: str
    target: str
    return_lse: bool = False
    return_qk: bool = False


class PreparedOp(Protocol):
    def enqueue(self, inputs: Any, outputs: Any, stream: Any) -> None: ...


class KernelProvider(Protocol):
    def supports(self, op_spec: OpSpec) -> bool: ...
    def prepare(self, op_spec: OpSpec) -> PreparedOp: ...


class HardwareBackend(Protocol):
    def probe(self, spec: DeviceSpec) -> Any: ...
    def capabilities(self) -> CapabilityReport: ...
    def create_context(self, spec: DeviceSpec) -> Any: ...


class Quantizer(Protocol):
    def calibrate(self, model: Any, samples: Sequence[Any]) -> Any: ...
    def pack_weights(self, model: Any, calibration: Any) -> Any: ...
    def validate(self, packed: Any, reference: Any) -> Mapping[str, float]: ...


class ExecutionBackend(Protocol):
    def prepare(self, operation: Any, examples: Sequence[Any]) -> None: ...
    def enqueue(self, inputs: Any) -> Any: ...
    def synchronize(self) -> None: ...
    def close(self) -> None: ...


class BoundReuseStrategy(Protocol):
    def begin_chunk(self, context: Any) -> None: ...
    def plan_forward(self, context: ForwardContext) -> ReuseDecision: ...
    def observe(self, event: Any) -> None: ...
    def merge_prediction(self, context: PredictionContext, prediction: Any) -> Any: ...
    def end_chunk(self, outcome: Any) -> None: ...
    def reset(self) -> None: ...


class ReuseStrategy(Protocol):
    def supports(self, model: ModelSpec, spec: ReuseSpec) -> bool: ...
    def bind(self, pipeline: Any, spec: ReuseSpec) -> BoundReuseStrategy: ...


@dataclass
class PipelineOutput:
    actions: Any = None  # denormalized CPU float32[T,D]
    video: Any = None
    cache_stats: Mapping[str, Any] = field(default_factory=dict)


class ModelPipeline(Protocol):
    def prepare(self, requests: Sequence[InferenceRequest]) -> None: ...
    def run(self, request: InferenceRequest, session_id: str) -> PipelineOutput: ...
    def reset_session(self, session_id: str) -> None: ...
    def close(self) -> None: ...


class ModelAdapter(Protocol):
    def describe(self, model: ModelSpec, device: DeviceSpec) -> CapabilityReport: ...
    def validate(self, model: ModelSpec, device: DeviceSpec, precision: PrecisionSpec, execution: Any, reuse: ReuseSpec) -> None: ...
    def load_weights(self, model: ModelSpec, device: DeviceSpec, precision: PrecisionSpec, *, execution: Any = None, reuse: ReuseSpec | None = None) -> Any: ...
    def preprocess(self, observation: Observation) -> Any: ...
    def build_pipeline(self, **specs: Any) -> ModelPipeline: ...
    def postprocess(self, output: Any) -> PipelineOutput: ...


class EnvironmentAdapter(Protocol):
    def encode_observation(self, observation: Mapping[str, Any]) -> Observation: ...
    def decode_action(self, chunk: ActionChunk) -> Any: ...


class ObservationSource(Protocol):
    def read(self) -> Mapping[str, Any] | None: ...


class ActionSink(Protocol):
    def write(self, action: Any) -> None: ...
    def stop(self) -> None: ...
