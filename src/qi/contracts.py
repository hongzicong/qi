"""Model-independent contracts for world-action-model inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Awaitable, Mapping, Protocol, Sequence, runtime_checkable
from uuid import uuid4

import numpy as np


class InferenceMode(str, Enum):
    ACTION = "action"
    VIDEO = "video"
    JOINT = "joint"


class ArtifactModality(str, Enum):
    ACTION = "action"
    VIDEO = "video"


def _freeze_mapping(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return MappingProxyType(dict(value or {}))


@dataclass(frozen=True)
class WAMCapabilities:
    modes: frozenset[InferenceMode]
    expert_cache: bool = False
    cuda_graph: bool = False
    torch_compile: bool = False
    on_device_output: bool = False

    def __post_init__(self) -> None:
        normalized = frozenset(InferenceMode(mode) for mode in self.modes)
        if not normalized:
            raise ValueError("WAMCapabilities.modes must not be empty.")
        object.__setattr__(self, "modes", normalized)

    def supports(self, mode: InferenceMode | str) -> bool:
        return InferenceMode(mode) in self.modes


@dataclass(frozen=True)
class ModelProfile:
    adapter: str
    family: str
    variant: str
    model_id: str | None = None
    checkpoint: str | None = None
    revision: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("adapter", "family", "variant"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"ModelProfile.{name} must not be empty.")
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))


@dataclass(frozen=True)
class ObservationBundle:
    """One inference observation.

    Exactly one visual representation is required: either named raw camera
    images or an already assembled rollout condition frame.
    """

    cameras: Mapping[str, Any] | None = None
    condition_frame: Any | None = None
    state: Any | None = None
    prompt: str | None = None
    context: Any | None = None
    context_mask: Any | None = None
    sequence_id: str | None = None
    source: str | None = None
    frame_index: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        has_cameras = self.cameras is not None
        has_frame = self.condition_frame is not None
        if has_cameras == has_frame:
            raise ValueError(
                "ObservationBundle requires exactly one of cameras or condition_frame."
            )
        if has_cameras:
            cameras = dict(self.cameras or {})
            if not cameras:
                raise ValueError("ObservationBundle.cameras must not be empty.")
            object.__setattr__(self, "cameras", MappingProxyType(cameras))
        if (self.context is None) != (self.context_mask is None):
            raise ValueError("context and context_mask must be provided together.")
        if self.frame_index is not None and self.frame_index < 0:
            raise ValueError("frame_index must be non-negative.")
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))


@dataclass(frozen=True)
class InferenceOptions:
    action_horizon: int | None = None
    num_video_frames: int | None = None
    num_inference_steps: int = 20
    seed: int | None = None
    rand_device: str = "cpu"
    negative_prompt: str | None = None
    text_cfg_scale: float = 1.0
    action_cfg_scale: float = 1.0
    sigma_shift: float | None = None
    tiled: bool = False
    expert_cache: bool = False
    expert_cache_reuse_steps: int = 1
    expert_cache_warmup_steps: int = 1
    expert_cache_cooldown_steps: int = 1
    cuda_graph: bool | None = None
    return_on_device: bool = False
    time_inference: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.action_horizon is not None and self.action_horizon <= 0:
            raise ValueError("action_horizon must be positive.")
        if self.num_video_frames is not None and self.num_video_frames <= 0:
            raise ValueError("num_video_frames must be positive.")
        if self.num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive.")
        for name in (
            "expert_cache_reuse_steps",
            "expert_cache_warmup_steps",
            "expert_cache_cooldown_steps",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative.")
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))


@dataclass(frozen=True)
class WAMRequest:
    observation: ObservationBundle
    mode: InferenceMode
    options: InferenceOptions = field(default_factory=InferenceOptions)
    request_id: str = field(default_factory=lambda: uuid4().hex)
    source: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", InferenceMode(self.mode))
        if not self.request_id:
            raise ValueError("request_id must not be empty.")
        if self.source is None:
            object.__setattr__(self, "source", self.observation.source)
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))


@dataclass(frozen=True)
class PredictionArtifact:
    modality: ArtifactModality
    payload: Any
    request_id: str
    model_profile: ModelProfile
    sequence_id: str | None = None
    source: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "modality", ArtifactModality(self.modality))
        if not self.request_id:
            raise ValueError("PredictionArtifact.request_id must not be empty.")
        if self.payload is None:
            raise ValueError("PredictionArtifact.payload must not be None.")
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))
        if self.modality is ArtifactModality.ACTION:
            self._validate_action()

    def _validate_action(self) -> None:
        shape = tuple(getattr(self.payload, "shape", ()))
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
            raise ValueError(
                f"Action artifact payload must have shape [T,D], got {shape}."
            )
        dtype = str(getattr(self.payload, "dtype", ""))
        if "float32" not in dtype:
            raise ValueError(
                f"Action artifact payload must be float32, got {dtype or type(self.payload)}."
            )

        # A CUDA finite check would add an implicit synchronization to the hot
        # path. The adapter marks device artifacts and they are checked after
        # the caller's planned D2H copy. CPU artifacts are validated eagerly.
        if bool(getattr(self.payload, "is_cuda", False)):
            return
        array = np.asarray(self.payload)
        if not bool(np.isfinite(array).all()):
            raise ValueError("Action artifact payload contains non-finite values.")


@dataclass(frozen=True)
class ResourceSpec:
    device: str = "cuda"
    dtype: str = "bf16"
    memory_budget_gb: float | None = None
    cuda_graph: bool = True
    torch_compile: bool = False

    def __post_init__(self) -> None:
        dtype = self.dtype.strip().lower()
        aliases = {
            "no": "fp32",
            "float32": "fp32",
            "torch.float32": "fp32",
            "float16": "fp16",
            "torch.float16": "fp16",
            "bfloat16": "bf16",
            "torch.bfloat16": "bf16",
        }
        dtype = aliases.get(dtype, dtype)
        if dtype not in {"fp32", "fp16", "bf16"}:
            raise ValueError(f"Unsupported resource dtype: {self.dtype}")
        if self.memory_budget_gb is not None and self.memory_budget_gb <= 0:
            raise ValueError("memory_budget_gb must be positive.")
        object.__setattr__(self, "dtype", dtype)


@runtime_checkable
class WAMAdapter(Protocol):
    @property
    def capabilities(self) -> WAMCapabilities: ...

    @property
    def profile(self) -> ModelProfile: ...

    def infer(self, request: WAMRequest) -> Sequence[PredictionArtifact]: ...

    def close(self) -> None: ...


@runtime_checkable
class WAMExecutor(Protocol):
    def infer(self, request: WAMRequest) -> Awaitable[Sequence[PredictionArtifact]]: ...
