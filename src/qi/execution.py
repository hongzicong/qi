"""Synchronous WAM orchestration and device-resource lifecycle."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import Enum
from threading import RLock
from typing import Any

from qi.contracts import (
    ArtifactModality,
    ModelProfile,
    PredictionArtifact,
    ResourceSpec,
    WAMAdapter,
    WAMCapabilities,
    WAMRequest,
)


class UnsupportedInferenceModeError(ValueError):
    pass


class WorkerClosedError(RuntimeError):
    pass


class ResourceBudgetExceededError(RuntimeError):
    pass


AdapterFactory = Callable[..., WAMAdapter]


class AdapterRegistry:
    def __init__(self) -> None:
        self._factories: dict[str, AdapterFactory] = {}
        self._lock = RLock()

    def register(
        self,
        name: str,
        factory: AdapterFactory,
        *,
        replace: bool = False,
    ) -> None:
        key = self._normalize_name(name)
        with self._lock:
            if key in self._factories and not replace:
                raise KeyError(f"Adapter {key!r} is already registered.")
            self._factories[key] = factory

    def create(self, name: str, *, resource_spec: ResourceSpec, **kwargs: Any) -> WAMAdapter:
        key = self._normalize_name(name)
        with self._lock:
            try:
                factory = self._factories[key]
            except KeyError as exc:
                available = ", ".join(sorted(self._factories)) or "<none>"
                raise KeyError(
                    f"Unknown adapter {key!r}. Registered adapters: {available}."
                ) from exc
        return factory(resource_spec=resource_spec, **kwargs)

    def names(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._factories))

    @staticmethod
    def _normalize_name(name: str) -> str:
        key = str(name).strip().lower()
        if not key:
            raise ValueError("Adapter name must not be empty.")
        return key


class WorkerState(str, Enum):
    READY = "ready"
    CLOSED = "closed"


class DeviceWorker:
    """Owns one loaded adapter and serializes access to its device resources."""

    def __init__(self, adapter: WAMAdapter, resource_spec: ResourceSpec) -> None:
        self._adapter = adapter
        self._resource_spec = resource_spec
        self._state = WorkerState.READY
        self._lock = RLock()
        self._check_memory_budget()

    @classmethod
    def load(
        cls,
        registry: AdapterRegistry,
        adapter_name: str,
        resource_spec: ResourceSpec,
        **adapter_kwargs: Any,
    ) -> "DeviceWorker":
        adapter = registry.create(
            adapter_name,
            resource_spec=resource_spec,
            **adapter_kwargs,
        )
        try:
            return cls(adapter, resource_spec)
        except Exception:
            adapter.close()
            raise

    @property
    def capabilities(self) -> WAMCapabilities:
        return self._adapter.capabilities

    @property
    def profile(self) -> ModelProfile:
        return self._adapter.profile

    @property
    def resource_spec(self) -> ResourceSpec:
        return self._resource_spec

    @property
    def state(self) -> WorkerState:
        return self._state

    def infer(self, request: WAMRequest) -> Sequence[PredictionArtifact]:
        with self._lock:
            if self._state is WorkerState.CLOSED:
                raise WorkerClosedError("DeviceWorker is closed.")
            return self._adapter.infer(request)

    def close(self) -> None:
        with self._lock:
            if self._state is WorkerState.CLOSED:
                return
            self._state = WorkerState.CLOSED
            self._adapter.close()

    def _check_memory_budget(self) -> None:
        budget = self._resource_spec.memory_budget_gb
        if budget is None or not self._resource_spec.device.startswith("cuda"):
            return
        try:
            import torch

            device = torch.device(self._resource_spec.device)
            allocated_gb = torch.cuda.memory_allocated(device) / (1024**3)
        except Exception:
            return
        if allocated_gb > budget:
            raise ResourceBudgetExceededError(
                f"Adapter allocated {allocated_gb:.2f} GiB on "
                f"{self._resource_spec.device}, exceeding the "
                f"{budget:.2f} GiB budget."
            )


class WAMRunner:
    def __init__(self, worker: DeviceWorker) -> None:
        self._worker = worker

    @property
    def capabilities(self) -> WAMCapabilities:
        return self._worker.capabilities

    @property
    def model_profile(self) -> ModelProfile:
        return self._worker.profile

    @property
    def resource_spec(self) -> ResourceSpec:
        return self._worker.resource_spec

    def infer(self, request: WAMRequest) -> tuple[PredictionArtifact, ...]:
        if not self.capabilities.supports(request.mode):
            supported = ", ".join(sorted(mode.value for mode in self.capabilities.modes))
            raise UnsupportedInferenceModeError(
                f"Model {self.model_profile.variant!r} does not support "
                f"{request.mode.value!r}; supported modes: {supported}."
            )
        artifacts = tuple(self._worker.infer(request))
        self._validate_artifacts(request, artifacts)
        return artifacts

    def close(self) -> None:
        self._worker.close()

    def __enter__(self) -> "WAMRunner":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def _validate_artifacts(
        self,
        request: WAMRequest,
        artifacts: tuple[PredictionArtifact, ...],
    ) -> None:
        if not artifacts:
            raise ValueError("Adapter returned no prediction artifacts.")
        for artifact in artifacts:
            if artifact.request_id != request.request_id:
                raise ValueError(
                    "Adapter returned an artifact for a different request: "
                    f"{artifact.request_id!r} != {request.request_id!r}."
                )
            if artifact.model_profile != self.model_profile:
                raise ValueError("Adapter returned an artifact with a different model profile.")
            if artifact.sequence_id != request.observation.sequence_id:
                raise ValueError("Adapter did not preserve observation sequence_id.")
            if artifact.source != request.source:
                raise ValueError("Adapter did not preserve request source.")

        modalities = {artifact.modality for artifact in artifacts}
        required = {
            "action": {ArtifactModality.ACTION},
            "video": {ArtifactModality.VIDEO},
            "joint": {ArtifactModality.ACTION, ArtifactModality.VIDEO},
        }[request.mode.value]
        missing = required - modalities
        if missing:
            names = ", ".join(sorted(item.value for item in missing))
            raise ValueError(f"Adapter response is missing required artifacts: {names}.")


default_adapter_registry = AdapterRegistry()
