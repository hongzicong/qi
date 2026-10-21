"""Qi WAM inference API. Model dependencies load lazily."""
from qi.engine import Engine, InferenceHandle, InferenceSession
from qi.specs import (
    ActionChunk, ActionSchema, Capability, CapabilityReport, DeviceSpec,
    ExecutionSpec, InferenceRequest, InferenceResult, ModelSpec, NeedsPrepare,
    Observation, PrecisionPlan, PrecisionRegion, PrecisionSpec, ReuseSpec,
    QueueFull, StaleResult, UnsupportedConfiguration,
)

__all__ = [
    "Engine", "InferenceHandle", "InferenceSession", "ActionChunk", "ActionSchema",
    "Capability", "CapabilityReport", "DeviceSpec", "ExecutionSpec", "InferenceRequest",
    "InferenceResult", "ModelSpec", "NeedsPrepare", "Observation", "PrecisionPlan",
    "PrecisionRegion", "PrecisionSpec", "ReuseSpec", "QueueFull", "StaleResult", "UnsupportedConfiguration",
]


def __getattr__(name):
    # Existing research callers remain available during numerical migration.
    if name not in {"AdapterRegistry", "ArtifactModality", "DeviceWorker", "InferenceMode",
                    "InferenceOptions", "ModelProfile", "ObservationBundle", "PredictionArtifact",
                    "ResourceSpec", "WAMAdapter", "WAMCapabilities", "WAMExecutor", "WAMRequest",
                    "WAMRunner", "create_runner"}:
        raise AttributeError(name)
    import importlib
    factory = importlib.import_module("qi.factory")
    if name in factory.__all__:
        return getattr(factory, name)
    raise AttributeError(name)
