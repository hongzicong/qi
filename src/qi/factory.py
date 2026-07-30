"""Public runner construction and contract exports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from qi.contracts import (
    ArtifactModality,
    InferenceMode,
    InferenceOptions,
    ModelProfile,
    ObservationBundle,
    PredictionArtifact,
    ResourceSpec,
    WAMAdapter,
    WAMCapabilities,
    WAMExecutor,
    WAMRequest,
)
from qi.execution import (
    AdapterRegistry,
    DeviceWorker,
    WAMRunner,
    default_adapter_registry,
)


def _ensure_builtin_adapters(registry: AdapterRegistry) -> None:
    if "fastwam" in registry.names():
        return
    from qi.adapters.fastwam import build_fastwam_adapter

    registry.register("fastwam", build_fastwam_adapter)


def create_runner(
    *,
    ckpt: str,
    dataset_stats: str,
    adapter: str = "fastwam",
    device: str = "cuda",
    mixed_precision: str = "bf16",
    memory_budget_gb: float | None = None,
    cuda_graph: bool = True,
    torch_compile: bool = False,
    config_dir: str = "configs",
    task: str = "real_cleaning_uncond_3cam_384_1e-4",
    cfg: DictConfig | None = None,
    load_text_encoder: bool = True,
    context_cache_dir: str | Path | None = None,
    registry: AdapterRegistry | None = None,
    **adapter_kwargs: Any,
) -> WAMRunner:
    """Load one WAM adapter and return its synchronous runner."""

    resource_spec = ResourceSpec(
        device=device,
        dtype=mixed_precision,
        memory_budget_gb=memory_budget_gb,
        cuda_graph=cuda_graph,
        torch_compile=torch_compile,
    )
    selected_registry = registry or default_adapter_registry
    if registry is None:
        _ensure_builtin_adapters(selected_registry)
    worker = DeviceWorker.load(
        selected_registry,
        adapter,
        resource_spec,
        ckpt=ckpt,
        dataset_stats=dataset_stats,
        cfg=cfg,
        config_dir=config_dir,
        task=task,
        load_text_encoder=load_text_encoder,
        context_cache_dir=context_cache_dir,
        **adapter_kwargs,
    )
    return WAMRunner(worker)


__all__ = [
    "AdapterRegistry",
    "ArtifactModality",
    "DeviceWorker",
    "InferenceMode",
    "InferenceOptions",
    "ModelProfile",
    "ObservationBundle",
    "PredictionArtifact",
    "ResourceSpec",
    "WAMAdapter",
    "WAMCapabilities",
    "WAMExecutor",
    "WAMRequest",
    "WAMRunner",
    "create_runner",
]
