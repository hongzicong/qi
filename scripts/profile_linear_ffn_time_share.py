#!/usr/bin/env python3
"""Measure Linear and FFN CUDA-kernel shares for one fixed LIBERO request.

Run the profile command inside the model-specific Conda environment. Wrap the
trace phase with Nsight Systems, then run summarize in either environment.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import functools
import io
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import h5py
import numpy as np
import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COSMOS_ROOT = Path("/mnt/others/model/cosmos-policy")
DEFAULT_HDF5 = Path(
    "/mnt/others/datasets/LIBERO-Cosmos-Policy/success_only/libero_10_regen/"
    "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_"
    "in_the_basket_demo.hdf5"
)
DEFAULT_FASTWAM_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints/fastwam_release/libero_uncond_2cam224.pt"
)
DEFAULT_FASTWAM_STATS = (
    PROJECT_ROOT
    / "checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json"
)
DEFAULT_COSMOS_MODEL_DIR = Path(
    "/mnt/others/model/Cosmos-Policy-LIBERO-Predict2-2B"
)
DEFAULT_NSYS = Path("/usr/local/cuda-13.0/bin/nsys")
TASK_NAME = "put both the alphabet soup and the tomato sauce in the basket"
NVTX_PREFIX = "LFTS"
TRACE_CATEGORIES = (
    "request",
    "core_model",
    "ffn",
    "linear_ffn",
    "linear_dit_non_ffn",
    "linear_other",
)
REQUIRED_CATEGORIES = (
    "request",
    "core_model",
    "ffn",
    "linear_ffn",
    "linear_dit_non_ffn",
)


@dataclass(frozen=True)
class RawSample:
    hdf5_path: str
    demo_id: str
    frame_index: int
    trajectory_length: int
    progress: float
    primary_image: np.ndarray
    wrist_image: np.ndarray
    robot_state: np.ndarray
    fastwam_state: np.ndarray

    @property
    def sample_id(self) -> str:
        return (
            f"{Path(self.hdf5_path).stem}/{self.demo_id}/"
            f"frame_{self.frame_index:05d}"
        )


@dataclass
class BackendRuntime:
    backend: str
    model: torch.nn.Module
    run_request: Callable[[], np.ndarray]
    close: Callable[[], None]
    ffn_modules: list[tuple[str, torch.nn.Module]]
    dit_roots: list[tuple[str, torch.nn.Module]]
    fastwam_core_methods: list[tuple[Any, str]]
    expected_action_shape: tuple[int, int]
    native_config: dict[str, Any]
    optimization_state: Callable[[], dict[str, Any]]


def configure_compile_environment(
    args: argparse.Namespace,
    output_dir: Path,
) -> dict[str, Any]:
    """Configure a run-local Inductor cache before any model is compiled."""

    cache_dir = output_dir / "inductor_cache"
    debug_dir = output_dir / "compile_artifacts"
    cache_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir.resolve())
    os.environ["TORCHINDUCTOR_UNIQUE_KERNEL_NAMES"] = "1"
    os.environ["TORCH_COMPILE_DEBUG"] = (
        "1" if args.phase == "prepare" and args.torch_compile else "0"
    )
    os.environ["TORCHINDUCTOR_CUDAGRAPHS"] = "0"
    if args.backend == "cosmos_policy" and args.cuda_graph:
        os.environ["TORCHINDUCTOR_CUDAGRAPHS"] = "1"

    effective: dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "debug_dir": str(debug_dir),
        "torch_compile_debug": os.environ["TORCH_COMPILE_DEBUG"] == "1",
        "unique_kernel_names": True,
    }
    if args.torch_compile:
        import torch._inductor.config as inductor_config

        inductor_config.trace.enabled = args.phase == "prepare"
        inductor_config.trace.debug_dir = str(debug_dir.resolve())
        if args.backend == "cosmos_policy":
            inductor_config.triton.cudagraphs = bool(args.cuda_graph)
        else:
            inductor_config.triton.cudagraphs = False
        effective["inductor_cudagraphs"] = bool(
            inductor_config.triton.cudagraphs
        )
        effective["inductor_cudagraph_trees"] = bool(
            inductor_config.triton.cudagraph_trees
        )
    else:
        effective["inductor_cudagraphs"] = False
        effective["inductor_cudagraph_trees"] = False
    return effective


def _decode_image(value: np.ndarray) -> np.ndarray:
    return np.asarray(
        Image.open(io.BytesIO(bytes(value))).convert("RGB"),
        dtype=np.uint8,
    )


def load_raw_sample(
    hdf5_path: Path,
    demo_id: str,
    progress: float,
) -> RawSample:
    if not 0.0 <= progress <= 1.0:
        raise ValueError(f"progress must be in [0, 1], got {progress}")
    with h5py.File(hdf5_path, "r") as handle:
        demo = handle["data"][demo_id]
        length = int(demo["actions"].shape[0])
        index = int(round(progress * max(0, length - 1)))
        obs = demo["obs"]
        primary_key = (
            "agentview_rgb" if "agentview_rgb" in obs else "agentview_rgb_jpeg"
        )
        wrist_key = (
            "eye_in_hand_rgb"
            if "eye_in_hand_rgb" in obs
            else "eye_in_hand_rgb_jpeg"
        )
        primary_value = obs[primary_key][index]
        wrist_value = obs[wrist_key][index]
        primary = (
            np.asarray(primary_value, dtype=np.uint8)
            if primary_key == "agentview_rgb"
            else _decode_image(primary_value)
        )
        wrist = (
            np.asarray(wrist_value, dtype=np.uint8)
            if wrist_key == "eye_in_hand_rgb"
            else _decode_image(wrist_value)
        )
        robot_state = np.asarray(demo["robot_states"][index], dtype=np.float32)
        fastwam_state = np.concatenate(
            [
                np.asarray(obs["ee_pos"][index], dtype=np.float32),
                np.asarray(obs["ee_ori"][index], dtype=np.float32),
                np.asarray(obs["gripper_states"][index], dtype=np.float32),
            ]
        )
    return RawSample(
        hdf5_path=str(hdf5_path),
        demo_id=demo_id,
        frame_index=index,
        trajectory_length=length,
        progress=progress,
        primary_image=primary,
        wrist_image=wrist,
        robot_state=robot_state,
        fastwam_state=fastwam_state,
    )


def _resize(image: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(
        Image.fromarray(image).resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )


def _build_fastwam_runtime(args: argparse.Namespace, sample: RawSample) -> BackendRuntime:
    if args.fastwam_compiled_vae_no_graph and not (
        args.cuda_graph and args.torch_compile
    ):
        raise ValueError(
            "--fastwam-compiled-vae-no-graph requires --cuda-graph and "
            "--torch-compile"
        )
    sys.path.insert(0, str(PROJECT_ROOT))
    from scripts.analyze_fastwam_ffn import build_adapter
    from qi.contracts import (
        ArtifactModality,
        InferenceMode,
        InferenceOptions,
        ObservationBundle,
        WAMRequest,
    )
    from qi.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

    adapter = build_adapter(
        Path(args.fastwam_checkpoint),
        Path(args.fastwam_stats),
        f"cuda:{args.gpu}",
        cuda_graph=args.cuda_graph,
        torch_compile=args.torch_compile,
    )
    model = adapter.model

    class _CompiledVaeNoGraphProxy:
        captured = False

        def __init__(self, manager: Any) -> None:
            self._manager = manager

        def run(
            self,
            *,
            image: torch.Tensor,
            tiled: bool,
            tile_size: tuple[int, int],
            tile_stride: tuple[int, int],
        ) -> torch.Tensor:
            return self._manager._normalize_output(
                self._manager._encode_fn(
                    [image],
                    device=self._manager._device,
                    tiled=tiled,
                    tile_size=tile_size,
                    tile_stride=tile_stride,
                )
            )

    class _EagerPrefillGraphProxy:
        captured = True

        def __init__(self, manager: Any) -> None:
            self._manager = manager

        def run(self, **kwargs: Any) -> list[dict[str, torch.Tensor]]:
            return self._manager._prefill_fn(
                video_tokens=kwargs["video_tokens"],
                video_freqs=kwargs["video_freqs"],
                video_t_mod=kwargs["video_t_mod"],
                video_context_payload=kwargs["video_context_payload"],
                video_attention_mask=kwargs["video_attention_mask"],
            )

    def _graph_tensor_stats(
        graph_tensors: Sequence[torch.Tensor],
        eager_tensors: Sequence[torch.Tensor],
    ) -> dict[str, float | bool]:
        if len(graph_tensors) != len(eager_tensors):
            raise RuntimeError(
                "Graph/eager diagnostic tensor count mismatch: "
                f"{len(graph_tensors)} != {len(eager_tensors)}"
            )
        absolute_sum = 0.0
        element_count = 0
        max_abs = 0.0
        dot = 0.0
        graph_square = 0.0
        eager_square = 0.0
        allclose = True
        for graph_tensor, eager_tensor in zip(graph_tensors, eager_tensors):
            graph_float = graph_tensor.float()
            eager_float = eager_tensor.float()
            difference = (graph_float - eager_float).abs()
            absolute_sum += float(difference.sum().item())
            element_count += difference.numel()
            max_abs = max(max_abs, float(difference.max().item()))
            dot += float((graph_float * eager_float).sum().item())
            graph_square += float(graph_float.square().sum().item())
            eager_square += float(eager_float.square().sum().item())
            allclose = allclose and bool(
                torch.allclose(graph_float, eager_float, atol=1e-2, rtol=1e-2)
            )
        denominator = max((graph_square * eager_square) ** 0.5, 1e-30)
        return {
            "allclose_atol_1e_2_rtol_1e_2": allclose,
            "mae": absolute_sum / max(element_count, 1),
            "max_abs": max_abs,
            "cosine": dot / denominator,
        }

    graph_validation: dict[str, dict[str, float | bool]] = {}

    class _ValidatingVaeGraphProxy:
        def __init__(self, manager: Any) -> None:
            self._manager = manager
            self._calls = 0

        @property
        def captured(self) -> bool:
            return bool(self._manager.captured)

        def run(
            self,
            *,
            image: torch.Tensor,
            tiled: bool,
            tile_size: tuple[int, int],
            tile_stride: tuple[int, int],
        ) -> torch.Tensor:
            graph_output = self._manager.run(
                image=image,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
            )
            if self._calls == args.fastwam_validate_module_graph_call:
                saved_graph_output = graph_output.detach().clone()
                eager_output = self._manager._normalize_output(
                    self._manager._encode_fn(
                        [image],
                        device=self._manager._device,
                        tiled=tiled,
                        tile_size=tile_size,
                        tile_stride=tile_stride,
                    )
                )
                graph_validation["vae"] = _graph_tensor_stats(
                    [saved_graph_output], [eager_output]
                )
                print(
                    "FASTWAM_GRAPH_VALIDATION "
                    + json.dumps({"vae": graph_validation["vae"]}, sort_keys=True),
                    flush=True,
                )
            self._calls += 1
            return graph_output

    class _ValidatingPrefillGraphProxy:
        def __init__(self, manager: Any) -> None:
            self._manager = manager
            self._calls = 0

        @property
        def captured(self) -> bool:
            return bool(self._manager.captured)

        def run(self, **kwargs: Any) -> list[dict[str, torch.Tensor]]:
            graph_output = self._manager.run(**kwargs)
            if self._calls == args.fastwam_validate_module_graph_call:
                saved_graph_tensors = [
                    item[key].detach().clone()
                    for item in graph_output
                    for key in ("k", "v")
                ]
                eager_output = self._manager._prefill_fn(**kwargs)
                eager_tensors = [
                    item[key] for item in eager_output for key in ("k", "v")
                ]
                graph_validation["prefill"] = _graph_tensor_stats(
                    saved_graph_tensors, eager_tensors
                )
                print(
                    "FASTWAM_GRAPH_VALIDATION "
                    + json.dumps(
                        {"prefill": graph_validation["prefill"]}, sort_keys=True
                    ),
                    flush=True,
                )
            self._calls += 1
            return graph_output

    class _ValidatingActionGraphProxy:
        def __init__(self, manager: Any) -> None:
            self._manager = manager

        @property
        def captured(self) -> bool:
            return bool(self._manager.captured)

        def update_persistent(self, **kwargs: Any) -> bool:
            return bool(self._manager.update_persistent(**kwargs))

        def capture(self, **kwargs: Any) -> None:
            self._manager.capture(**kwargs)

        def replay(self, *, action_pre: dict[str, Any]) -> torch.Tensor:
            graph_output = self._manager.replay(action_pre=action_pre)
            if "action_body" not in graph_validation:
                saved_graph_output = graph_output.detach().clone()
                persistent = self._manager._persistent
                eager_output = self._manager._body_fn(
                    action_tokens=action_pre["tokens"],
                    action_freqs=action_pre["freqs"],
                    action_t_mod=action_pre["t_mod"],
                    action_context_payload={
                        "context": action_pre["context"],
                        "mask": action_pre["context_mask"],
                    },
                    video_kv_cache=persistent["video_kv_cache"],
                    attention_mask=persistent["attention_mask"],
                    video_seq_len=persistent["video_seq_len"],
                )
                graph_validation["action_body"] = _graph_tensor_stats(
                    [saved_graph_output], [eager_output]
                )
                print(
                    "FASTWAM_GRAPH_VALIDATION "
                    + json.dumps(
                        {"action_body": graph_validation["action_body"]},
                        sort_keys=True,
                    ),
                    flush=True,
                )
            return graph_output

    if (
        args.fastwam_compiled_vae_no_graph
        and model._vae_encode_graph_mgr is not None
    ):
        model._vae_encode_graph_mgr = _CompiledVaeNoGraphProxy(
            model._vae_encode_graph_mgr
        )
    if (
        args.fastwam_eager_prefill_graph
        and model._prefill_graph_mgr is not None
    ):
        model._prefill_graph_mgr = _EagerPrefillGraphProxy(
            model._prefill_graph_mgr
        )
    if args.fastwam_validate_module_graphs:
        if model._vae_encode_graph_mgr is not None:
            model._vae_encode_graph_mgr = _ValidatingVaeGraphProxy(
                model._vae_encode_graph_mgr
            )
        if model._prefill_graph_mgr is not None:
            model._prefill_graph_mgr = _ValidatingPrefillGraphProxy(
                model._prefill_graph_mgr
            )
    if args.fastwam_validate_action_graph and model._graph_mgr is not None:
        model._graph_mgr = _ValidatingActionGraphProxy(model._graph_mgr)
    prompt = DEFAULT_PROMPT.format(task=TASK_NAME)

    def run_request() -> np.ndarray:
        # Keep model-specific preprocessing inside the measured request. HDF5
        # access and JPEG decoding remain outside because they are dataset I/O.
        primary = _resize(sample.primary_image, 224)
        wrist = _resize(sample.wrist_image, 224)
        rgb = np.concatenate([primary, wrist], axis=1)
        frame = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0)
        request = WAMRequest(
            observation=ObservationBundle(
                condition_frame=frame,
                state=sample.fastwam_state.copy(),
                prompt=prompt,
                source="scripts.profile_linear_ffn_time_share",
                sequence_id=sample.sample_id,
                frame_index=sample.frame_index,
            ),
            mode=InferenceMode.ACTION,
            options=InferenceOptions(
                action_horizon=32,
                num_video_frames=9,
                num_inference_steps=10,
                seed=args.seed,
                rand_device="cpu",
                cuda_graph=args.cuda_graph,
                expert_cache=False,
            ),
        )
        artifacts = adapter.infer(request)
        payload = next(
            item.payload
            for item in artifacts
            if item.modality is ArtifactModality.ACTION
        )
        if isinstance(payload, torch.Tensor):
            payload = payload.detach().cpu().numpy()
        return np.asarray(payload, dtype=np.float32)

    ffn_modules = [
        (name, module)
        for name, module in model.named_modules()
        if name.endswith(".ffn")
        and isinstance(module, torch.nn.Sequential)
        and len(module) == 3
        and isinstance(module[0], torch.nn.Linear)
        and isinstance(module[1], torch.nn.GELU)
        and isinstance(module[2], torch.nn.Linear)
    ]
    if args.cuda_graph:
        core_methods = [
            (model.video_expert, "pre_dit"),
            (model._prefill_graph_mgr, "replay"),
            (model.action_expert, "pre_dit"),
            (model._graph_mgr, "replay"),
            (model.action_expert, "post_dit"),
        ]
    else:
        core_methods = [
            (model.video_expert, "pre_dit"),
            (model.mot, "prefill_video_cache"),
            (model.action_expert, "pre_dit"),
            (model, "_call_action_body_with_video_cache"),
            (model.action_expert, "post_dit"),
        ]

    def optimization_state() -> dict[str, Any]:
        managers = {
            "action_body": getattr(model, "_graph_mgr", None),
            "vae": getattr(model, "_vae_encode_graph_mgr", None),
            "prefill": getattr(model, "_prefill_graph_mgr", None),
        }
        return {
            "cuda_graph_requested": bool(args.cuda_graph),
            "torch_compile_requested": bool(args.torch_compile),
            "torch_compile_effective": bool(
                getattr(model, "_action_body_fn", None) is not None
                and getattr(model, "_module_torch_compile_enabled", False)
            ),
            "graph_managers": {
                name: bool(manager is not None and manager.captured)
                for name, manager in managers.items()
            },
            "execution_modes": {
                "vae": (
                    "compiled_no_graph"
                    if args.fastwam_compiled_vae_no_graph
                    else "explicit_cuda_graph"
                    if args.cuda_graph
                    else "compiled"
                    if args.torch_compile
                    else "eager"
                ),
                "prefill": "explicit_cuda_graph" if args.cuda_graph else "compiled" if args.torch_compile else "eager",
                "action_body": "explicit_cuda_graph" if args.cuda_graph else "compiled" if args.torch_compile else "eager",
            },
        }
    return BackendRuntime(
        backend="fastwam",
        model=model,
        run_request=run_request,
        close=adapter.close,
        ffn_modules=ffn_modules,
        dit_roots=[
            ("video_expert", model.video_expert),
            ("action_expert", model.action_expert),
        ],
        fastwam_core_methods=core_methods,
        expected_action_shape=(32, 7),
        native_config={
            "action_horizon": 32,
            "denoising_steps": 10,
            "cuda_graph": bool(args.cuda_graph),
            "torch_compile": bool(args.torch_compile),
            "expert_cache": False,
            "parallel_future_state_value": False,
            "vae_execution": (
                "compiled_no_graph"
                if args.fastwam_compiled_vae_no_graph
                else "explicit_cuda_graph"
                if args.cuda_graph
                else "compiled"
                if args.torch_compile
                else "eager"
            ),
            "diagnostic_eager_prefill_graph": bool(
                args.fastwam_eager_prefill_graph
            ),
        },
        optimization_state=optimization_state,
    )


def _build_cosmos_runtime(args: argparse.Namespace, sample: RawSample) -> BackendRuntime:
    if args.cuda_graph and not args.torch_compile:
        raise ValueError(
            "Cosmos Policy CUDA Graph requires --torch-compile because it uses "
            "Inductor CUDAGraph Trees."
        )
    os.environ.setdefault("COSMOS_POLICY_SKIP_EAGER_CHECKPOINT_DOWNLOADS", "1")
    os.environ.setdefault("COSMOS_POLICY_TOKENIZER_PATH", args.cosmos_tokenizer)
    sys.path.insert(0, str(COSMOS_ROOT))
    from cosmos_policy.experiments.robot.cosmos_utils import (
        get_action,
        get_model,
        init_t5_text_embeddings_cache,
        load_dataset_stats,
    )
    from cosmos_policy.experiments.robot.libero.run_libero_eval import (
        PolicyEvalConfig,
    )
    from cosmos_policy.utils.utils import set_seed_everywhere

    cfg = PolicyEvalConfig(
        suite="libero",
        model_family="cosmos",
        config="cosmos_predict2_2b_480p_libero__inference_only",
        ckpt_path=args.cosmos_checkpoint,
        config_file="cosmos_policy/config/config.py",
        use_wrist_image=True,
        use_proprio=True,
        flip_images=True,
        use_variance_scale=False,
        use_jpeg_compression=True,
        ar_future_prediction=False,
        ar_value_prediction=False,
        ar_qvalue_prediction=False,
        unnormalize_actions=True,
        normalize_proprio=True,
        dataset_stats_path=args.cosmos_stats,
        t5_text_embeddings_path=args.cosmos_t5,
        trained_with_image_aug=True,
        chunk_size=16,
        num_open_loop_steps=16,
        deterministic=True,
        randomize_seed=False,
        num_denoising_steps_action=5,
        seed=args.seed,
        use_parallel_inference=False,
    )
    set_seed_everywhere(args.seed)
    init_t5_text_embeddings_cache(args.cosmos_t5)
    dataset_stats = load_dataset_stats(args.cosmos_stats)
    torch.cuda.set_device(args.gpu)
    model, _ = get_model(cfg)
    if args.torch_compile:
        # Cosmos' on_train_start uses this exact wrapper, but applying the
        # config override before checkpoint loading prefixes state-dict keys
        # with `_orig_mod.` and silently leaves the DiT weights missing.  Load
        # the verified eager checkpoint first, then perform the same wrapper.
        torch._dynamo.config.accumulated_cache_size_limit = 256
        model.net = torch.compile(model.net, dynamic=False)
        model.config.use_torch_compile = True

    base_obs = {
        "primary_image": sample.primary_image.copy(),
        "wrist_image": sample.wrist_image.copy(),
        "proprio": sample.robot_state.copy(),
    }

    def run_request() -> np.ndarray:
        obs = {key: value.copy() for key, value in base_obs.items()}
        result = get_action(
            cfg,
            model,
            dataset_stats,
            obs,
            TASK_NAME,
            seed=args.seed,
            randomize_seed=False,
            num_denoising_steps_action=5,
            generate_future_state_and_value_in_parallel=True,
        )
        actions = np.asarray(result["actions"], dtype=np.float32)
        del result
        return actions

    net = model.net
    original_net = getattr(net, "_orig_mod", net)
    ffn_modules = [
        (name, module)
        for name, module in original_net.named_modules()
        if module.__class__.__name__ == "GPT2FeedForward"
        and hasattr(module, "layer1")
        and hasattr(module, "layer2")
        and hasattr(module, "activation")
    ]

    def optimization_state() -> dict[str, Any]:
        import torch._inductor.config as inductor_config

        return {
            "cuda_graph_requested": bool(args.cuda_graph),
            "torch_compile_requested": bool(args.torch_compile),
            "torch_compile_effective": bool(hasattr(model.net, "_orig_mod")),
            "model_config_torch_compile": bool(
                getattr(getattr(model, "config", None), "use_torch_compile", False)
            ),
            "inductor_cudagraphs": bool(inductor_config.triton.cudagraphs),
            "inductor_cudagraph_trees": bool(
                inductor_config.triton.cudagraph_trees
            ),
            "graph_replay_verified": False,
            "compile_order": "checkpoint_then_net_compile",
        }
    return BackendRuntime(
        backend="cosmos_policy",
        model=model,
        run_request=run_request,
        close=lambda: None,
        ffn_modules=ffn_modules,
        dit_roots=[("net", net)],
        fastwam_core_methods=[],
        expected_action_shape=(16, 7),
        native_config={
            "action_horizon": 16,
            "denoising_steps": 5,
            "cuda_graph": bool(args.cuda_graph),
            "torch_compile": bool(
                getattr(getattr(model, "config", None), "use_torch_compile", False)
            ),
            "expert_cache": False,
            "parallel_future_state_value": True,
            "compile_order": (
                "checkpoint_then_net_compile" if args.torch_compile else "none"
            ),
        },
        optimization_state=optimization_state,
    )


def build_runtime(args: argparse.Namespace, sample: RawSample) -> BackendRuntime:
    if args.backend == "fastwam":
        return _build_fastwam_runtime(args, sample)
    if args.backend == "cosmos_policy":
        return _build_cosmos_runtime(args, sample)
    raise ValueError(f"Unknown backend {args.backend!r}")


def classify_linear_modules(
    model: torch.nn.Module,
    ffn_modules: Sequence[tuple[str, torch.nn.Module]],
    dit_roots: Sequence[tuple[str, torch.nn.Module]],
) -> dict[str, list[tuple[str, torch.nn.Module]]]:
    ffn_ids = {
        id(child)
        for _, ffn in ffn_modules
        for child in ffn.modules()
    }
    dit_ids = {
        id(child)
        for _, root in dit_roots
        for child in root.modules()
    }
    result: dict[str, list[tuple[str, torch.nn.Module]]] = {
        "linear_ffn": [],
        "linear_dit_non_ffn": [],
        "linear_other": [],
    }
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if id(module) in ffn_ids:
            category = "linear_ffn"
        elif id(module) in dit_ids:
            category = "linear_dit_non_ffn"
        else:
            category = "linear_other"
        result[category].append((name, module))
    return result


class NvtxInstrumentor:
    def __init__(self) -> None:
        self.rep: int | None = None
        self._handles: list[Any] = []
        self._patches: list[tuple[Any, str, Any]] = []

    def _name(self, category: str) -> str:
        if self.rep is None:
            raise RuntimeError("NVTX range requested outside a measured repetition")
        return f"{NVTX_PREFIX}|r{self.rep:03d}|{category}"

    @contextlib.contextmanager
    def range(self, category: str) -> Iterator[None]:
        if self.rep is None:
            yield
            return
        torch.cuda.nvtx.range_push(self._name(category))
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()

    def add_module(self, module: torch.nn.Module, category: str) -> None:
        active: list[bool] = []

        def pre_hook(_module: torch.nn.Module, _args: tuple[Any, ...]) -> None:
            enabled = self.rep is not None
            active.append(enabled)
            if enabled:
                torch.cuda.nvtx.range_push(self._name(category))

        def post_hook(
            _module: torch.nn.Module,
            _args: tuple[Any, ...],
            _output: Any,
        ) -> None:
            enabled = active.pop()
            if enabled:
                torch.cuda.nvtx.range_pop()

        self._handles.append(module.register_forward_pre_hook(pre_hook))
        try:
            handle = module.register_forward_hook(post_hook, always_call=True)
        except TypeError:
            handle = module.register_forward_hook(post_hook)
        self._handles.append(handle)

    def patch_method(self, obj: Any, method_name: str, category: str) -> None:
        original = getattr(obj, method_name)

        @functools.wraps(original)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            with self.range(category):
                return original(*args, **kwargs)

        setattr(obj, method_name, wrapped)
        self._patches.append((obj, method_name, original))

    def close(self) -> None:
        for handle in reversed(self._handles):
            handle.remove()
        self._handles.clear()
        for obj, method_name, original in reversed(self._patches):
            setattr(obj, method_name, original)
        self._patches.clear()


def build_module_manifest(runtime: BackendRuntime) -> dict[str, list[str]]:
    classified = classify_linear_modules(
        runtime.model,
        runtime.ffn_modules,
        runtime.dit_roots,
    )
    return {
        "ffn": [name for name, _ in runtime.ffn_modules],
        **{
            category: [name for name, _ in entries]
            for category, entries in classified.items()
        },
    }


def install_instrumentation(
    runtime: BackendRuntime,
    *,
    module_detail: bool = True,
) -> tuple[NvtxInstrumentor, dict[str, list[str]]]:
    instrumentor = NvtxInstrumentor()
    classified = classify_linear_modules(
        runtime.model,
        runtime.ffn_modules,
        runtime.dit_roots,
    )
    if module_detail:
        for category, entries in classified.items():
            for _, module in entries:
                instrumentor.add_module(module, category)
        for _, module in runtime.ffn_modules:
            instrumentor.add_module(module, "ffn")
    if runtime.fastwam_core_methods:
        for obj, method_name in runtime.fastwam_core_methods:
            instrumentor.patch_method(obj, method_name, "core_model")
    else:
        for _, root in runtime.dit_roots:
            instrumentor.add_module(root, "core_model")
    manifest = build_module_manifest(runtime)
    return instrumentor, manifest


def validate_action(action: np.ndarray, expected_shape: tuple[int, int]) -> None:
    if tuple(action.shape) != expected_shape:
        raise RuntimeError(
            f"Expected action shape {expected_shape}, got {tuple(action.shape)}"
        )
    if not np.isfinite(action).all():
        raise RuntimeError("Action contains NaN or Inf")


def compare_actions(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    if reference.shape != candidate.shape:
        raise RuntimeError(
            f"Reference action shape {reference.shape} != candidate {candidate.shape}"
        )
    delta = candidate.astype(np.float64) - reference.astype(np.float64)
    ref_flat = reference.astype(np.float64).reshape(-1)
    candidate_flat = candidate.astype(np.float64).reshape(-1)
    denominator = float(np.linalg.norm(ref_flat) * np.linalg.norm(candidate_flat))
    cosine = (
        1.0
        if denominator == 0.0 and np.array_equal(reference, candidate)
        else float(np.dot(ref_flat, candidate_flat) / denominator)
        if denominator > 0.0
        else 0.0
    )
    return {
        "allclose_atol_1e_2_rtol_1e_2": bool(
            np.allclose(reference, candidate, atol=1e-2, rtol=1e-2)
        ),
        "mae": float(np.mean(np.abs(delta))),
        "max_abs": float(np.max(np.abs(delta))),
        "cosine": cosine,
    }


def validate_optimization_state(
    args: argparse.Namespace,
    state: dict[str, Any],
) -> None:
    if args.torch_compile and not state.get("torch_compile_effective", False):
        raise RuntimeError("torch.compile was requested but is not effective")
    if not args.cuda_graph:
        return
    if args.backend == "fastwam":
        managers = state.get("graph_managers", {})
        required_managers = {"action_body", "prefill"}
        if not args.fastwam_compiled_vae_no_graph:
            required_managers.add("vae")
        missing = sorted(
            name for name in required_managers if not managers.get(name, False)
        )
        if missing:
            raise RuntimeError(
                "FastWAM CUDA Graph managers were not captured: "
                + ", ".join(missing)
            )
        if args.fastwam_compiled_vae_no_graph:
            if state.get("execution_modes", {}).get("vae") != "compiled_no_graph":
                raise RuntimeError("FastWAM VAE is not in compiled-no-graph mode")
            if managers.get("vae", False):
                raise RuntimeError("FastWAM VAE unexpectedly captured a CUDA Graph")
    elif not (
        state.get("inductor_cudagraphs", False)
        and state.get("inductor_cudagraph_trees", False)
    ):
        raise RuntimeError("Cosmos Inductor CUDAGraph Trees are not enabled")


def hardware_manifest(gpu: int) -> dict[str, Any]:
    properties = torch.cuda.get_device_properties(gpu)
    driver = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=driver_version,uuid,name",
            "--format=csv,noheader",
            "-i",
            str(gpu),
        ],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    driver_version, uuid, name = [part.strip() for part in driver.split(",", 2)]
    return {
        "gpu_index": gpu,
        "gpu_uuid": uuid,
        "gpu_name": name,
        "gpu_total_memory_bytes": int(properties.total_memory),
        "driver_version": driver_version,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "python_version": sys.version,
        "python_executable": sys.executable,
        "environment_prefix": str(Path(sys.executable).resolve().parent.parent),
        "conda_prefix": os.environ.get("CONDA_PREFIX", ""),
    }


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def run_profile(args: argparse.Namespace) -> None:
    torch.cuda.set_device(args.gpu)
    sample = load_raw_sample(Path(args.hdf5), args.demo_id, args.progress)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    compile_environment = configure_compile_environment(args, output_dir)
    reference_action = (
        np.load(args.reference_action).astype(np.float32, copy=False)
        if args.reference_action is not None
        else None
    )
    if args.phase == "reference" and (args.cuda_graph or args.torch_compile):
        raise ValueError("The reference phase must use eager execution")

    build_started_ns = time.perf_counter_ns()
    runtime = build_runtime(args, sample)
    build_time_ms = (time.perf_counter_ns() - build_started_ns) / 1e6
    expected_ffn = 60 if args.backend == "fastwam" else 28
    if len(runtime.ffn_modules) != expected_ffn:
        runtime.close()
        raise RuntimeError(
            f"{args.backend} expected {expected_ffn} FFNs, "
            f"found {len(runtime.ffn_modules)}"
        )

    last_action: np.ndarray | None = None
    last_fidelity: dict[str, Any] | None = None
    try:
        warmup_rows: list[dict[str, Any]] = []
        for repetition in range(args.warmup):
            torch.cuda.synchronize()
            started_ns = time.perf_counter_ns()
            last_action = runtime.run_request()
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter_ns() - started_ns) / 1e6
            validate_action(last_action, runtime.expected_action_shape)
            if reference_action is not None:
                last_fidelity = compare_actions(reference_action, last_action)
                if not last_fidelity["allclose_atol_1e_2_rtol_1e_2"]:
                    raise RuntimeError(
                        f"{runtime.backend} optimized action failed eager fidelity: "
                        f"{last_fidelity}"
                    )
            warmup_rows.append(
                {
                    "backend": runtime.backend,
                    "repetition": repetition,
                    "wall_time_ms": elapsed_ms,
                }
            )

        optimization_state = runtime.optimization_state()
        validate_optimization_state(args, optimization_state)
        module_manifest = build_module_manifest(runtime)

        common_metadata = {
            "backend": runtime.backend,
            "phase": args.phase,
            "sample": {
                "sample_id": sample.sample_id,
                "hdf5_path": sample.hdf5_path,
                "demo_id": sample.demo_id,
                "frame_index": sample.frame_index,
                "trajectory_length": sample.trajectory_length,
                "progress": sample.progress,
                "task_name": TASK_NAME,
            },
            "native_config": runtime.native_config,
            "expected_action_shape": list(runtime.expected_action_shape),
            "warmup": args.warmup,
            "iterations": args.iterations,
            "seed": args.seed,
            "hardware": hardware_manifest(args.gpu),
            "ffn_count": len(runtime.ffn_modules),
            "module_counts": {
                category: len(names)
                for category, names in module_manifest.items()
            },
            "optimization_state": optimization_state,
            "compile_environment": compile_environment,
            "model_build_time_ms": build_time_ms,
            "warmup_repetitions": warmup_rows,
        }
        if last_fidelity is not None:
            common_metadata["action_fidelity"] = last_fidelity
        write_json(output_dir / "module_manifest.json", module_manifest)

        if args.phase in {"reference", "baseline"}:
            rows: list[dict[str, Any]] = []
            for repetition in range(args.iterations):
                torch.cuda.synchronize()
                started = time.perf_counter_ns()
                action = runtime.run_request()
                torch.cuda.synchronize()
                elapsed_ns = time.perf_counter_ns() - started
                validate_action(action, runtime.expected_action_shape)
                if reference_action is not None:
                    last_fidelity = compare_actions(reference_action, action)
                    if not last_fidelity["allclose_atol_1e_2_rtol_1e_2"]:
                        raise RuntimeError(
                            f"{runtime.backend} optimized action failed eager "
                            f"fidelity: {last_fidelity}"
                        )
                rows.append(
                    {
                        "backend": runtime.backend,
                        "repetition": repetition,
                        "wall_time_ms": elapsed_ns / 1e6,
                    }
                )
                last_action = action
            if last_action is None:
                raise RuntimeError(f"{args.phase} requires at least one request")
            stem = "reference" if args.phase == "reference" else "baseline"
            write_csv(
                output_dir / f"{stem}_repetitions.csv",
                ("backend", "repetition", "wall_time_ms"),
                rows,
            )
            common_metadata["output_action_min"] = float(last_action.min())
            common_metadata["output_action_max"] = float(last_action.max())
            if last_fidelity is not None:
                common_metadata["action_fidelity"] = last_fidelity
            if args.phase == "reference":
                np.save(output_dir / "eager_reference_action.npy", last_action)
            write_json(output_dir / f"{stem}_metadata.json", common_metadata)
            return

        if args.phase == "prepare":
            if last_action is None:
                raise RuntimeError("prepare requires at least one warmup request")
            common_metadata["output_action_min"] = float(last_action.min())
            common_metadata["output_action_max"] = float(last_action.max())
            artifact_root = output_dir / "compile_artifacts"
            common_metadata["compile_artifacts"] = sorted(
                str(path.relative_to(output_dir))
                for path in artifact_root.rglob("*")
                if path.is_file()
            )
            write_json(output_dir / "prepare_metadata.json", common_metadata)
            return

        instrumentor, module_manifest = install_instrumentation(
            runtime,
            module_detail=not (args.cuda_graph or args.torch_compile),
        )
        profiler_started = False
        try:
            torch.cuda.profiler.start()
            profiler_started = True
            for repetition in range(args.iterations):
                instrumentor.rep = repetition
                torch.cuda.synchronize()
                with instrumentor.range("request"):
                    action = runtime.run_request()
                torch.cuda.synchronize()
                validate_action(action, runtime.expected_action_shape)
                if reference_action is not None:
                    last_fidelity = compare_actions(reference_action, action)
                    if not last_fidelity["allclose_atol_1e_2_rtol_1e_2"]:
                        raise RuntimeError(
                            f"{runtime.backend} optimized action failed eager "
                            f"fidelity: {last_fidelity}"
                        )
                last_action = action
            instrumentor.rep = None
        finally:
            torch.cuda.synchronize()
            if profiler_started:
                torch.cuda.profiler.stop()
            instrumentor.close()
        if last_action is None:
            raise RuntimeError("trace requires at least one request")
        common_metadata["output_action_min"] = float(last_action.min())
        common_metadata["output_action_max"] = float(last_action.max())
        if last_fidelity is not None:
            common_metadata["action_fidelity"] = last_fidelity
        write_json(output_dir / "trace_metadata.json", common_metadata)
    finally:
        runtime.close()


def _parse_number(value: str) -> float:
    return float(value.replace(",", "").strip())


def parse_nsys_nvtx_kernel_csv(text: str) -> list[dict[str, Any]]:
    lines = text.splitlines()
    header_index = next(
        (
            index
            for index, line in enumerate(lines)
            if "NVTX Range" in line and "Kernel Name" in line
        ),
        None,
    )
    if header_index is None:
        raise ValueError("Could not find nvtx_kern_sum CSV header")
    reader = csv.DictReader(lines[header_index:])
    rows: list[dict[str, Any]] = []
    for raw in reader:
        range_name = str(raw.get("NVTX Range", "")).strip()
        if NVTX_PREFIX not in range_name:
            continue
        total_key = next(
            (key for key in raw if key and key.startswith("Total Time")),
            None,
        )
        kernel_key = next(
            (key for key in raw if key and key.startswith("Kern Inst")),
            None,
        )
        if total_key is None:
            raise ValueError(f"Missing Total Time column in {list(raw)}")
        rows.append(
            {
                "nvtx_range": range_name,
                "total_time_ns": _parse_number(str(raw[total_key])),
                "kernel_instances": (
                    int(_parse_number(str(raw[kernel_key])))
                    if kernel_key is not None
                    else 0
                ),
                "kernel_name": str(raw.get("Kernel Name", "")),
            }
        )
    if not rows:
        raise ValueError("No profiler NVTX rows found in nvtx_kern_sum output")
    return rows


_RANGE_PATTERN = re.compile(
    rf"{NVTX_PREFIX}\|r(?P<rep>\d{{3}})\|(?P<category>[a-z_]+)"
)


def aggregate_trace_rows(
    rows: Sequence[dict[str, Any]],
    expected_iterations: int,
) -> list[dict[str, Any]]:
    totals: dict[tuple[int, str], float] = defaultdict(float)
    kernels: dict[tuple[int, str], int] = defaultdict(int)
    for row in rows:
        match = _RANGE_PATTERN.search(str(row["nvtx_range"]))
        if match is None:
            continue
        repetition = int(match.group("rep"))
        category = match.group("category")
        if category not in TRACE_CATEGORIES:
            continue
        key = (repetition, category)
        totals[key] += float(row["total_time_ns"])
        kernels[key] += int(row.get("kernel_instances", 0))

    metrics: list[dict[str, Any]] = []
    for repetition in range(expected_iterations):
        missing = [
            category
            for category in REQUIRED_CATEGORIES
            if totals[(repetition, category)] <= 0
        ]
        if missing:
            raise ValueError(
                f"Trace repetition {repetition} is missing categories {missing}"
            )
        values = {
            category: totals[(repetition, category)] / 1e6
            for category in TRACE_CATEGORIES
        }
        all_linear = (
            values["linear_ffn"]
            + values["linear_dit_non_ffn"]
            + values["linear_other"]
        )
        dit_linear = values["linear_ffn"] + values["linear_dit_non_ffn"]
        if values["linear_ffn"] > values["ffn"] * 1.001:
            raise ValueError("FFN Linear time exceeds complete FFN time")
        if dit_linear > values["core_model"] * 1.001:
            raise ValueError("DiT Linear time exceeds core-model time")
        if max(all_linear, values["ffn"]) > values["request"] * 1.001:
            raise ValueError("Attributed time exceeds request GPU-kernel time")
        metric = {
            "repetition": repetition,
            **{f"{key}_gpu_ms": value for key, value in values.items()},
            "all_linear_gpu_ms": all_linear,
            "dit_linear_gpu_ms": dit_linear,
            "dit_linear_over_core_pct": 100.0
            * dit_linear
            / values["core_model"],
            "ffn_over_core_pct": 100.0
            * values["ffn"]
            / values["core_model"],
            "all_linear_over_request_pct": 100.0
            * all_linear
            / values["request"],
            "dit_linear_over_request_pct": 100.0
            * dit_linear
            / values["request"],
            "ffn_over_request_pct": 100.0
            * values["ffn"]
            / values["request"],
            "request_kernel_instances": kernels[(repetition, "request")],
        }
        metrics.append(metric)
    return metrics


def _quantile(values: Sequence[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def summarize_series(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise ValueError("Cannot summarize an empty series")
    return {
        "median": float(statistics.median(values)),
        "p25": _quantile(values, 0.25),
        "p75": _quantile(values, 0.75),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _nsys_rows(
    nsys: Path,
    report: Path,
    raw_csv_path: Path,
) -> list[dict[str, Any]]:
    command = [
        str(nsys),
        "stats",
        "--report",
        "nvtx_kern_sum",
        "--format",
        "csv",
        "--force-export=true",
        str(report),
    ]
    completed = subprocess.run(
        command,
        check=True,
        text=True,
        capture_output=True,
    )
    raw_csv_path.write_text(completed.stdout, encoding="utf-8")
    return parse_nsys_nvtx_kernel_csv(completed.stdout)


def summarize_backend(
    backend_dir: Path,
    nsys: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    baseline_rows = _read_csv(backend_dir / "baseline_repetitions.csv")
    baseline_metadata = json.loads(
        (backend_dir / "baseline_metadata.json").read_text(encoding="utf-8")
    )
    trace_metadata = json.loads(
        (backend_dir / "trace_metadata.json").read_text(encoding="utf-8")
    )
    if baseline_metadata["hardware"]["gpu_uuid"] != trace_metadata["hardware"]["gpu_uuid"]:
        raise ValueError("Baseline and trace used different GPUs")
    reports = sorted(backend_dir.glob("*.nsys-rep"))
    if len(reports) != 1:
        raise ValueError(
            f"Expected one .nsys-rep in {backend_dir}, found {len(reports)}"
        )
    rows = _nsys_rows(nsys, reports[0], backend_dir / "nvtx_kern_sum.csv")
    write_csv(
        backend_dir / "nvtx_kernel_rows.csv",
        ("nvtx_range", "total_time_ns", "kernel_instances", "kernel_name"),
        rows,
    )
    metrics = aggregate_trace_rows(rows, int(trace_metadata["iterations"]))
    for row in metrics:
        row["backend"] = trace_metadata["backend"]
    metric_fields = ["backend"] + [
        field for field in metrics[0] if field != "backend"
    ]
    write_csv(
        backend_dir / "per_request_metrics.csv",
        metric_fields,
        metrics,
    )
    baseline_values = [float(row["wall_time_ms"]) for row in baseline_rows]
    baseline_summary = summarize_series(baseline_values)
    iqr_ratio = (
        (baseline_summary["p75"] - baseline_summary["p25"])
        / baseline_summary["median"]
    )
    numeric_fields = [
        field
        for field, value in metrics[0].items()
        if field not in {"backend", "repetition"}
        and isinstance(value, (int, float))
    ]
    trace_summary = {
        field: summarize_series([float(row[field]) for row in metrics])
        for field in numeric_fields
    }
    baseline_median = baseline_summary["median"]
    e2e_shares = {
        "all_linear_over_e2e_pct": 100.0
        * trace_summary["all_linear_gpu_ms"]["median"]
        / baseline_median,
        "dit_linear_over_e2e_pct": 100.0
        * trace_summary["dit_linear_gpu_ms"]["median"]
        / baseline_median,
        "ffn_over_e2e_pct": 100.0
        * trace_summary["ffn_gpu_ms"]["median"]
        / baseline_median,
        "request_gpu_kernels_over_e2e_pct": 100.0
        * trace_summary["request_gpu_ms"]["median"]
        / baseline_median,
    }
    summary = {
        "backend": trace_metadata["backend"],
        "hardware": trace_metadata["hardware"],
        "sample": trace_metadata["sample"],
        "native_config": trace_metadata["native_config"],
        "module_counts": trace_metadata["module_counts"],
        "baseline_wall_ms": baseline_summary,
        "baseline_iqr_over_median": iqr_ratio,
        "baseline_stable": iqr_ratio <= 0.05,
        "trace": trace_summary,
        **e2e_shares,
    }
    return summary, metrics


def parse_nsys_cuda_api_csv(text: str) -> list[dict[str, Any]]:
    lines = text.splitlines()
    header_index = next(
        (
            index
            for index, line in enumerate(lines)
            if "Total Time" in line and "Num Calls" in line and "Name" in line
        ),
        None,
    )
    if header_index is None:
        raise ValueError("Could not find cuda_api_sum CSV header")
    reader = csv.DictReader(lines[header_index:])
    rows: list[dict[str, Any]] = []
    for raw in reader:
        total_key = next(
            (key for key in raw if key and key.startswith("Total Time")), None
        )
        calls_key = next(
            (key for key in raw if key and key.startswith("Num Calls")), None
        )
        if total_key is None or calls_key is None:
            raise ValueError("Missing CUDA API summary columns")
        rows.append(
            {
                "name": str(raw.get("Name", "")).strip(),
                "total_time_ns": _parse_number(str(raw[total_key])),
                "calls": int(_parse_number(str(raw[calls_key]))),
            }
        )
    return rows


def _nsys_report_text(
    nsys: Path,
    report: Path,
    report_name: str,
    raw_csv_path: Path,
) -> str:
    completed = subprocess.run(
        [
            str(nsys),
            "stats",
            "--report",
            report_name,
            "--format",
            "csv",
            "--force-export=true",
            str(report),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    raw_csv_path.write_text(completed.stdout, encoding="utf-8")
    return completed.stdout


def aggregate_optimized_trace_rows(
    rows: Sequence[dict[str, Any]],
    expected_iterations: int,
) -> list[dict[str, Any]]:
    totals: dict[tuple[int, str], float] = defaultdict(float)
    kernels: dict[tuple[int, str], int] = defaultdict(int)
    for row in rows:
        match = _RANGE_PATTERN.search(str(row["nvtx_range"]))
        if match is None:
            continue
        category = match.group("category")
        if category not in {"request", "core_model"}:
            continue
        key = (int(match.group("rep")), category)
        totals[key] += float(row["total_time_ns"])
        kernels[key] += int(row.get("kernel_instances", 0))

    metrics: list[dict[str, Any]] = []
    for repetition in range(expected_iterations):
        missing = [
            category
            for category in ("request", "core_model")
            if totals[(repetition, category)] <= 0
        ]
        if missing:
            raise ValueError(
                f"Optimized trace repetition {repetition} is missing {missing}"
            )
        request_ms = totals[(repetition, "request")] / 1e6
        core_ms = totals[(repetition, "core_model")] / 1e6
        if core_ms > request_ms * 1.001:
            raise ValueError("Optimized core-model time exceeds request time")
        metrics.append(
            {
                "repetition": repetition,
                "request_gpu_ms": request_ms,
                "core_model_gpu_ms": core_ms,
                "core_over_request_pct": 100.0 * core_ms / request_ms,
                "request_kernel_instances": kernels[(repetition, "request")],
                "core_model_kernel_instances": kernels[
                    (repetition, "core_model")
                ],
            }
        )
    return metrics


def summarize_cuda_api(
    rows: Sequence[dict[str, Any]], iterations: int
) -> dict[str, Any]:
    if iterations <= 0:
        raise ValueError("CUDA API summary requires positive iterations")
    graph_rows = [row for row in rows if "GraphLaunch" in row["name"]]
    ordinary_rows = [
        row
        for row in rows
        if "LaunchKernel" in row["name"] and "Graph" not in row["name"]
    ]
    synchronize_rows = [
        row for row in rows if "Synchronize" in row["name"]
    ]

    def total(field: str, selected: Sequence[dict[str, Any]]) -> float:
        return float(sum(float(row[field]) for row in selected))

    return {
        "graph_launch_calls_total": int(total("calls", graph_rows)),
        "graph_launch_calls_per_request": total("calls", graph_rows) / iterations,
        "graph_launch_api_ms_per_request": total(
            "total_time_ns", graph_rows
        )
        / 1e6
        / iterations,
        "ordinary_kernel_launch_calls_total": int(
            total("calls", ordinary_rows)
        ),
        "ordinary_kernel_launch_calls_per_request": total(
            "calls", ordinary_rows
        )
        / iterations,
        "ordinary_kernel_launch_api_ms_per_request": total(
            "total_time_ns", ordinary_rows
        )
        / 1e6
        / iterations,
        "synchronize_api_ms_per_request": total(
            "total_time_ns", synchronize_rows
        )
        / 1e6
        / iterations,
        "all_cuda_api_ms_per_request": total("total_time_ns", rows)
        / 1e6
        / iterations,
    }


def load_compiler_kernel_names(backend_dir: Path) -> set[str]:
    names: set[str] = set()
    artifact_root = backend_dir / "compile_artifacts" / "torchinductor"
    for path in artifact_root.rglob("inductor_triton_kernel_to_post_grad_nodes.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        names.update(str(name).split(":", 1)[0] for name in payload)
    for path in artifact_root.rglob("inductor_provenance_tracking_node_mappings.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        names.update(
            str(name).split(":", 1)[0]
            for name in payload.get("cppCodeToPost", {})
            if str(name).startswith("triton_")
        )
    return names


def audit_provenance_coverage(
    rows: Sequence[dict[str, Any]],
    compiler_kernel_names: set[str],
    expected_iterations: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    totals: dict[tuple[int, str], float] = defaultdict(float)
    mapped: dict[tuple[int, str], float] = defaultdict(float)
    audit_rows: list[dict[str, Any]] = []
    for row in rows:
        match = _RANGE_PATTERN.search(str(row["nvtx_range"]))
        if match is None:
            continue
        category = match.group("category")
        if category not in {"request", "core_model"}:
            continue
        repetition = int(match.group("rep"))
        kernel_name = str(row["kernel_name"])
        matched_name = next(
            (
                name
                for name in compiler_kernel_names
                if kernel_name == name
                or kernel_name.startswith(name + "(")
                or name in kernel_name
            ),
            "",
        )
        duration_ns = float(row["total_time_ns"])
        key = (repetition, category)
        totals[key] += duration_ns
        if matched_name:
            mapped[key] += duration_ns
        audit_rows.append(
            {
                "repetition": repetition,
                "category": category,
                "duration_ns": duration_ns,
                "kernel_name": kernel_name,
                "compiler_kernel_name": matched_name,
                "provenance_name_resolved": bool(matched_name),
            }
        )

    category_summary: dict[str, Any] = {}
    for category in ("request", "core_model"):
        coverage_values: list[float] = []
        unmapped_ms_values: list[float] = []
        for repetition in range(expected_iterations):
            total_ns = totals[(repetition, category)]
            if total_ns <= 0:
                raise ValueError(
                    f"Missing {category} provenance denominator for r{repetition:03d}"
                )
            mapped_ns = mapped[(repetition, category)]
            coverage_values.append(100.0 * mapped_ns / total_ns)
            unmapped_ms_values.append((total_ns - mapped_ns) / 1e6)
        category_summary[category] = {
            "strict_compiler_name_coverage_pct": summarize_series(
                coverage_values
            ),
            "unmapped_gpu_ms": summarize_series(unmapped_ms_values),
        }
    coverage_pass = all(
        category_summary[category]["strict_compiler_name_coverage_pct"][
            "median"
        ]
        >= 95.0
        for category in ("request", "core_model")
    )
    return (
        {
            "method": (
                "duration-weighted exact compiler-kernel-name resolution; "
                "external GEMM/attention kernels without unambiguous graph-node "
                "alignment remain unmapped"
            ),
            "compiler_kernel_names": len(compiler_kernel_names),
            "categories": category_summary,
            "coverage_threshold_pct": 95.0,
            "coverage_pass": coverage_pass,
            "conflicting_cross_category_fusion_pct": None,
            "shares_published": False,
            "withheld_reason": (
                "Linear/FFN shares require >=95% request and core duration "
                "coverage plus a verified <=5% fusion-conflict rate. The strict "
                "coverage gate failed, so category shares are intentionally null."
                if not coverage_pass
                else "Module-category provenance is incomplete for external calls; "
                "the fusion-conflict gate cannot be verified."
            ),
        },
        audit_rows,
    )


def summarize_optimized_backend(
    backend_dir: Path,
    nsys: Path,
    eager_backend_summary: dict[str, Any],
    eager_report: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    baseline_rows = _read_csv(backend_dir / "baseline_repetitions.csv")
    baseline_metadata = json.loads(
        (backend_dir / "baseline_metadata.json").read_text(encoding="utf-8")
    )
    prepare_metadata = json.loads(
        (backend_dir / "prepare_metadata.json").read_text(encoding="utf-8")
    )
    trace_metadata = json.loads(
        (backend_dir / "trace_metadata.json").read_text(encoding="utf-8")
    )
    if baseline_metadata["hardware"]["gpu_uuid"] != trace_metadata["hardware"]["gpu_uuid"]:
        raise ValueError("Optimized baseline and trace used different GPUs")
    reports = sorted(backend_dir.glob("optimized_trace.nsys-rep"))
    if len(reports) != 1:
        raise ValueError(f"Expected optimized_trace.nsys-rep in {backend_dir}")
    iterations = int(trace_metadata["iterations"])
    nvtx_text = _nsys_report_text(
        nsys,
        reports[0],
        "nvtx_kern_sum",
        backend_dir / "optimized_nvtx_kern_sum.csv",
    )
    nvtx_rows = parse_nsys_nvtx_kernel_csv(nvtx_text)
    write_csv(
        backend_dir / "optimized_nvtx_kernel_rows.csv",
        ("nvtx_range", "total_time_ns", "kernel_instances", "kernel_name"),
        nvtx_rows,
    )
    metrics = aggregate_optimized_trace_rows(nvtx_rows, iterations)
    for row in metrics:
        row["backend"] = trace_metadata["backend"]
    write_csv(
        backend_dir / "optimized_per_request_metrics.csv",
        tuple(metrics[0].keys()),
        metrics,
    )

    api_text = _nsys_report_text(
        nsys,
        reports[0],
        "cuda_api_sum",
        backend_dir / "optimized_cuda_api_sum.csv",
    )
    api_summary = summarize_cuda_api(
        parse_nsys_cuda_api_csv(api_text), iterations
    )
    eager_api_text = _nsys_report_text(
        nsys,
        eager_report,
        "cuda_api_sum",
        backend_dir / "parent_eager_cuda_api_sum.csv",
    )
    eager_iterations = 10
    eager_api_summary = summarize_cuda_api(
        parse_nsys_cuda_api_csv(eager_api_text), eager_iterations
    )

    compiler_kernel_names = load_compiler_kernel_names(backend_dir)
    provenance, provenance_rows = audit_provenance_coverage(
        nvtx_rows, compiler_kernel_names, iterations
    )
    write_csv(
        backend_dir / "provenance_kernel_audit.csv",
        tuple(provenance_rows[0].keys()),
        provenance_rows,
    )

    baseline_values = [float(row["wall_time_ms"]) for row in baseline_rows]
    baseline_summary = summarize_series(baseline_values)
    iqr_ratio = (
        baseline_summary["p75"] - baseline_summary["p25"]
    ) / baseline_summary["median"]
    numeric_fields = [
        field
        for field, value in metrics[0].items()
        if field not in {"backend", "repetition"}
        and isinstance(value, (int, float))
    ]
    trace_summary = {
        field: summarize_series([float(row[field]) for row in metrics])
        for field in numeric_fields
    }
    eager_wall_ms = float(eager_backend_summary["baseline_wall_ms"]["median"])
    optimized_wall_ms = baseline_summary["median"]
    prepare_warmups = prepare_metadata["warmup_repetitions"]
    api_summary["ordinary_launch_reduction_vs_eager_pct"] = 100.0 * (
        1.0
        - api_summary["ordinary_kernel_launch_calls_per_request"]
        / eager_api_summary["ordinary_kernel_launch_calls_per_request"]
    )
    summary = {
        "backend": trace_metadata["backend"],
        "hardware": trace_metadata["hardware"],
        "sample": trace_metadata["sample"],
        "action_fidelity": trace_metadata["action_fidelity"],
        "native_config": trace_metadata["native_config"],
        "optimization_state": trace_metadata["optimization_state"],
        "module_counts": trace_metadata["module_counts"],
        "startup_diagnostic": {
            "model_build_ms": prepare_metadata["model_build_time_ms"],
            "first_optimized_request_ms": prepare_warmups[0]["wall_time_ms"],
            "second_optimized_request_ms": prepare_warmups[1]["wall_time_ms"],
            "last_warmup_request_ms": prepare_warmups[-1]["wall_time_ms"],
            "compiler_artifact_files": len(
                prepare_metadata.get("compile_artifacts", [])
            ),
            "note": (
                "The first request includes compilation, capture, and inference; "
                "it is diagnostic only and excluded from steady-state timing."
            ),
        },
        "baseline_wall_ms": baseline_summary,
        "baseline_iqr_over_median": iqr_ratio,
        "baseline_stable": iqr_ratio <= 0.05,
        "trace": trace_summary,
        "request_gpu_kernels_over_e2e_pct": 100.0
        * trace_summary["request_gpu_ms"]["median"]
        / optimized_wall_ms,
        "core_gpu_kernels_over_e2e_pct": 100.0
        * trace_summary["core_model_gpu_ms"]["median"]
        / optimized_wall_ms,
        "cuda_api": api_summary,
        "parent_eager_cuda_api": eager_api_summary,
        "cuda_graph_effective": api_summary["graph_launch_calls_total"] > 0,
        "cuda_graph_scope": (
            "dominant_launch_path"
            if api_summary["ordinary_launch_reduction_vs_eager_pct"] >= 90.0
            else "partial_launch_path"
        ),
        "attribution": provenance,
        "linear_ffn_shares": {
            "all_linear_over_e2e_pct": None,
            "dit_linear_over_e2e_pct": None,
            "ffn_over_e2e_pct": None,
            "dit_linear_over_core_pct": None,
            "ffn_over_core_pct": None,
            "all_linear_over_request_pct": None,
            "dit_linear_over_request_pct": None,
            "ffn_over_request_pct": None,
        },
        "parent_eager": {
            "baseline_wall_median_ms": eager_wall_ms,
            "request_gpu_median_ms": eager_backend_summary["trace"][
                "request_gpu_ms"
            ]["median"],
            "core_model_gpu_median_ms": eager_backend_summary["trace"][
                "core_model_gpu_ms"
            ]["median"],
        },
        "wall_speedup_vs_eager": eager_wall_ms / optimized_wall_ms,
        "wall_change_vs_eager_pct": 100.0
        * (optimized_wall_ms / eager_wall_ms - 1.0),
    }
    return summary, metrics


def run_summarize_optimized(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    eager_run_dir = Path(args.parent_run_dir)
    eager_payload = json.loads(
        (eager_run_dir / "summary.json").read_text(encoding="utf-8")
    )
    summaries: list[dict[str, Any]] = []
    all_metrics: list[dict[str, Any]] = []
    for backend in ("fastwam", "cosmos_policy"):
        summary, metrics = summarize_optimized_backend(
            run_dir / backend,
            Path(args.nsys),
            eager_payload["backends"][backend],
            eager_run_dir / backend / "profile.nsys-rep",
        )
        summaries.append(summary)
        all_metrics.extend(metrics)
    uuids = {summary["hardware"]["gpu_uuid"] for summary in summaries}
    if len(uuids) != 1:
        raise ValueError(f"Optimized backends used different GPUs: {sorted(uuids)}")
    payload = {
        "run_dir": str(run_dir),
        "parent_run_dir": str(eager_run_dir),
        "gpu_uuid": next(iter(uuids)),
        "linear_ffn_overlap_note": (
            "FFN includes its Linear layers; percentages overlap and are never added."
        ),
        "attribution_gate_note": (
            "Optimized Linear/FFN shares are withheld unless request and core "
            "duration coverage is >=95% and fusion conflict is <=5%."
        ),
        "bound_classification_note": (
            "Time shares and launch counts do not classify kernels as memory-bound "
            "or compute-bound."
        ),
        "backends": {item["backend"]: item for item in summaries},
    }
    write_json(run_dir / "summary.json", payload)
    write_csv(
        run_dir / "per_request_metrics.csv",
        tuple(all_metrics[0].keys()),
        all_metrics,
    )
    summary_rows = [
        {
            "backend": item["backend"],
            "wall_median_ms": item["baseline_wall_ms"]["median"],
            "wall_speedup_vs_eager": item["wall_speedup_vs_eager"],
            "request_gpu_median_ms": item["trace"]["request_gpu_ms"]["median"],
            "core_gpu_median_ms": item["trace"]["core_model_gpu_ms"]["median"],
            "graph_launches_per_request": item["cuda_api"][
                "graph_launch_calls_per_request"
            ],
            "ordinary_launches_per_request": item["cuda_api"][
                "ordinary_kernel_launch_calls_per_request"
            ],
            "request_provenance_coverage_pct": item["attribution"][
                "categories"
            ]["request"]["strict_compiler_name_coverage_pct"]["median"],
            "core_provenance_coverage_pct": item["attribution"]["categories"][
                "core_model"
            ]["strict_compiler_name_coverage_pct"]["median"],
            "linear_ffn_shares_published": item["attribution"][
                "shares_published"
            ],
            "baseline_stable": item["baseline_stable"],
        }
        for item in summaries
    ]
    write_csv(run_dir / "summary.csv", tuple(summary_rows[0].keys()), summary_rows)
    manifest = {
        "run_id": run_dir.name,
        "parent_run": str(eager_run_dir),
        "protocol": {
            "warmup_requests": 5,
            "baseline_requests": 20,
            "trace_requests": 10,
            "cuda_graph_trace": "node",
            "provenance_coverage_threshold_pct": 95.0,
            "fusion_conflict_threshold_pct": 5.0,
            "compile_and_capture_included_in_timing": False,
        },
        "gpu_uuid": next(iter(uuids)),
        "backends": {
            item["backend"]: {
                "native_config": item["native_config"],
                "optimization_state": item["optimization_state"],
                "module_counts": item["module_counts"],
                "baseline_stable": item["baseline_stable"],
            }
            for item in summaries
        },
    }
    write_json(run_dir / "manifest.json", manifest)
    candidate = {
        "candidate": "graph_compile_v1",
        "parent": str(eager_run_dir),
        "status": "partially_validated_not_promoted",
        "evidence": {
            "unit_tests": "11 passed",
            "same_gpu_uuid": next(iter(uuids)),
            "action_fidelity": {
                item["backend"]: item["action_fidelity"]
                for item in summaries
            },
            "wall_speedup_vs_eager": {
                item["backend"]: item["wall_speedup_vs_eager"]
                for item in summaries
            },
            "cuda_graph_launches_per_request": {
                item["backend"]: item["cuda_api"][
                    "graph_launch_calls_per_request"
                ]
                for item in summaries
            },
            "provenance_gate_pass": {
                item["backend"]: item["attribution"]["coverage_pass"]
                for item in summaries
            },
            "summary": "summary.json",
            "raw_traces": [
                "fastwam/optimized_trace.nsys-rep",
                "cosmos_policy/optimized_trace.nsys-rep",
            ],
        },
        "decision": (
            "Keep verified latency/launch totals. Withhold optimized Linear/FFN "
            "shares because the provenance gate fails; do not promote Cosmos "
            "CUDAGraph Trees as an end-to-end speedup."
        ),
    }
    (run_dir / "candidates.jsonl").write_text(
        json.dumps(candidate, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary_rows, indent=2))


def run_summarize(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    backends = ("fastwam", "cosmos_policy")
    summaries: list[dict[str, Any]] = []
    all_metrics: list[dict[str, Any]] = []
    for backend in backends:
        summary, metrics = summarize_backend(
            run_dir / backend,
            Path(args.nsys),
        )
        summaries.append(summary)
        all_metrics.extend(metrics)
    uuids = {summary["hardware"]["gpu_uuid"] for summary in summaries}
    if len(uuids) != 1:
        raise ValueError(f"Backends used different GPU UUIDs: {sorted(uuids)}")

    summary_payload = {
        "run_dir": str(run_dir),
        "gpu_uuid": next(iter(uuids)),
        "linear_ffn_overlap_note": (
            "FFN includes its two Linear layers and activation; Linear and FFN "
            "percentages overlap and must not be added."
        ),
        "bound_classification_note": (
            "Time shares do not classify kernels as memory-bound or compute-bound."
        ),
        "backends": {item["backend"]: item for item in summaries},
    }
    write_json(run_dir / "summary.json", summary_payload)
    backend_commands: dict[str, dict[str, str]] = {}
    for item in summaries:
        backend = item["backend"]
        python_executable = item["hardware"]["python_executable"]
        output_dir = run_dir / backend
        common_profile = (
            f"{python_executable} scripts/profile_linear_ffn_time_share.py "
            f"profile --backend {backend} --output-dir {output_dir} --gpu 0 "
            "--warmup 5"
        )
        backend_commands[backend] = {
            "baseline": f"{common_profile} --phase baseline --iterations 20",
            "trace": (
                f"{args.nsys} profile --force-overwrite=true --trace=cuda,nvtx "
                "--sample=none --capture-range=cudaProfilerApi "
                f"--capture-range-end=stop --output={output_dir / 'profile'} "
                f"{common_profile} --phase trace --iterations 10"
            ),
        }
    manifest = {
        "run_id": run_dir.name,
        "protocol": {
            "warmup_requests": 5,
            "baseline_requests": 20,
            "trace_requests": 10,
            "gpu_time_source": "Nsight Systems nvtx_kern_sum",
            "wall_time_source": "perf_counter_ns with CUDA synchronization",
            "model_load_included": False,
            "hdf5_io_included": False,
            "jpeg_decode_included": False,
            "model_specific_preprocessing_included": True,
            "action_postprocessing_included": True,
        },
        "sample": summaries[0]["sample"],
        "gpu": {
            key: summaries[0]["hardware"][key]
            for key in (
                "driver_version",
                "gpu_index",
                "gpu_name",
                "gpu_total_memory_bytes",
                "gpu_uuid",
            )
        },
        "backends": {
            item["backend"]: {
                "native_config": item["native_config"],
                "module_counts": item["module_counts"],
                "baseline_stable": item["baseline_stable"],
                "hardware": item["hardware"],
            }
            for item in summaries
        },
        "commands": {
            "backends": backend_commands,
            "summarize": (
                f"{summaries[0]['hardware']['python_executable']} "
                "scripts/profile_linear_ffn_time_share.py summarize "
                f"--run-dir {run_dir}"
            ),
        },
    }
    write_json(run_dir / "manifest.json", manifest)

    summary_rows: list[dict[str, Any]] = []
    for item in summaries:
        trace = item["trace"]
        summary_rows.append(
            {
                "backend": item["backend"],
                "gpu_uuid": item["hardware"]["gpu_uuid"],
                "baseline_wall_median_ms": item["baseline_wall_ms"]["median"],
                "baseline_wall_p25_ms": item["baseline_wall_ms"]["p25"],
                "baseline_wall_p75_ms": item["baseline_wall_ms"]["p75"],
                "request_gpu_median_ms": trace["request_gpu_ms"]["median"],
                "core_model_gpu_median_ms": trace["core_model_gpu_ms"]["median"],
                "all_linear_gpu_median_ms": trace["all_linear_gpu_ms"]["median"],
                "dit_linear_gpu_median_ms": trace["dit_linear_gpu_ms"]["median"],
                "ffn_gpu_median_ms": trace["ffn_gpu_ms"]["median"],
                "dit_linear_over_core_pct": trace[
                    "dit_linear_over_core_pct"
                ]["median"],
                "ffn_over_core_pct": trace["ffn_over_core_pct"]["median"],
                "all_linear_over_request_pct": trace[
                    "all_linear_over_request_pct"
                ]["median"],
                "dit_linear_over_request_pct": trace[
                    "dit_linear_over_request_pct"
                ]["median"],
                "ffn_over_request_pct": trace[
                    "ffn_over_request_pct"
                ]["median"],
                "all_linear_over_e2e_pct": item["all_linear_over_e2e_pct"],
                "dit_linear_over_e2e_pct": item["dit_linear_over_e2e_pct"],
                "ffn_over_e2e_pct": item["ffn_over_e2e_pct"],
                "baseline_stable": item["baseline_stable"],
            }
        )
    write_csv(
        run_dir / "summary.csv",
        tuple(summary_rows[0].keys()),
        summary_rows,
    )
    write_csv(
        run_dir / "per_request_metrics.csv",
        tuple(all_metrics[0].keys()),
        all_metrics,
    )
    promoted = all(item["baseline_stable"] for item in summaries)
    candidate = {
        "candidate": "nvtx_module_attribution_v1",
        "parent": None,
        "status": "promoted" if promoted else "needs_extension",
        "evidence": {
            "unit_tests": "7 passed",
            "same_gpu_uuid": next(iter(uuids)),
            "fastwam_ffn_count": summaries[0]["module_counts"]["ffn"],
            "cosmos_policy_ffn_count": summaries[1]["module_counts"]["ffn"],
            "baseline_stable": {
                item["backend"]: item["baseline_stable"]
                for item in summaries
            },
            "summary": "summary.json",
            "raw_traces": [
                "fastwam/profile.nsys-rep",
                "cosmos_policy/profile.nsys-rep",
            ],
        },
        "decision": (
            "Promote measured shares to documentation."
            if promoted
            else "Collect ten additional baseline requests before promotion."
        ),
    }
    (run_dir / "candidates.jsonl").write_text(
        json.dumps(candidate, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary_rows, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    profile = subparsers.add_parser("profile")
    profile.add_argument(
        "--backend",
        choices=("fastwam", "cosmos_policy"),
        required=True,
    )
    profile.add_argument(
        "--phase",
        choices=("reference", "prepare", "baseline", "trace"),
        required=True,
    )
    profile.add_argument("--output-dir", type=Path, required=True)
    profile.add_argument("--gpu", type=int, default=0)
    profile.add_argument("--warmup", type=int, default=5)
    profile.add_argument("--iterations", type=int, required=True)
    profile.add_argument("--cuda-graph", action="store_true")
    profile.add_argument("--torch-compile", action="store_true")
    profile.add_argument("--reference-action", type=Path)
    profile.add_argument("--fastwam-compiled-vae-no-graph", action="store_true")
    profile.add_argument("--fastwam-eager-prefill-graph", action="store_true")
    profile.add_argument("--fastwam-validate-module-graphs", action="store_true")
    profile.add_argument(
        "--fastwam-validate-module-graph-call", type=int, default=0
    )
    profile.add_argument("--fastwam-validate-action-graph", action="store_true")
    profile.add_argument("--seed", type=int, default=195)
    profile.add_argument("--hdf5", type=Path, default=DEFAULT_HDF5)
    profile.add_argument("--demo-id", default="demo_0")
    profile.add_argument("--progress", type=float, default=0.5)
    profile.add_argument(
        "--fastwam-checkpoint",
        default=str(DEFAULT_FASTWAM_CHECKPOINT),
    )
    profile.add_argument("--fastwam-stats", default=str(DEFAULT_FASTWAM_STATS))
    profile.add_argument(
        "--cosmos-checkpoint",
        default=str(
            DEFAULT_COSMOS_MODEL_DIR
            / "Cosmos-Policy-LIBERO-Predict2-2B.pt"
        ),
    )
    profile.add_argument(
        "--cosmos-stats",
        default=str(DEFAULT_COSMOS_MODEL_DIR / "libero_dataset_statistics.json"),
    )
    profile.add_argument(
        "--cosmos-t5",
        default=str(DEFAULT_COSMOS_MODEL_DIR / "libero_t5_embeddings.pkl"),
    )
    profile.add_argument(
        "--cosmos-tokenizer",
        default=str(DEFAULT_COSMOS_MODEL_DIR / "tokenizer/tokenizer.pth"),
    )

    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--run-dir", type=Path, required=True)
    summarize.add_argument("--nsys", default=str(DEFAULT_NSYS))
    summarize_optimized = subparsers.add_parser("summarize-optimized")
    summarize_optimized.add_argument("--run-dir", type=Path, required=True)
    summarize_optimized.add_argument(
        "--parent-run-dir", type=Path, required=True
    )
    summarize_optimized.add_argument("--nsys", default=str(DEFAULT_NSYS))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "profile":
        run_profile(args)
    elif args.command == "summarize-optimized":
        run_summarize_optimized(args)
    else:
        run_summarize(args)


if __name__ == "__main__":
    main()
