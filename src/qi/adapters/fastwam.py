"""FastWAM model factories and the model-independent adapter boundary."""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image

from qi.contracts import (
    ArtifactModality,
    InferenceMode,
    ModelProfile,
    PredictionArtifact,
    ResourceSpec,
    WAMCapabilities,
    WAMRequest,
)
from qi.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from qi.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from qi.quantization import (
    checkpoint_is_quantized,
    load_checkpoint_payload,
    prepare_model_for_quantized_checkpoint,
)
from qi.utils.image_utils import pil_frame_to_input_image, preprocess_real_images
from qi.utils.logging_config import get_logger

logger = get_logger(__name__)

REAL_CAMERA_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def dtype_from_mixed_precision(mixed_precision: str) -> torch.dtype:
    key = str(mixed_precision).strip().lower()
    if key in {"no", "fp32"}:
        return torch.float32
    if key == "fp16":
        return torch.float16
    if key == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported mixed precision: {mixed_precision}")


def dtype_from_resource(resource_spec: ResourceSpec) -> torch.dtype:
    return {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[resource_spec.dtype]


def load_config(
    config_dir: str | argparse.Namespace,
    task: str | None = None,
    mixed_precision: str | None = None,
    dataset_stats: str | None = None,
    *,
    load_text_encoder: bool | None = None,
) -> DictConfig:
    """Compose the training config used to construct an inference adapter."""

    if isinstance(config_dir, argparse.Namespace):
        args = config_dir
        config_dir = args.config_dir
        task = args.task
        mixed_precision = args.mixed_precision
        dataset_stats = args.dataset_stats

    if task is None or mixed_precision is None:
        raise ValueError("task and mixed_precision are required when composing config.")
    resolved_dir = str(Path(config_dir).expanduser().resolve())
    overrides = [f"task={task}", f"mixed_precision={mixed_precision}"]
    with initialize_config_dir(config_dir=resolved_dir, version_base="1.3"):
        cfg = compose(config_name="train", overrides=overrides)

    if load_text_encoder is not None:
        cfg.model.load_text_encoder = bool(load_text_encoder)
    if "data" in cfg:
        for split in ("train", "val"):
            if split in cfg.data:
                cfg.data[split].pretrained_norm_stats = dataset_stats
    return cfg


def _to_plain_dict(value: Any, *, name: str, default: dict[str, Any] | None = None) -> dict[str, Any]:
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True)
    if value is None:
        value = {} if default is None else default
    if not isinstance(value, dict):
        raise ValueError(f"`{name}` must resolve to a dict, got {type(value)}")
    return value


def _create_fastwam_variant(
    variant: str,
    *,
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config: Any,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config: Any = None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler: Any = None,
    action_scheduler: Any = None,
    loss: Any = None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> Any:
    if variant == "fastwam":
        from qi.models.wan22.fastwam import FastWAM as model_class
    elif variant == "fastwam_joint":
        from qi.models.wan22.fastwam_joint import FastWAMJoint as model_class
    elif variant == "fastwam_sparse_joint":
        from qi._vendor.fastwam_joint.fastwam_joint import FastWAMJoint as model_class
    elif variant == "fastwam_idm":
        from qi.models.wan22.fastwam_idm import FastWAMIDM as model_class
    else:
        raise ValueError(f"Unknown FastWAM variant: {variant}")

    video_dit_config = _to_plain_dict(
        video_dit_config,
        name="video_dit_config",
    )
    action_dit_config = _to_plain_dict(
        action_dit_config,
        name="action_dit_config",
    )
    video_scheduler = _to_plain_dict(video_scheduler, name="video_scheduler")
    action_scheduler = _to_plain_dict(action_scheduler, name="action_scheduler")
    loss = _to_plain_dict(loss, name="loss")

    required_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_scheduler_keys - set(action_scheduler)
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    return model_class.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
    )


def create_fastwam(**kwargs: Any) -> Any:
    return _create_fastwam_variant("fastwam", **kwargs)


def create_fastwam_joint(**kwargs: Any) -> Any:
    return _create_fastwam_variant("fastwam_joint", **kwargs)


def create_fastwam_idm(**kwargs: Any) -> Any:
    return _create_fastwam_variant("fastwam_idm", **kwargs)


def _variant_from_config(cfg: DictConfig) -> str:
    target = str(cfg.model.get("_target_", ""))
    if target.endswith("create_fastwam_joint"):
        return "fastwam_joint"
    if target.endswith("create_fastwam_idm"):
        return "fastwam_idm"
    if target.endswith("create_fastwam"):
        return "fastwam"
    raise ValueError(f"Unsupported FastWAM model target: {target!r}")


def _default_num_video_frames(cfg: DictConfig) -> int:
    num_frames = int(cfg.data.train.num_frames)
    ratio = int(cfg.data.train.get("action_video_freq_ratio", 1))
    return ((num_frames - 1) // ratio) + 1


def _default_action_horizon(cfg: DictConfig) -> int:
    return int(cfg.data.train.num_frames) - 1


def _load_cached_context(
    cache_dir: str | Path,
    formatted_prompt: str,
    context_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    cache_dir = Path(cache_dir)
    cache_hash = hashlib.sha256(formatted_prompt.encode("utf-8")).hexdigest()
    cache_path = cache_dir / f"{cache_hash}.t5_len{context_len}.wan22ti2v5b.pt"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Missing text embedding cache: {cache_path}. "
            "Run scripts/precompute_text_embeds.py for this prompt, or load the text encoder."
        )
    payload = torch.load(cache_path, map_location="cpu")
    context = payload["context"]
    context_mask = payload["mask"].bool()
    if context.ndim != 2 or context_mask.ndim != 1:
        raise ValueError(
            f"Invalid cached context shapes in {cache_path}: "
            f"{context.shape}, {context_mask.shape}"
        )
    if context.shape[0] != context_len or context_mask.shape[0] != context_len:
        raise ValueError(
            f"Cached context length mismatch in {cache_path}: "
            f"context={context.shape[0]}, mask={context_mask.shape[0]}, "
            f"expected={context_len}"
        )
    context = context.clone()
    context[~context_mask] = 0.0
    return context, torch.ones_like(context_mask, dtype=torch.bool)


class FastWAMAdapter:
    """Translate model-independent requests to FastWAM's concrete API."""

    def __init__(
        self,
        *,
        model: Any,
        cfg: DictConfig,
        processor: Any,
        resource_spec: ResourceSpec,
        profile: ModelProfile,
        variant: str,
        context_cache_dir: str | Path | None = None,
    ) -> None:
        self._model = model
        self._cfg = cfg
        self._processor = processor
        self._resource_spec = resource_spec
        self._profile = profile
        self._variant = variant
        self._context_cache_dir = (
            None if context_cache_dir is None else Path(context_cache_dir)
        )
        self._context_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._closed = False
        is_base = variant == "fastwam"
        self._capabilities = WAMCapabilities(
            modes=frozenset(
                {InferenceMode.ACTION, InferenceMode.VIDEO, InferenceMode.JOINT}
            ),
            expert_cache=True,
            cuda_graph=is_base,
            torch_compile=True,
            on_device_output=is_base,
        )

    @classmethod
    def from_config(
        cls,
        *,
        cfg: DictConfig,
        ckpt: str,
        dataset_stats: str,
        resource_spec: ResourceSpec,
        context_cache_dir: str | Path | None = None,
        strict_checkpoint: bool = False,
    ) -> "FastWAMAdapter":
        model_dtype = dtype_from_resource(resource_spec)
        model = instantiate(
            cfg.model,
            model_dtype=model_dtype,
            device=resource_spec.device,
        )
        model.cfg = cfg

        payload = load_checkpoint_payload(ckpt)
        if strict_checkpoint:
            if checkpoint_is_quantized(payload):
                raise ValueError("v2 prepare expects an unquantized native checkpoint")
            if "mot" not in payload:
                raise ValueError("v2 requires a complete MoT checkpoint")
            expected = model.mot.state_dict()
            actual = payload["mot"]
            missing = set(expected) - set(actual)
            unexpected = set(actual) - set(expected)
            mismatched = [key for key in set(expected) & set(actual)
                          if tuple(expected[key].shape) != tuple(actual[key].shape)]
            if missing or unexpected or mismatched:
                raise ValueError(f"Incomplete MoT checkpoint: missing={sorted(missing)}, "
                                 f"unexpected={sorted(unexpected)}, shape_mismatch={mismatched}")
            if model.proprio_encoder is not None and "proprio_encoder" not in payload:
                raise ValueError("Checkpoint is missing the proprioception encoder")
        if checkpoint_is_quantized(payload):
            quant_cfg = prepare_model_for_quantized_checkpoint(model, payload)
            logger.info(
                "Detected quantized checkpoint: algo=%s bits=%s backend=%s.",
                quant_cfg.algo,
                quant_cfg.bits,
                quant_cfg.backend,
            )

        payload = model.load_checkpoint(ckpt)
        model.eval()
        logger.info("Loaded checkpoint %s with keys %s.", ckpt, sorted(payload.keys()))
        if resource_spec.torch_compile:
            logging.getLogger("torch._dynamo").setLevel(logging.WARNING)
            logger.info("torch.compile enabled on FastWAM inference modules")
        if resource_spec.cuda_graph or resource_spec.torch_compile:
            model._setup_graph_mgr(torch_compile=resource_spec.torch_compile)
            logger.info(
                "FastWAM graph manager initialized (cuda_graph=%s, torch_compile=%s)",
                resource_spec.cuda_graph,
                resource_spec.torch_compile,
            )

        processor = instantiate(cfg.data.train.processor)
        stats = load_dataset_stats_from_json(dataset_stats)
        processor.set_normalizer_from_stats(stats)
        processor.eval()

        variant = _variant_from_config(cfg)
        model_id = str(cfg.model.get("model_id", "")) or None
        profile = ModelProfile(
            adapter="fastwam",
            family="wan2.2",
            variant=variant,
            model_id=model_id,
            checkpoint=str(Path(ckpt).expanduser()),
            metadata={
                "action_horizon": _default_action_horizon(cfg),
                "num_video_frames": _default_num_video_frames(cfg),
            },
        )
        return cls(
            model=model,
            cfg=cfg,
            processor=processor,
            resource_spec=resource_spec,
            profile=profile,
            variant=variant,
            context_cache_dir=context_cache_dir,
        )

    @property
    def capabilities(self) -> WAMCapabilities:
        return self._capabilities

    @property
    def profile(self) -> ModelProfile:
        return self._profile

    @property
    def model(self) -> Any:
        """Expose the loaded FastWAM model for read-only analysis tooling."""

        return self._model

    def set_ffn_observer(self, observer: Any | None) -> None:
        """Attach an FFN analysis observer to both MoT experts."""

        self._model.mot.set_ffn_observer(observer)

    def infer(self, request: WAMRequest) -> tuple[PredictionArtifact, ...]:
        if self._closed:
            raise RuntimeError("FastWAMAdapter is closed.")
        observation = request.observation
        options = request.options
        input_image = self._prepare_visual(observation)
        proprio = self._prepare_state(observation.state)
        prompt, context, context_mask = self._prepare_text(
            observation.prompt,
            observation.context,
            observation.context_mask,
        )
        action_horizon = options.action_horizon or _default_action_horizon(self._cfg)
        num_video_frames = options.num_video_frames or _default_num_video_frames(
            self._cfg
        )
        cuda_graph = (
            self._resource_spec.cuda_graph
            if options.cuda_graph is None
            else options.cuda_graph
        )

        common = {
            "prompt": prompt,
            "input_image": input_image,
            "action_horizon": action_horizon,
            "proprio": proprio,
            "context": context,
            "context_mask": context_mask,
            "negative_prompt": options.negative_prompt,
            "text_cfg_scale": options.text_cfg_scale,
            "num_inference_steps": options.num_inference_steps,
            "sigma_shift": options.sigma_shift,
            "seed": options.seed,
            "rand_device": options.rand_device,
            "tiled": options.tiled,
            "expert_cache": options.expert_cache,
            "expert_cache_reuse_steps": options.expert_cache_reuse_steps,
            "expert_cache_warmup_steps": options.expert_cache_warmup_steps,
            "expert_cache_cooldown_steps": options.expert_cache_cooldown_steps,
        }

        if request.mode is InferenceMode.ACTION:
            if options.return_on_device and not self.capabilities.on_device_output:
                raise ValueError(
                    f"{self._variant} does not support on-device action output."
                )
            if self._variant != "fastwam":
                common["num_video_frames"] = num_video_frames
            else:
                common["cuda_graph"] = bool(cuda_graph)
                common["return_on_device"] = options.return_on_device
            with torch.no_grad():
                output = self._model.infer_action(**common)
        else:
            common["num_video_frames"] = num_video_frames
            common["action"] = None
            if self._variant == "fastwam":
                infer_kwargs = dict(common)
                infer_kwargs["num_frames"] = infer_kwargs.pop("num_video_frames")
                infer_kwargs["action_cfg_scale"] = options.action_cfg_scale
                infer_kwargs["time_inference"] = options.time_inference
                infer_kwargs["cuda_graph"] = bool(cuda_graph)
                with torch.no_grad():
                    output = self._model.infer(**infer_kwargs)
            else:
                with torch.no_grad():
                    output = self._model.infer_joint(**common)

        artifacts: list[PredictionArtifact] = []
        if request.mode in {InferenceMode.ACTION, InferenceMode.JOINT}:
            action = self._denormalize_action(output["action"])
            artifacts.append(
                self._artifact(
                    request,
                    ArtifactModality.ACTION,
                    action,
                    normalized=False,
                )
            )
        if request.mode in {InferenceMode.VIDEO, InferenceMode.JOINT}:
            artifacts.append(
                self._artifact(
                    request,
                    ArtifactModality.VIDEO,
                    output["video"],
                    num_frames=len(output["video"]),
                )
            )
        return tuple(artifacts)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._context_cache.clear()
        self._processor = None
        self._model = None

    def _artifact(
        self,
        request: WAMRequest,
        modality: ArtifactModality,
        payload: Any,
        **metadata: Any,
    ) -> PredictionArtifact:
        return PredictionArtifact(
            modality=modality,
            payload=payload,
            request_id=request.request_id,
            sequence_id=request.observation.sequence_id,
            source=request.source,
            model_profile=self.profile,
            metadata=metadata,
        )

    def _prepare_visual(self, observation: Any) -> torch.Tensor:
        if observation.cameras is not None:
            missing = [key for key in REAL_CAMERA_KEYS if key not in observation.cameras]
            if missing:
                raise ValueError(f"Observation is missing required camera keys: {missing}")
            return preprocess_real_images(
                cam_high=np.asarray(observation.cameras["cam_high"]),
                cam_left_wrist=np.asarray(observation.cameras["cam_left_wrist"]),
                cam_right_wrist=np.asarray(observation.cameras["cam_right_wrist"]),
                device=torch.device(self._resource_spec.device),
                dtype=dtype_from_resource(self._resource_spec),
            )

        frame = observation.condition_frame
        if isinstance(frame, torch.Tensor):
            if frame.ndim == 3:
                frame = frame.unsqueeze(0)
            if frame.ndim != 4 or frame.shape[0] != 1 or frame.shape[1] != 3:
                raise ValueError(
                    "condition_frame tensor must be [3,H,W] or [1,3,H,W], "
                    f"got {tuple(frame.shape)}"
                )
            if not frame.is_floating_point():
                frame = frame.to(torch.float32).div(255.0).mul(2.0).sub(1.0)
            return frame.to(
                device=self._resource_spec.device,
                dtype=dtype_from_resource(self._resource_spec),
            )
        if isinstance(frame, np.ndarray):
            frame = Image.fromarray(np.asarray(frame, dtype=np.uint8))
        if isinstance(frame, Image.Image):
            return pil_frame_to_input_image(
                frame,
                device=torch.device(self._resource_spec.device),
                dtype=dtype_from_resource(self._resource_spec),
            )
        raise TypeError(f"Unsupported condition_frame type: {type(frame)}")

    def _prepare_state(self, state: Any | None) -> torch.Tensor | None:
        if state is None:
            return None
        if self._processor is None:
            raise RuntimeError("FastWAM processor is not loaded.")
        state_meta = list(self._processor.shape_meta["state"])
        if isinstance(state, Mapping):
            raw = {
                key: torch.as_tensor(value, dtype=torch.float32).reshape(1, -1)
                for key, value in state.items()
            }
        else:
            if len(state_meta) != 1:
                raise ValueError(
                    "A mapping is required when processor shape_meta contains "
                    "multiple state keys."
                )
            raw = {
                state_meta[0]["key"]: torch.as_tensor(
                    state,
                    dtype=torch.float32,
                ).reshape(1, -1)
            }
        batch = {"state": raw}
        batch = self._processor.action_state_transform(batch)
        batch = self._processor.normalizer.forward(batch)
        batch = self._processor.action_state_merger.forward(batch)
        proprio = batch["state"]
        if proprio.shape[0] != 1:
            raise ValueError(f"Expected one state observation, got {tuple(proprio.shape)}")
        return proprio.squeeze(0)

    def _prepare_text(
        self,
        prompt: str | None,
        context: Any | None,
        context_mask: Any | None,
    ) -> tuple[str | None, torch.Tensor | None, torch.Tensor | None]:
        if context is not None:
            if prompt is not None:
                raise ValueError("prompt and context/context_mask are mutually exclusive.")
            return (
                None,
                torch.as_tensor(context),
                torch.as_tensor(context_mask, dtype=torch.bool),
            )
        if prompt is None:
            raise ValueError("Observation must provide prompt or context/context_mask.")

        if bool(self._cfg.model.get("load_text_encoder", False)):
            return prompt, None, None

        formatted = (
            prompt if prompt.startswith("<|startoftext|>") else DEFAULT_PROMPT.format(task=prompt)
        )
        if formatted not in self._context_cache:
            cache_dir = self._context_cache_dir or self._cfg.data.train.get(
                "text_embedding_cache_dir"
            )
            if cache_dir is None:
                raise ValueError(
                    "No context cache dir found. Provide context/context_mask or "
                    "load the text encoder."
                )
            context_len = int(self._cfg.data.train.get("context_len", 128))
            self._context_cache[formatted] = _load_cached_context(
                cache_dir,
                formatted,
                context_len,
            )
        cached_context, cached_mask = self._context_cache[formatted]
        return None, cached_context, cached_mask

    def _denormalize_action(self, action: torch.Tensor) -> torch.Tensor:
        if self._processor is None:
            raise RuntimeError("FastWAM processor is not loaded.")
        if action.ndim == 3 and action.shape[0] == 1:
            action = action.squeeze(0)
        if action.ndim != 2:
            raise ValueError(f"Expected normalized action [T,D], got {tuple(action.shape)}")
        action = action.detach().to(dtype=torch.float32)

        pieces: list[torch.Tensor] = []
        offset = 0
        for meta in self._processor.shape_meta["action"]:
            width = int(meta["shape"])
            piece = action[:, offset : offset + width]
            normalizer = self._processor.normalizer.normalizers["action"][meta["key"]]
            scale = normalizer.scale.to(device=piece.device, dtype=torch.float32)
            bias = normalizer.offset.to(device=piece.device, dtype=torch.float32)
            pieces.append((piece - bias) / scale)
            offset += width
        if not pieces:
            raise ValueError("Processor has no action fields.")
        return torch.cat(pieces, dim=-1).contiguous()


def build_fastwam_adapter(
    *,
    resource_spec: ResourceSpec,
    ckpt: str,
    dataset_stats: str,
    cfg: DictConfig | None = None,
    config_dir: str = "configs",
    task: str = "real_cleaning_uncond_3cam_384_1e-4",
    load_text_encoder: bool = True,
    context_cache_dir: str | Path | None = None,
    strict_checkpoint: bool = False,
) -> FastWAMAdapter:
    if cfg is None:
        mixed_precision = {
            "fp32": "no",
            "fp16": "fp16",
            "bf16": "bf16",
        }[resource_spec.dtype]
        cfg = load_config(
            config_dir=config_dir,
            task=task,
            mixed_precision=mixed_precision,
            dataset_stats=dataset_stats,
            load_text_encoder=load_text_encoder,
        )
    elif load_text_encoder is not None:
        cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
        cfg.model.load_text_encoder = bool(load_text_encoder)
    return FastWAMAdapter.from_config(
        cfg=cfg,
        ckpt=ckpt,
        dataset_stats=dataset_stats,
        resource_spec=resource_spec,
        context_cache_dir=context_cache_dir,
        strict_checkpoint=strict_checkpoint,
    )
