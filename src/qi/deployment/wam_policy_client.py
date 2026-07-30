"""WAM policy adapter with an RTC-compatible client interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from qi import (
    ArtifactModality,
    InferenceMode,
    InferenceOptions,
    ObservationBundle,
    WAMRequest,
    create_runner,
)
from qi.utils.config_resolvers import register_default_resolvers

register_default_resolvers()


IMAGE_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


@dataclass(frozen=True)
class WAMPolicyConfig:
    """Configuration needed to load WAM as a policy backend."""

    ckpt: str
    dataset_stats: str
    task: str = "real_cleaning_uncond_3cam_384_1e-4"
    config_dir: str = "configs"
    train_config: str | None = None
    device: str = "cuda:0"
    mixed_precision: str = "bf16"
    prompt: str = "clean the table"
    context_cache_dir: str | None = None
    use_text_encoder: bool = False
    action_horizon: int = 32
    num_inference_steps: int = 10
    seed: int = 42
    rand_device: str = "cpu"
    expert_cache: bool = False
    expert_cache_reuse_steps: int = 1
    expert_cache_warmup_steps: int = 1
    expert_cache_cooldown_steps: int = 1
    cuda_graph: bool = False
    torch_compile: bool = False

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any], base_dir: str | Path | None = None) -> "WAMPolicyConfig":
        """Build config from a deployment YAML mapping.

        The mapping may either contain these keys directly or under a
        top-level ``wam`` section.
        """
        raw = payload.get("wam", payload)
        if not isinstance(raw, Mapping):
            raise TypeError("Expected a mapping or a top-level `wam` mapping.")

        def get(name: str, default: Any = None) -> Any:
            return raw[name] if name in raw else default

        def bool_value(name: str, default: bool = False) -> bool:
            value = get(name, default)
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "y", "on"}
            return bool(value)

        def path_value(name: str, required: bool = False) -> str | None:
            value = get(name)
            if value is None:
                if required:
                    raise ValueError(f"Missing required WAM policy config key: {name}")
                return None
            path = Path(str(value)).expanduser()
            if not path.is_absolute() and base_dir is not None:
                path = Path(base_dir).expanduser() / path
            return str(path)

        return cls(
            ckpt=path_value("ckpt", required=True) or "",
            dataset_stats=path_value("dataset_stats", required=True) or "",
            task=str(get("task", cls.task)),
            config_dir=path_value("config_dir") or cls.config_dir,
            train_config=path_value("train_config"),
            device=str(get("device", cls.device)),
            mixed_precision=str(get("mixed_precision", cls.mixed_precision)),
            prompt=str(get("prompt", cls.prompt)),
            context_cache_dir=path_value("context_cache_dir"),
            use_text_encoder=bool_value("use_text_encoder", cls.use_text_encoder),
            action_horizon=int(get("action_horizon", cls.action_horizon)),
            num_inference_steps=int(get("num_inference_steps", cls.num_inference_steps)),
            seed=int(get("seed", cls.seed)),
            rand_device=str(get("rand_device", cls.rand_device)),
            expert_cache=bool_value("expert_cache", cls.expert_cache),
            expert_cache_reuse_steps=int(get("expert_cache_reuse_steps", cls.expert_cache_reuse_steps)),
            expert_cache_warmup_steps=int(get("expert_cache_warmup_steps", cls.expert_cache_warmup_steps)),
            expert_cache_cooldown_steps=int(get("expert_cache_cooldown_steps", cls.expert_cache_cooldown_steps)),
            cuda_graph=bool_value("cuda_graph", cls.cuda_graph),
            torch_compile=bool_value("torch_compile", cls.torch_compile),
        )


@dataclass
class WAMObservation:
    cam_high: np.ndarray
    cam_left_wrist: np.ndarray
    cam_right_wrist: np.ndarray
    state: np.ndarray
    prompt: str


class WAMPolicyClient:
    """Local WAM policy client compatible with RTC-style deployment code."""

    def __init__(self, config: WAMPolicyConfig | Mapping[str, Any]):
        self.config = config if isinstance(config, WAMPolicyConfig) else WAMPolicyConfig.from_mapping(config)
        self.cfg = self._load_config()
        self.runner = create_runner(
            cfg=self.cfg,
            ckpt=self.config.ckpt,
            dataset_stats=self.config.dataset_stats,
            device=self.config.device,
            mixed_precision=self.config.mixed_precision,
            torch_compile=self.config.torch_compile,
            cuda_graph=self.config.cuda_graph,
            load_text_encoder=self.config.use_text_encoder,
            context_cache_dir=self.config.context_cache_dir,
        )

        self.observation: WAMObservation | None = None

    def update_observation(self, obs: Mapping[str, Any]) -> None:
        """Store the latest RTC-style observation for the next ``get_action`` call."""
        images = obs.get("images")
        if not isinstance(images, Mapping):
            raise ValueError("Observation must contain an `images` mapping.")

        missing = [key for key in IMAGE_KEYS if key not in images or images[key] is None]
        if missing:
            raise ValueError(f"Observation is missing required image keys: {missing}")

        if "state" not in obs:
            raise ValueError("Observation must contain a `state` vector.")

        prompt = str(obs.get("prompt", self.config.prompt))
        self.observation = WAMObservation(
            cam_high=np.asarray(images["cam_high"]),
            cam_left_wrist=np.asarray(images["cam_left_wrist"]),
            cam_right_wrist=np.asarray(images["cam_right_wrist"]),
            state=np.asarray(obs["state"], dtype=np.float32),
            prompt=prompt,
        )

    def get_action(self) -> np.ndarray:
        """Run WAM inference and return a denormalized ``[T,D]`` action chunk.

        ``D`` is the checkpoint's action dimension (14 for dual-arm, 7 for a
        single arm); the policy stack is action-dim agnostic.
        """
        if self.observation is None:
            raise RuntimeError("Policy observation is empty. Call update_observation(obs) before get_action().")

        request = WAMRequest(
            observation=ObservationBundle(
                cameras={
                    "cam_high": self.observation.cam_high,
                    "cam_left_wrist": self.observation.cam_left_wrist,
                    "cam_right_wrist": self.observation.cam_right_wrist,
                },
                state=self.observation.state,
                prompt=self.observation.prompt,
                source="deployment.wam_policy_client",
            ),
            mode=InferenceMode.ACTION,
            options=InferenceOptions(
                action_horizon=self.config.action_horizon,
                num_inference_steps=self.config.num_inference_steps,
                seed=self.config.seed,
                rand_device=self.config.rand_device,
                expert_cache=self.config.expert_cache,
                expert_cache_reuse_steps=self.config.expert_cache_reuse_steps,
                expert_cache_warmup_steps=self.config.expert_cache_warmup_steps,
                expert_cache_cooldown_steps=self.config.expert_cache_cooldown_steps,
                cuda_graph=self.config.cuda_graph,
            ),
        )
        artifacts = self.runner.infer(request)
        action = next(
            artifact.payload
            for artifact in artifacts
            if artifact.modality is ArtifactModality.ACTION
        )
        if hasattr(action, "detach"):
            action = action.detach().cpu().numpy()
        return np.asarray(action, dtype=np.float32)

    def reset(self) -> None:
        """Clear per-episode observation state."""
        self.observation = None

    def close(self) -> None:
        """Release the model and its device resources."""
        self.observation = None
        self.runner.close()

    def _load_config(self) -> DictConfig:
        if self.config.train_config:
            cfg = OmegaConf.load(self.config.train_config)
            if not isinstance(cfg, DictConfig):
                raise ValueError(f"Expected DictConfig in {self.config.train_config}, got {type(cfg)}")
            if self.config.use_text_encoder:
                cfg.model.load_text_encoder = True
            return cfg

        config_dir = str(Path(self.config.config_dir).expanduser().resolve())
        overrides = [f"task={self.config.task}", f"mixed_precision={self.config.mixed_precision}"]
        if self.config.use_text_encoder:
            overrides.append("model.load_text_encoder=true")
        with initialize_config_dir(config_dir=config_dir, version_base="1.3"):
            return compose(config_name="train", overrides=overrides)
