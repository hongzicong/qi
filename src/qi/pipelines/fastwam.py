"""Model adapter reusing FastWAM's native preprocessing and normalization."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import numpy as np

from qi.interfaces import PipelineOutput
from qi.specs import Capability, CapabilityReport, UnsupportedConfiguration


def create_fastwam_joint(**kwargs):
    # The pinned sparse implementation is isolated from existing research hooks.
    from qi.adapters.fastwam import _create_fastwam_variant
    return _create_fastwam_variant("fastwam_sparse_joint", **kwargs)


def _text_encoder_enabled(native_model, assets):
    """Preserve the checkpoint setting unless an asset explicitly overrides it."""
    value = assets.get("load_text_encoder", native_model.get("load_text_encoder", True))
    if isinstance(value, str):
        if value.lower() not in {"true", "false"}:
            raise ValueError("load_text_encoder must be true or false")
        return value.lower() == "true"
    if not isinstance(value, bool):
        raise ValueError("load_text_encoder must be a boolean")
    return value


class FastWAMPlugin:
    def describe(self, model, device):
        features = [f"variant:{v}" for v in ("fastwam", "fastwam_joint", "fastwam_idm")]
        features += ["precision:bf16", "precision:int4", "precision:int8", "precision:fp8", "execution:eager", "reuse:none", "reuse:fixed_step"]
        if model.variant == "fastwam_joint":
            features += ["reuse:sparse_wam"]
        return CapabilityReport("fastwam", device.target, tuple(Capability(f, "implemented") for f in features))

    def validate(self, model, device, precision, execution, reuse):
        if device.target != "sm90":
            raise UnsupportedConfiguration("v2 model validation currently targets H200 / sm90")
        from qi.precision import validate_precision
        validate_precision(precision, reuse=reuse, model_family="fastwam")
        if not model.norm_stats or model.native_config is None:
            raise ValueError("FastWAM requires native_config and norm_stats")
        if reuse.version != "1":
            raise UnsupportedConfiguration("Unknown reuse implementation version")
        allowed = {"reuse_steps", "warmup_steps", "cooldown_steps"} if reuse.name == "fixed_step" else set()
        if set(reuse.parameters) - allowed:
            raise UnsupportedConfiguration("Unsupported reuse parameters")
        for path in (model.checkpoint, model.norm_stats):
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        # Baseline loading materializes BF16 weights before any packing.
        from qi.hardware import probe_device
        info = probe_device(device)
        required = Path(model.checkpoint).stat().st_size + 2 * 1024**3
        budget = info.free_memory
        if device.memory_budget_gb is not None:
            budget = min(budget, int(device.memory_budget_gb * 1024**3))
        if required > budget:
            raise UnsupportedConfiguration(
                f"Checkpoint baseline needs at least {required/1024**3:.1f} GiB "
                f"(weights + 2 GiB reserve); available budget {budget/1024**3:.1f} GiB"
            )

    def load_weights(self, model, device, precision, *, execution=None, reuse=None):
        import torch
        from omegaconf import OmegaConf
        from qi.adapters.fastwam import build_fastwam_adapter, _variant_from_config
        from qi.contracts import ResourceSpec
        from qi.specs import ReuseSpec
        from qi.utils.config_resolvers import register_default_resolvers
        register_default_resolvers()
        reuse = reuse or ReuseSpec()
        torch.cuda.set_device(device.device)
        cfg = OmegaConf.load(model.native_config) if isinstance(model.native_config, str) else OmegaConf.create(model.native_config)
        # Released configs retain the original training package name.
        def migrate_targets(value):
            if isinstance(value,dict):
                return {key: ('qi.'+item[len('fastwam.'):] if key=='_target_'
                              and isinstance(item,str) and item.startswith('fastwam.')
                              else migrate_targets(item)) for key,item in value.items()}
            if isinstance(value,list): return [migrate_targets(item) for item in value]
            return value
        cfg = OmegaConf.create(migrate_targets(OmegaConf.to_container(cfg,resolve=False)))
        # Configs from upstream may refer to a different factory location.
        target = str(cfg.model._target_).rsplit('.', 1)[-1]
        cfg.model._target_ = f"qi.adapters.fastwam.{target}"
        if _variant_from_config(cfg) != model.variant:
            raise ValueError("ModelSpec.variant disagrees with checkpoint config")
        if reuse.name == "sparse_wam":
            cfg.model._target_ = "qi.pipelines.fastwam.create_fastwam_joint"
        for key in ("model_id", "tokenizer_model_id"):
            if key in model.assets:
                cfg.model[key] = model.assets[key]
        cfg.model.skip_dit_load_from_pretrain = True
        return build_fastwam_adapter(
            resource_spec=ResourceSpec(device=device.device, dtype="bf16", cuda_graph=False, torch_compile=False),
            ckpt=model.checkpoint, dataset_stats=model.norm_stats, cfg=cfg,
            load_text_encoder=_text_encoder_enabled(cfg.model, model.assets),
            context_cache_dir=model.assets.get("context_cache_dir"), strict_checkpoint=True,
        )

    def preprocess(self, observation):
        from qi.contracts import ObservationBundle
        visual = ({'condition_frame': observation.cameras['condition']}
                  if set(observation.cameras)=={'condition'} else {'cameras': observation.cameras})
        return ObservationBundle(**visual, state=observation.state,
            prompt=None if observation.context is not None else observation.prompt,
            context=observation.context, context_mask=observation.context_mask,
            sequence_id=observation.sequence_id, frame_index=observation.sequence)

    def postprocess(self, artifacts):
        output=PipelineOutput()
        for artifact in artifacts:
            if artifact.modality.value=='action':
                payload=artifact.payload
                if hasattr(payload,'detach'):
                    payload=payload.detach().float().cpu().numpy()
                output.actions=np.asarray(payload,dtype=np.float32)
            else:
                output.video=artifact.payload
        return output

    def build_pipeline(self, **specs):
        return FastWAMPipeline(**specs)


class FastWAMPipeline:
    def __init__(self, *, model, device, precision, execution, reuse):
        from qi.precision import PrecisionPreparation
        self.quantization = PrecisionPreparation(precision, "fastwam")
        self.spec, self.execution, self.reuse = model, execution, reuse
        self.adapter = FastWAMPlugin().load_weights(model, device, precision, execution=execution, reuse=reuse)
        expected_dim = sum(int(meta['shape']) for meta in self.adapter._processor.shape_meta['action'])
        if expected_dim != len(model.action_schema.names):
            self.adapter.close()
            raise ValueError('ActionSchema dimensions disagree with the checkpoint processor')
        self._active_session = None

    def _request(self, request):
        from qi.contracts import WAMRequest, InferenceOptions
        if request.noise is not None:
            raise UnsupportedConfiguration("FastWAM native sampler currently accepts a seed, not explicit noise")
        allowed = {"action_horizon", "num_video_frames", "num_inference_steps", "negative_prompt",
                   "text_cfg_scale", "action_cfg_scale", "sigma_shift", "tiled", "rand_device"}
        if set(request.sampler) - allowed:
            raise ValueError(f"Unsupported sampler options: {set(request.sampler) - allowed}")
        obs = request.observation
        options = dict(request.sampler)
        if self.reuse.name == "sparse_wam":
            for key, expected in {"num_inference_steps": 10, "text_cfg_scale": 1.0,
                                  "action_horizon": 32, "num_video_frames": 9,
                                  "sigma_shift": 5.0, "action_cfg_scale": 1.0}.items():
                if key in options and options[key] != expected:
                    raise UnsupportedConfiguration(f"Pinned FastWAM Sparse-WAM requires {key}={expected}")
                options[key] = expected
            if request.mode != "action":
                raise UnsupportedConfiguration("Pinned persistent sparse FastWAM path is action-only")
        if request.mode == "action" and options.get("action_cfg_scale", 1.0) != 1.0:
            raise UnsupportedConfiguration("Native action-only inference does not implement action_cfg_scale")
        if self.reuse.name == "fixed_step":
            options.update(expert_cache=True, **{f"expert_cache_{k}": v for k,v in self.reuse.parameters.items()})
        return WAMRequest(
            observation=FastWAMPlugin().preprocess(obs), mode=request.mode,
            options=InferenceOptions(**options, seed=request.seed, cuda_graph=False), request_id=request.request_id,
        )

    @property
    def precision_plan(self):
        return self.quantization.plan

    def prepare(self, requests):
        for request in requests:
            self._request(request)
        try:
            self.quantization.prepare(self.adapter.model, requests, lambda r: self.run(r, "calibration"))
            for request in requests:
                for _ in range(self.execution.warmup):
                    self.run(request, "prepare")
        finally:
            self.reset_session(None)

    def run(self, request, session_id):
        if self._active_session != session_id:
            self.adapter._context_cache.clear()
            self._active_session = session_id
        native = self._request(request)
        context = nullcontext()
        if self.reuse.name == "sparse_wam":
            from qi._vendor.fastwam_joint.fastwam_joint_version1 import FastWAMJointVersion1Controller
            context = FastWAMJointVersion1Controller(mot=self.adapter.model.mot,
                num_steps=10, torch_compile=False, cuda_graph=False)
        with context as controller:
            artifacts = self.adapter.infer(native)
        output = FastWAMPlugin().postprocess(artifacts)
        if controller is not None:
            output.cache_stats = controller.summary()
        return output

    def reset_session(self, session_id):
        # Retain only the active session's cache, bounding memory independently
        # of the number of live sessions. Resetting another session is a no-op.
        if session_id is None or session_id == self._active_session:
            self.adapter._context_cache.clear()
            self._active_session = None

    def close(self):
        self.reset_session(None)
        self.adapter.close()
