"""Qi model registration for the Orin SpaceDreamer pipeline."""
import json
from pathlib import Path

from qi.interfaces import PipelineOutput
from qi.models.spacedreamer.dense import REVISION, infer_dense, load_policy
from qi.specs import Capability, CapabilityReport, UnsupportedConfiguration


class SpaceDreamerPlugin:
    def describe(self, model, device):
        tasks = ("stack_cups", "plug_in_charger", "zipper_pulling",
                 "tennis_ball_stopping_left_arm", "tennis_ball_stopping_right_arm")
        features = tuple(f"variant:{t}" for t in tasks) + ( "precision:bf16", "precision:int4", "precision:int8", "execution:eager", "execution:cuda_graph", "reuse:none", "reuse:sparse_wam")
        status = "implemented" if device.target == "sm87" else "unsupported"
        return CapabilityReport("spacedreamer", device.target, tuple(Capability(f, status) for f in features))

    def validate(self, model, device, precision, execution, reuse):
        if (model.revision != REVISION or device.target != "sm87" or precision.overrides
                or execution.mode not in ("eager", "cuda_graph")
                or reuse.version != "1" or reuse.name not in ("none", "sparse_wam")):
            raise UnsupportedConfiguration("Expected the pinned 20-epoch release on SM87 with eager or CUDA Graph execution")
        sparse = reuse.name == "sparse_wam"
        keep = reuse.parameters.get("keep", 48)
        fused_sparse = reuse.parameters.get("fused_sparse", False)
        fused_ffn = reuse.parameters.get("fused_ffn", "none")
        if (reuse.parameters.keys() - {"keep", "fused_rope", "fused_sparse", "fused_ffn"}
                or (not sparse and "keep" in reuse.parameters)
                or type(reuse.parameters.get("fused_rope", False)) is not bool
                or type(fused_sparse) is not bool
                or fused_ffn not in ("none", "adaln", "gate", "both")
                or type(keep) is not int or not 1 <= keep <= 64):
            raise UnsupportedConfiguration("Invalid SpaceDreamer sparsity or fusion settings")
        if fused_sparse and (not sparse or keep == 64):
            raise UnsupportedConfiguration("Fused sparse execution requires a shortened video sequence")
        if fused_ffn != "none" and precision.scheme != "steerquant_native":
            raise UnsupportedConfiguration("Fused video FFN requires native SteerQuant")
        if precision.default in ("int4", "int8"):
            if precision.scheme not in ("steerquant_reference", "steerquant_native") or not precision.calibration:
                raise UnsupportedConfiguration("SteerQuant requires a matching four-step checkpoint")
            if precision.scheme == "steerquant_reference" and (sparse or execution.mode == "cuda_graph"):
                raise UnsupportedConfiguration("Reference quantization requires dense eager mode")
        elif precision.default != "bf16" or precision.scheme or precision.calibration:
            raise UnsupportedConfiguration("Invalid SpaceDreamer precision configuration")
        if Path(model.checkpoint).parent.name != model.variant:
            raise UnsupportedConfiguration("Checkpoint task differs from requested variant")
        if model.norm_stats or model.native_config or model.assets:
            raise UnsupportedConfiguration("The pinned task directory supplies its own config and normalization")
        schema = model.action_schema
        names = []
        for side in ("left", "right"):
            names.extend(f"{side}_joint_{i}" for i in range(1, 7))
            names.append(f"{side}_gripper")
        if (schema.names != tuple(names) or schema.units != (("rad",) * 6 + ("dataset_position",)) * 2
                or schema.representation != "absolute" or schema.interval_s != 0.05
                or schema.frame != "robot_joint_space" or schema.gripper != "dataset_native_position"):
            raise UnsupportedConfiguration("Action contract must match the R1 Lite 20 Hz dual-arm joint order")

    def build_pipeline(self, *, model, device, **specs):
        reuse = specs["reuse"]
        keep = reuse.parameters.get("keep", 48) if reuse.name == "sparse_wam" else 64
        return SpaceDreamerPipeline(
            model.checkpoint, device.device, specs["execution"].warmup,
            specs["precision"], execution_mode=specs["execution"].mode, keep=keep,
            fused_rope=reuse.parameters.get("fused_rope", False),
            fused_sparse=reuse.parameters.get("fused_sparse", False),
            fused_ffn=reuse.parameters.get("fused_ffn", "none"),
        )


class SpaceDreamerPipeline:
    def __init__(self, checkpoint, device, warmup, precision, *, execution_mode="eager", keep=64,
                 fused_rope=False, fused_sparse=False, fused_ffn="none"):
        self.warmup = warmup
        self.upstream, self.policy = load_policy(checkpoint, device)
        self.graph = None
        if execution_mode == "cuda_graph":
            from qi.models.spacedreamer.cuda_graph import DenoiseGraph
            self.graph = DenoiseGraph(self.policy)
        self.sparse = None
        if precision.default in ("int4", "int8"):
            from qi.models.spacedreamer.steerquant import install
            self.policy.qi_schedule = install(self.policy, precision.calibration, precision.scheme,
                                              json.loads(Path(checkpoint).with_name("checkpoint_metadata.json").read_text())["sha256"],
                                              bits=int(precision.default[3:]), keep=keep)
        if keep < 64 or fused_rope or fused_ffn != "none":
            from qi.models.spacedreamer.sparse import SparseDenoiser
            self.sparse = SparseDenoiser(self.policy, keep, fused_rope=fused_rope,
                                         fused_sparse=fused_sparse, fused_ffn=fused_ffn)

    def validate_request(self, request):
        if (request.mode != "action" or request.noise is not None
                or set(request.observation.cameras) != {"head_rgb", "depth_m"}
                or request.observation.context is not None
                or request.observation.prompt not in ("", self.policy.config["prompt"])):
            raise UnsupportedConfiguration("Expected recorded RGB, metric depth, state and the task prompt")
        options = request.sampler
        if (self.graph is not None or self.sparse is not None) and options.get("attention", "sdpa") != "sdpa":
            raise UnsupportedConfiguration("Graph and Sparse-WAM require SDPA")
        if (options.keys() - {"num_inference_steps", "alignment_trace", "profile_stages", "attention"}
                or options.get("num_inference_steps", 4) != 4
                or options.get("attention", "sdpa") not in ("sdpa", "fa2")
                or type(options.get("profile_stages", False)) is not bool
                or type(options.get("alignment_trace", False)) is not bool):
            raise UnsupportedConfiguration("Only four-step sampling is implemented")

    def prepare(self, requests):
        for request in requests:
            self.validate_request(request)
        self.policy._load_vae()
        for request in requests:
            for _ in range(self.warmup):
                self._infer(request)

    def run(self, request, session_id):
        self.validate_request(request)
        trace = None
        if request.sampler.get("alignment_trace"):
            from qi.models.spacedreamer.alignment import Trace
            trace = Trace()
        stats = {"alignment": trace} if trace is not None else {}
        stages = {} if request.sampler.get("profile_stages") else None
        actions = self._infer(request, trace, stages)
        if self.sparse is not None and self.sparse.keep < 64 and trace is not None:
            stats["video_indices"] = self.sparse.indices.cpu().tolist()
        if stages is not None:
            stats["stage_timings"] = stages
        return PipelineOutput(actions=actions, cache_stats=stats)

    def _infer(self, request, trace=None, stages=None):
        from qi.models.spacedreamer.attention import attention_route
        with attention_route(request.sampler.get("attention", "sdpa")):
            return infer_dense(self.upstream, self.policy, request.observation, request.seed, trace, stages,
                               graph=self.graph, sparse=self.sparse)

    def reset_session(self, session_id):
        self.policy.reset_episode()

    def close(self):
        self.graph = None
        self.sparse = None
        self.policy = None
