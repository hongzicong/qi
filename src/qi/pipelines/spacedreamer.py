"""Qi model registration for the Orin BF16 eager SpaceDreamer baseline."""
from qi.interfaces import PipelineOutput
from qi.models.spacedreamer.dense import REVISION, infer_dense, load_policy
from qi.specs import Capability, CapabilityReport, UnsupportedConfiguration


class SpaceDreamerPlugin:
    def describe(self, model, device):
        features = ("variant:stack_cups", "precision:bf16", "execution:eager", "reuse:none")
        status = "implemented" if device.target == "sm87" else "unsupported"
        return CapabilityReport("spacedreamer", device.target, tuple(Capability(f, status) for f in features))

    def validate(self, model, device, precision, execution, reuse):
        if (model.revision != REVISION or device.target != "sm87" or precision.overrides
                or precision.scheme or precision.calibration or reuse.version != "1" or reuse.parameters):
            raise UnsupportedConfiguration("Expected pinned cup_20 on sm87, dense BF16 eager")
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
        return SpaceDreamerPipeline(model.checkpoint, device.device, specs["execution"].warmup)


class SpaceDreamerPipeline:
    def __init__(self, checkpoint, device, warmup):
        self.warmup = warmup
        self.upstream, self.policy = load_policy(checkpoint, device)

    def validate_request(self, request):
        if (request.mode != "action" or request.noise is not None
                or set(request.observation.cameras) != {"head_rgb", "depth_m"}
                or request.observation.context is not None
                or request.observation.prompt not in ("", self.policy.config["prompt"])):
            raise UnsupportedConfiguration("Expected recorded RGB, metric depth, state and the task prompt")
        options = request.sampler
        if (options.keys() - {"num_inference_steps", "alignment_trace"}
                or options.get("num_inference_steps", 4) != 4
                or type(options.get("alignment_trace", False)) is not bool):
            raise UnsupportedConfiguration("Only four-step dense eager sampling is implemented")

    def prepare(self, requests):
        for request in requests:
            self.validate_request(request)
        self.policy._load_vae()
        for request in requests:
            for _ in range(self.warmup):
                infer_dense(self.upstream, self.policy, request.observation, request.seed)

    def run(self, request, session_id):
        self.validate_request(request)
        trace = None
        if request.sampler.get("alignment_trace"):
            from qi.models.spacedreamer.alignment import Trace
            trace = Trace()
        actions = infer_dense(self.upstream, self.policy, request.observation, request.seed, trace)
        return PipelineOutput(actions=actions, cache_stats={"alignment": trace} if trace is not None else {})

    def reset_session(self, session_id):
        self.policy.reset_episode()

    def close(self):
        self.policy = None
