"""Dense and sparse CUDA Graphs for the fixed four-step SpaceDreamer denoiser."""

from contextlib import contextmanager

import torch
from torch import nn


class _CaptureProjection(nn.Module):
    """Record a producer in step zero and a read from its buffer in later steps."""

    def __init__(self, original):
        super().__init__()
        self.original = original
        self.value = None

    def forward(self, x):
        if self.value is None:
            self.value = self.original(x)
        return self.value


@contextmanager
def _request_projections(model):
    # Only cross-attention conditioning is constant across denoising steps.
    # The action expert includes the current robot state, so step zero must
    # regenerate these buffers on every request, even for an unchanged prompt.
    targets = []
    for expert in (model.video_expert, model.action_expert):
        targets.append((expert, "text_embedding"))
        for block in expert.blocks:
            targets.extend(((block.cross_attn, "k"), (block.cross_attn, "v")))
    replacements = []
    try:
        for owner, name in targets:
            original = getattr(owner, name)
            # A calibrated context projection can have different gains at each
            # step. Recompute it instead of freezing its first-step result.
            if getattr(original, "step_dependent", False):
                continue
            wrapper = _CaptureProjection(original)
            replacements.append((owner, name, wrapper))
            setattr(owner, name, wrapper)
        yield [wrapper for _, _, wrapper in replacements]
    finally:
        for owner, name, wrapper in reversed(replacements):
            setattr(owner, name, wrapper.original)


class DenoiseGraph:
    """The serial engine worker replays step zero before steps one to three."""

    def __init__(self, policy):
        self.model = policy.model
        self.graphs = None
        # These are ordinary tensors in the release, not registered buffers.
        # Move them once to avoid host-to-device copies during graph capture.
        video = policy.model.video_expert
        video.freqs = tuple(t.to(policy.device) for t in video.freqs)
        action = policy.model.action_expert
        action.freqs = action.freqs.to(policy.device)

    def _capture(self, predict, tensors):
        device = tensors[0].device
        inputs = tuple(t.clone() for t in tensors)
        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(2):
                predict(True, *inputs)
                predict(False, *inputs)
        current.wait_stream(stream)
        graphs = (torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph())
        with _request_projections(self.model) as projections:
            with torch.cuda.graph(graphs[0], stream=stream, capture_error_mode="thread_local"):
                first = predict(True, *inputs)
            if any(layer.value is None for layer in projections):
                raise RuntimeError("SpaceDreamer conditioning was not captured")
            with torch.cuda.graph(graphs[1], stream=stream, capture_error_mode="thread_local"):
                later = predict(False, *inputs)
            # Preserve the exact GPU storage used by both captured graphs.
            self.conditioning = tuple(layer.value for layer in projections)
        self.inputs = inputs
        self.outputs = first, later
        self.graphs = graphs

    def run(self, step, predict, *tensors):
        with torch.cuda.device(tensors[0].device):
            if self.graphs is None:
                if step != 0:
                    raise ValueError("Graph preparation must start at step zero")
                self._capture(predict, tensors)
            else:
                for dest, src in zip(self.inputs, tensors, strict=True):
                    if dest.device != src.device or dest.dtype != src.dtype or dest.shape != src.shape:
                        raise ValueError("SpaceDreamer graph input device, dtype or shape changed")
                    dest.copy_(src)
            index = 0 if step == 0 else 1
            self.graphs[index].replay()
            return self.outputs[index]
