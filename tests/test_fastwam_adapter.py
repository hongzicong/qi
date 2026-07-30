from __future__ import annotations

import unittest

import numpy as np
import torch
from omegaconf import OmegaConf

from qi import (
    ArtifactModality,
    InferenceMode,
    InferenceOptions,
    ModelProfile,
    ObservationBundle,
    ResourceSpec,
    WAMRequest,
)
from qi.adapters.fastwam import FastWAMAdapter


class _FieldNormalizer:
    def __init__(self) -> None:
        self.scale = torch.tensor([2.0, 4.0])
        self.offset = torch.tensor([1.0, -1.0])


class _Normalizer:
    def __init__(self) -> None:
        self.normalizers = {"action": {"default": _FieldNormalizer()}}


class _Processor:
    shape_meta = {
        "action": [{"key": "default", "shape": 2}],
        "state": [],
    }

    def __init__(self) -> None:
        self.normalizer = _Normalizer()


class _Model:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def infer_action(self, **kwargs):
        self.calls.append(("action", kwargs))
        return {
            "action": torch.tensor(
                [[1.0, -1.0], [3.0, 3.0]],
                dtype=torch.float32,
            )
        }

    def infer(self, **kwargs):
        self.calls.append(("joint", kwargs))
        return {
            "action": torch.tensor([[1.0, -1.0]], dtype=torch.float32),
            "video": [f"frame-{index}" for index in range(kwargs["num_frames"])],
        }


def _make_adapter() -> tuple[FastWAMAdapter, _Model]:
    model = _Model()
    cfg = OmegaConf.create(
        {
            "model": {"load_text_encoder": True},
            "data": {
                "train": {
                    "num_frames": 33,
                    "action_video_freq_ratio": 4,
                }
            },
        }
    )
    adapter = FastWAMAdapter(
        model=model,
        cfg=cfg,
        processor=_Processor(),
        resource_spec=ResourceSpec(
            device="cpu",
            dtype="fp32",
            cuda_graph=False,
        ),
        profile=ModelProfile(
            adapter="fastwam",
            family="wan2.2",
            variant="fastwam",
        ),
        variant="fastwam",
    )
    return adapter, model


def _request(mode: InferenceMode) -> WAMRequest:
    return WAMRequest(
        observation=ObservationBundle(
            condition_frame=torch.zeros(1, 3, 16, 16),
            prompt="move the block",
            sequence_id="episode-3",
            source="adapter-test",
        ),
        mode=mode,
        options=InferenceOptions(
            action_horizon=2,
            num_video_frames=9,
            num_inference_steps=1,
            seed=7,
            cuda_graph=False,
        ),
        request_id="request-9",
    )


class FastWAMAdapterTests(unittest.TestCase):
    def test_action_dispatch_and_denormalization(self) -> None:
        adapter, model = _make_adapter()

        artifacts = adapter.infer(_request(InferenceMode.ACTION))

        self.assertEqual(model.calls[0][0], "action")
        self.assertFalse(model.calls[0][1]["cuda_graph"])
        self.assertNotIn("num_video_frames", model.calls[0][1])
        self.assertEqual(len(artifacts), 1)
        artifact = artifacts[0]
        self.assertIs(artifact.modality, ArtifactModality.ACTION)
        self.assertEqual(artifact.request_id, "request-9")
        self.assertEqual(artifact.sequence_id, "episode-3")
        self.assertEqual(artifact.source, "adapter-test")
        self.assertEqual(artifact.payload.dtype, torch.float32)
        np.testing.assert_allclose(
            artifact.payload.numpy(),
            np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32),
        )

    def test_joint_dispatch_preserves_nine_frame_video(self) -> None:
        adapter, model = _make_adapter()

        artifacts = adapter.infer(_request(InferenceMode.JOINT))

        self.assertEqual(model.calls[0][0], "joint")
        self.assertEqual(model.calls[0][1]["num_frames"], 9)
        by_modality = {artifact.modality: artifact for artifact in artifacts}
        self.assertEqual(len(by_modality[ArtifactModality.VIDEO].payload), 9)
        self.assertEqual(
            tuple(by_modality[ArtifactModality.ACTION].payload.shape),
            (1, 2),
        )


if __name__ == "__main__":
    unittest.main()
