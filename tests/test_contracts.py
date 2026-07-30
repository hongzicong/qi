from __future__ import annotations

import unittest

import numpy as np

from qi import (
    AdapterRegistry,
    ArtifactModality,
    DeviceWorker,
    InferenceMode,
    ModelProfile,
    ObservationBundle,
    PredictionArtifact,
    ResourceSpec,
    WAMCapabilities,
    WAMRequest,
    WAMRunner,
)
from qi.execution import UnsupportedInferenceModeError, WorkerClosedError


class MockAdapter:
    def __init__(
        self,
        *,
        modes: frozenset[InferenceMode],
        error: Exception | None = None,
    ) -> None:
        self._profile = ModelProfile(
            adapter="mock",
            family="test",
            variant="deterministic",
        )
        self._capabilities = WAMCapabilities(modes=modes)
        self.error = error
        self.calls = 0
        self.closed = False

    @property
    def profile(self) -> ModelProfile:
        return self._profile

    @property
    def capabilities(self) -> WAMCapabilities:
        return self._capabilities

    def infer(self, request: WAMRequest):
        self.calls += 1
        if self.error is not None:
            raise self.error
        artifacts = [
            PredictionArtifact(
                modality=ArtifactModality.ACTION,
                payload=np.zeros((2, 3), dtype=np.float32),
                request_id=request.request_id,
                sequence_id=request.observation.sequence_id,
                source=request.source,
                model_profile=self.profile,
            )
        ]
        if request.mode is InferenceMode.JOINT:
            artifacts.append(
                PredictionArtifact(
                    modality=ArtifactModality.VIDEO,
                    payload=["frame"],
                    request_id=request.request_id,
                    sequence_id=request.observation.sequence_id,
                    source=request.source,
                    model_profile=self.profile,
                )
            )
        return artifacts

    def close(self) -> None:
        self.closed = True


def make_request(mode: InferenceMode = InferenceMode.ACTION) -> WAMRequest:
    return WAMRequest(
        observation=ObservationBundle(
            condition_frame=np.zeros((8, 8, 3), dtype=np.uint8),
            sequence_id="episode-7",
            source="unit-test",
        ),
        mode=mode,
        request_id="request-11",
    )


class ContractTests(unittest.TestCase):
    def make_runner(self, adapter: MockAdapter) -> WAMRunner:
        return WAMRunner(
            DeviceWorker(
                adapter,
                ResourceSpec(device="cpu", dtype="fp32", cuda_graph=False),
            )
        )

    def test_request_provenance_reaches_artifact(self) -> None:
        adapter = MockAdapter(modes=frozenset({InferenceMode.ACTION}))
        artifact = self.make_runner(adapter).infer(make_request())[0]
        self.assertEqual(artifact.request_id, "request-11")
        self.assertEqual(artifact.sequence_id, "episode-7")
        self.assertEqual(artifact.source, "unit-test")
        self.assertEqual(artifact.model_profile, adapter.profile)
        self.assertEqual(artifact.payload.dtype, np.float32)

    def test_capability_rejection_happens_before_adapter_call(self) -> None:
        adapter = MockAdapter(modes=frozenset({InferenceMode.ACTION}))
        with self.assertRaises(UnsupportedInferenceModeError):
            self.make_runner(adapter).infer(make_request(InferenceMode.JOINT))
        self.assertEqual(adapter.calls, 0)

    def test_adapter_error_propagates(self) -> None:
        error = LookupError("adapter failed")
        adapter = MockAdapter(
            modes=frozenset({InferenceMode.ACTION}),
            error=error,
        )
        with self.assertRaises(LookupError) as raised:
            self.make_runner(adapter).infer(make_request())
        self.assertIs(raised.exception, error)

    def test_joint_requires_both_modalities(self) -> None:
        adapter = MockAdapter(
            modes=frozenset({InferenceMode.ACTION, InferenceMode.JOINT})
        )
        artifacts = self.make_runner(adapter).infer(
            make_request(InferenceMode.JOINT)
        )
        self.assertEqual(
            {artifact.modality for artifact in artifacts},
            {ArtifactModality.ACTION, ArtifactModality.VIDEO},
        )

    def test_invalid_action_artifact_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "float32"):
            PredictionArtifact(
                modality=ArtifactModality.ACTION,
                payload=np.zeros((2, 3), dtype=np.float64),
                request_id="request",
                model_profile=ModelProfile(
                    adapter="mock",
                    family="test",
                    variant="invalid",
                ),
            )

    def test_worker_close_is_idempotent(self) -> None:
        adapter = MockAdapter(modes=frozenset({InferenceMode.ACTION}))
        runner = self.make_runner(adapter)
        runner.close()
        runner.close()
        self.assertTrue(adapter.closed)
        with self.assertRaises(WorkerClosedError):
            runner.infer(make_request())

    def test_registry_constructs_adapter(self) -> None:
        registry = AdapterRegistry()

        def factory(*, resource_spec, **kwargs):
            self.assertEqual(resource_spec.device, "cpu")
            self.assertEqual(kwargs["marker"], 3)
            return MockAdapter(modes=frozenset({InferenceMode.ACTION}))

        registry.register("mock", factory)
        worker = DeviceWorker.load(
            registry,
            "mock",
            ResourceSpec(device="cpu", dtype="fp32"),
            marker=3,
        )
        self.assertEqual(worker.profile.adapter, "mock")


if __name__ == "__main__":
    unittest.main()
