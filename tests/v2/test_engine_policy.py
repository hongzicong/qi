"""Policy lifecycle tests; no model loading, sockets or robot calls."""
from types import SimpleNamespace

import numpy as np
import pytest

from qi import ActionSchema, CapabilityReport, Engine, InferenceRequest, ModelSpec, NeedsPrepare, Observation
from qi.deployment.engine_policy import EnginePolicy
from qi.interfaces import PipelineOutput


class Pipeline:
    def __init__(self):
        self.resets = []
        self.closed = False

    def prepare(self, requests):
        pass

    def run(self, request, session_id):
        return PipelineOutput(np.zeros((1, 1), np.float32))

    def reset_session(self, session_id):
        self.resets.append(session_id)

    def close(self):
        self.closed = True


def policy():
    schema = ActionSchema(('joint',), ('rad',), 'robot', 'absolute', 'none', .02)
    pipeline = Pipeline()
    engine = Engine.from_pipeline(pipeline, model=ModelSpec('test', 'tiny', 'memory', schema),
                                  report=CapabilityReport('test', 'cpu', ()))
    return EnginePolicy(SimpleNamespace(load=lambda: engine)), pipeline


def request():
    return InferenceRequest(Observation({'condition': np.zeros((8, 8, 3), np.uint8)}, np.zeros(1)))


def test_disconnect_requires_new_prepare_and_new_session():
    server, pipeline = policy()
    try:
        server.prepare([request()])
        old = server.infer(request()).actions
        server.disconnect()
        server.disconnect()
        with pytest.raises(NeedsPrepare):
            server.infer(request())
        assert old.session_id in pipeline.resets
        server.prepare([request()])
        new = server.infer(request()).actions
        assert new.session_id != old.session_id
        server.reset()
        assert server.infer(request()).actions.generation == new.generation + 1
    finally:
        server.close()
    assert pipeline.closed and server.session is None


def test_failed_reprepare_does_not_retain_old_session(monkeypatch):
    server, pipeline = policy()
    try:
        server.prepare([request()])
        def fail(requests):
            raise ValueError('prepare failed')
        monkeypatch.setattr(pipeline, 'prepare', fail)
        with pytest.raises(ValueError, match='prepare failed'):
            server.prepare([request()])
        assert server.session is None
        with pytest.raises(NeedsPrepare):
            server.infer(request())
    finally:
        server.close()
