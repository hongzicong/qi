"""Pipeline lifecycle, cache ownership and isolated worker cleanup regressions."""
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest

from qi import ExecutionSpec, InferenceRequest, Observation
from qi.pipelines.cosmos_worker import Worker
from qi.pipelines.fastwam import FastWAMPipeline, _text_encoder_enabled


def test_text_encoder_config_is_preserved_and_override_is_explicit():
    assert not _text_encoder_enabled({'load_text_encoder': False}, {})
    assert _text_encoder_enabled({'load_text_encoder': False}, {'load_text_encoder': 'true'})
    assert not _text_encoder_enabled({'load_text_encoder': True}, {'load_text_encoder': 'false'})
    with pytest.raises(ValueError):
        _text_encoder_enabled({}, {'load_text_encoder': 'auto'})


def test_fastwam_reset_does_not_evict_another_sessions_cache():
    pipeline = FastWAMPipeline.__new__(FastWAMPipeline)
    pipeline.adapter = SimpleNamespace(_context_cache={'prompt': object()})
    pipeline._active_session = 'active'
    pipeline.reset_session('other')
    assert pipeline.adapter._context_cache and pipeline._active_session == 'active'
    pipeline.reset_session('active')
    assert not pipeline.adapter._context_cache and pipeline._active_session is None


@dataclass(frozen=True)
class NativeConfig:
    seed: int = 0
    deterministic_seed: bool = True
    decode_video: bool = False


def worker():
    instance = Worker()
    instance.service = SimpleNamespace(
        model=SimpleNamespace(_policy_reasoner_memory_cache=None, net=object()),
        sparse_wam_runner=SimpleNamespace(last_summary=None), cfg=NativeConfig(),
    )
    return instance


def request():
    return InferenceRequest(Observation(
        {'image': np.zeros((8, 8, 3), np.uint8)},
        {'joint_position': np.zeros(7, np.float32)}, prompt='move',
    ))


def test_cosmos_cache_changes_owner_prompt_and_layout():
    instance = worker()
    previously_cached = []
    sentinel = object()
    def infer(native):
        previously_cached.append(instance.service.model._policy_reasoner_memory_cache)
        instance.service.model._policy_reasoner_memory_cache = sentinel
        return {'action': np.zeros((1, 8), np.float32)}
    instance.service.infer = infer
    req = request()
    instance.run(req, 'a')
    instance.reset('b')
    instance.run(replace(req, seed=42), 'a')
    changed_prompt = replace(req, observation=replace(req.observation, prompt='stop'))
    instance.run(changed_prompt, 'a')
    changed_layout = replace(changed_prompt, observation=replace(
        changed_prompt.observation, cameras={'image': np.zeros((16, 8, 3), np.uint8)}))
    instance.run(changed_layout, 'a')
    instance.run(changed_layout, 'b')
    assert previously_cached == [None, sentinel, None, None, None]
    instance.reset('b')
    assert instance.active_session is None and instance.active_signature is None
    assert instance.service.model._policy_reasoner_memory_cache is None


@pytest.mark.parametrize('pipeline_type', ['fastwam', 'cosmos'])
def test_failed_prepare_cleans_calibration_cache(pipeline_type):
    def calibrate(model, requests, run):
        if pipeline_type == 'fastwam':
            pipeline._active_session = 'calibration'
            pipeline.adapter._context_cache['partial'] = object()
        else:
            pipeline.active_session = 'calibration'
            pipeline.service.model._policy_reasoner_memory_cache = object()
        raise ValueError('calibration failed')

    if pipeline_type == 'fastwam':
        pipeline = FastWAMPipeline.__new__(FastWAMPipeline)
        pipeline._active_session = None
        pipeline.adapter = SimpleNamespace(model=object(), _context_cache={})
        pipeline._request = lambda request: request
        pipeline.execution = ExecutionSpec()
    else:
        pipeline = worker()
        pipeline.specs = {'execution': ExecutionSpec()}
    pipeline.quantization = SimpleNamespace(prepare=calibrate)
    with pytest.raises(ValueError, match='calibration failed'):
        pipeline.prepare([request()])
    if pipeline_type == 'fastwam':
        assert pipeline._active_session is None and not pipeline.adapter._context_cache
    else:
        assert pipeline.active_session is None
        assert pipeline.service.model._policy_reasoner_memory_cache is None


def test_worker_close_before_load_and_repeated_close():
    instance = Worker()
    instance.close()
    instance.close()
    assert instance.service is None and instance._temporary is None


def test_cosmos_close_uses_bounded_response_timeout():
    from qi.pipelines.cosmos import CosmosPipeline
    pipeline = CosmosPipeline.__new__(CosmosPipeline)
    pipeline._closed = False
    events = []
    pipeline.process = SimpleNamespace(wait=lambda **kwargs: events.append(('wait', kwargs)))
    pipeline._call = lambda operation, **kwargs: events.append((operation, kwargs))
    def terminate():
        events.append(('terminate', {}))
        pipeline._closed = True
    pipeline._terminate = terminate
    pipeline.close()
    pipeline.close()
    assert events == [('close', {'timeout': 10}), ('wait', {'timeout': 10}), ('terminate', {})]


def test_cosmos_broken_protocol_terminates_worker(monkeypatch):
    from qi.pipelines import cosmos
    pipeline = cosmos.CosmosPipeline.__new__(cosmos.CosmosPipeline)
    pipeline._closed = False
    pipeline.process = SimpleNamespace(stdin=object(), stdout=object())
    monkeypatch.setattr(cosmos, 'send', lambda *args: None)
    # A malformed response must never be consumed as the next request's result.
    monkeypatch.setattr(cosmos, 'receive', lambda *args, **kwargs: ('malformed',))
    def terminate():
        pipeline._closed = True
    pipeline._terminate = terminate
    with pytest.raises(ValueError):
        pipeline._call('run', None)
    assert pipeline._closed


def test_worker_close_destroys_owned_process_group(monkeypatch):
    import sys
    initialized = [True]
    destroyed = []
    def destroy():
        destroyed.append(True)
        initialized[0] = False
    torch = SimpleNamespace(distributed=SimpleNamespace(
        is_available=lambda: True, is_initialized=lambda: initialized[0],
        destroy_process_group=destroy))
    monkeypatch.setitem(sys.modules, 'torch', torch)
    instance = Worker()
    instance.close()
    instance.close()
    assert destroyed == [True]
