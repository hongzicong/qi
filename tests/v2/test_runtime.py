import threading
from concurrent.futures import CancelledError
from dataclasses import replace

import numpy as np
import pytest

from qi import (ActionSchema, CapabilityReport, DeviceSpec, Engine, ExecutionSpec,
                InferenceRequest, ModelSpec, NeedsPrepare, Observation, PrecisionSpec,
                StaleResult, UnsupportedConfiguration)
from qi.interfaces import PipelineOutput
from qi.environments import RecordingSink, ReplaySource, RoboTwinAdapter, run_loop

SCHEMA = ActionSchema(('joint', 'gripper'), ('rad', 'fraction'), 'robot', 'absolute', 'open=1', .02)
MODEL = ModelSpec('test', 'tiny', 'in-memory', SCHEMA)


def request():
    return InferenceRequest(Observation({'condition': np.zeros((8,8,3),np.uint8)},
        np.array([1.,2.],np.float32), prompt='move', sequence=3))


class Pipeline:
    def __init__(self):
        self.resets=[]
        self.closed=0
        self.entered=threading.Event()
        self.release=threading.Event()
        self.block=False
        self.fail=False
        self.active=0
        self.peak=0
        self.scratch=np.zeros((1,2),np.float32)

    def prepare(self, requests):
        pass

    def run(self,r,sid):
        self.active+=1
        self.peak=max(self.peak,self.active)
        try:
            self.entered.set()
            if self.block:
                assert self.release.wait(5), 'test worker was not released'
            if self.fail:
                raise ValueError('pipeline failure')
            self.scratch[:]=r.observation.state
            return PipelineOutput(self.scratch)
        finally:
            self.active-=1

    def reset_session(self,sid):
        self.resets.append(sid)

    def close(self):
        self.closed+=1


def engine(p=None, **kw):
    p=p or Pipeline()
    return Engine.from_pipeline(p, model=MODEL, report=CapabilityReport('test','cpu',()), **kw)


def test_prepare_required_and_signatures():
    with engine() as e:
        with pytest.raises(NeedsPrepare): e.open_session()
        e.prepare([request()])
        with e.open_session() as s:
            with pytest.raises(RuntimeError): e.prepare([request()])
            r=replace(request(),observation=replace(request().observation,prompt='new'))
            with pytest.raises(NeedsPrepare): s.infer(r)
            assert s.infer(request()).actions.values.shape==(1,2)


def test_snapshot_serial_execution_and_owned_outputs():
    p=Pipeline(); p.block=True
    with engine(p) as e:
        e.prepare([request()])
        with e.open_session() as s:
            r=request(); first=s.submit(r)
            assert p.entered.wait(2)
            second=s.submit(r)
            r.observation.state[:]=99
            p.release.set()
            a=first.result(5); b=second.result(5)
            np.testing.assert_array_equal(a.actions.values,[[1,2]])
            np.testing.assert_array_equal(b.actions.values,[[1,2]])
            p.scratch[:]=42
            np.testing.assert_array_equal(a.actions.values,[[1,2]])
            assert not a.actions.values.flags.writeable
            assert p.peak==1


def test_cancel_running_and_pending():
    p=Pipeline(); p.block=True
    with engine(p) as e:
        e.prepare([request()])
        with e.open_session() as s:
            a=s.submit(request()); assert p.entered.wait(2)
            b=s.submit(request()); assert b.cancel(); assert a.cancel()
            p.release.set()
            for h in (a,b):
                with pytest.raises(CancelledError): h.result(5)
            assert s.session_id in p.resets
            assert s.infer(request()).actions is not None


def test_reset_discards_running_and_completed_outputs():
    p=Pipeline()
    with engine(p) as e:
        e.prepare([request()])
        with e.open_session() as s:
            old=s.submit(request()); old.result(5)
            p.block=True; p.entered.clear()
            running=s.submit(request()); assert p.entered.wait(2)
            reset=threading.Thread(target=s.reset); reset.start()
            # reset increments the generation before waiting for the worker.
            for _ in range(100):
                if s.generation==1: break
                threading.Event().wait(.01)
            assert s.generation==1
            p.release.set(); reset.join(5); assert not reset.is_alive()
            for h in (old,running):
                with pytest.raises(StaleResult): h.result(5)
            assert s.infer(request()).actions.generation==1


def test_session_isolation_and_action_dispatch():
    with engine() as e:
        e.prepare([request()])
        with e.open_session() as a, e.open_session() as b:
            chunk=a.infer(request()).actions
            codec=RoboTwinAdapter(SCHEMA,{'condition':'image'})
            sink=RecordingSink()
            with pytest.raises(StaleResult): b.dispatch(chunk,codec,sink)
            a.dispatch(chunk,codec,sink)
            a.reset()
            with pytest.raises(StaleResult): a.dispatch(chunk,codec,sink)
            assert len(sink.actions)==1


def test_failure_resets_and_close_is_idempotent():
    p=Pipeline(); e=engine(p); e.prepare([request()]); s=e.open_session()
    p.fail=True
    with pytest.raises(ValueError,match='pipeline failure'): s.infer(request())
    assert p.resets==[s.session_id]
    p.fail=False
    s.infer(request())
    e.close(); e.close(); s.close(); s.close()
    assert p.closed==1
    with pytest.raises(StaleResult): s.submit(request())


def test_budget_and_fp4_rejection_without_cuda():
    with engine(execution=ExecutionSpec(graph_cache_budget=1)) as e:
        e.prepare([request()])
        with pytest.raises(ValueError,match='budget'):
            e.prepare([replace(request(),mode='joint')])
    with pytest.raises(UnsupportedConfiguration,match='FP4'):
        Engine.load(model=MODEL,precision=PrecisionSpec(default='fp4',fp4_encoding='nvfp4'))


def test_transport_loop_stops_on_failure():
    codec=RoboTwinAdapter(SCHEMA,{'condition':'image'})
    raw=dict(image=np.zeros((8,8,3),np.uint8),state=np.ones(2,np.float32),prompt='move')
    with engine() as e:
        e.prepare([InferenceRequest(codec.encode_observation(raw))])
        with e.open_session() as s:
            sink=RecordingSink()
            run_loop(s,codec,ReplaySource([raw,raw]),sink)
            assert sink.stopped and len(sink.actions)==2


def test_hardware_dispatch_ignores_name(monkeypatch):
    import torch
    from qi.hardware import probe_device
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'get_device_capability',lambda i:(9,0))
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda i:'NVIDIA L20X')
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda i:(1,2))
    assert probe_device(DeviceSpec()).target=='sm90'
    with pytest.raises(UnsupportedConfiguration): probe_device(DeviceSpec(target='sm89'))


def test_queue_capacity_released_on_cancel_and_rejected_submission():
    from qi import QueueFull
    p = Pipeline()
    p.block = True
    with engine(p, execution=ExecutionSpec(max_pending_requests=2)) as e:
        e.prepare([request()])
        with e.open_session() as session:
            first = session.submit(request())
            try:
                assert p.entered.wait(2)
                queued = session.submit(request())
                with pytest.raises(QueueFull):
                    session.submit(request())
                assert queued.cancel()
                # Rejection after reserving capacity must return that capacity.
                different = replace(request(), mode='joint')
                with pytest.raises(NeedsPrepare):
                    session.submit(different)
                replacement = session.submit(request())
                assert e._pending == 2
            finally:
                p.release.set()
            first.result(5)
            replacement.result(5)
            assert not first.cancel()


def test_prepare_failure_revokes_previous_admission(monkeypatch):
    p = Pipeline()
    with engine(p) as e:
        e.prepare([request()])
        def fail(requests):
            raise ValueError('partial preparation failed')
        monkeypatch.setattr(p, 'prepare', fail)
        with pytest.raises(ValueError, match='partial preparation'):
            e.prepare([request()])
        with pytest.raises(NeedsPrepare):
            e.open_session()
        monkeypatch.setattr(p, 'prepare', lambda requests: None)
        e.prepare([request()])
        with e.open_session() as session:
            session.infer(request())


def test_prepare_after_session_close_does_not_hold_worker_state_lock(monkeypatch):
    p = Pipeline()
    p.block = True
    e = engine(p)
    e.prepare([request()])
    session = e.open_session()
    handle = session.submit(request())
    reset_enqueued = threading.Event()
    prepare_enqueued = threading.Event()
    errors = []
    original_submit = e._worker.submit

    def submit(fn, *args, **kwargs):
        future = original_submit(fn, *args, **kwargs)
        if fn == p.reset_session:
            reset_enqueued.set()
        elif fn == p.prepare:
            prepare_enqueued.set()
        return future

    def call(operation):
        try:
            operation()
        except BaseException as error:
            errors.append(error)

    monkeypatch.setattr(e._worker, 'submit', submit)
    closer = threading.Thread(target=call, args=(session.close,), daemon=True)
    preparer = threading.Thread(target=call, args=(lambda: e.prepare([request()]),), daemon=True)
    try:
        assert p.entered.wait(2)
        closer.start()
        assert reset_enqueued.wait(2)
        preparer.start()
        assert prepare_enqueued.wait(2)
        # The queued prepare cannot run until the old worker has finished.
        # Main-thread state inspection must still be possible in that interval.
        acquired = e._lock.acquire(timeout=2)
        if acquired:
            e._lock.release()
        assert acquired
        p.release.set()
        closer.join(5)
        preparer.join(5)
        assert not closer.is_alive() and not preparer.is_alive()
        assert not errors
        with pytest.raises(StaleResult):
            handle.result(5)
        with e.open_session() as current:
            assert current.infer(request()).actions is not None
    finally:
        p.release.set()
        if closer.ident is not None:
            closer.join(5)
        if preparer.ident is not None:
            preparer.join(5)
        if not closer.is_alive() and not preparer.is_alive():
            e.close()


def test_prepare_blocks_session_admission_without_blocking_state_access(monkeypatch):
    p = Pipeline()
    entered, release = threading.Event(), threading.Event()
    errors = []
    with engine(p) as e:
        e.prepare([request()])
        def prepare(requests):
            entered.set()
            assert release.wait(5)
        def invoke():
            try:
                e.prepare([request()])
            except BaseException as error:
                errors.append(error)
        monkeypatch.setattr(p, 'prepare', prepare)
        thread = threading.Thread(target=invoke)
        thread.start()
        try:
            assert entered.wait(2)
            with pytest.raises(NeedsPrepare, match='in progress'):
                e.open_session()
        finally:
            release.set()
            thread.join(5)
        assert not thread.is_alive() and not errors


def test_sampler_admission_uses_complete_canonical_values():
    from qi.engine import request_signature
    base = request()
    a = replace(base, sampler={'nested': {'b': [1, 2], 'a': True}, 'steps': 4})
    b = replace(base, sampler={'steps': 4, 'nested': {'a': True, 'b': [1, 2]}})
    assert request_signature(a) == request_signature(b)
    assert request_signature(a) != request_signature(replace(a, sampler={**a.sampler, 'steps': 4.0}))
    for value in (float('nan'), float('inf'), np.zeros(10000)):
        with pytest.raises(ValueError, match='finite JSON'):
            request_signature(replace(base, sampler={'invalid': value}))


def test_cleanup_failure_preserves_inference_exception():
    class BrokenCleanup(Pipeline):
        def reset_session(self, sid):
            raise RuntimeError('cleanup failure')
    p = BrokenCleanup()
    p.fail = True
    with engine(p) as e:
        e.prepare([request()])
        session = e.open_session()
        with pytest.raises(ValueError, match='pipeline failure'):
            session.infer(request())
