"""Prepared inference with a serial model owner and isolated session epochs."""
from __future__ import annotations

import copy
import threading
import time
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any, Mapping, Sequence
from uuid import uuid4

import numpy as np

from qi.hardware import probe_device
from qi.interfaces import ModelPipeline
from qi.registry import Registry, models
from qi.specs import (
    ActionChunk, CapabilityReport, DeviceSpec, ExecutionSpec, InferenceRequest,
    InferenceResult, ModelSpec, NeedsPrepare, PrecisionSpec, ReuseSpec, StaleResult,
    QueueFull, UnsupportedConfiguration,
)


def snapshot(value: Any) -> Any:
    """Detach storage at the caller/worker boundary, including nested inputs."""
    if isinstance(value, np.ndarray):
        return value.copy()
    if hasattr(value, "detach") and hasattr(value, "clone"):
        return value.detach().cpu().clone()
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{f.name: snapshot(getattr(value, f.name)) for f in fields(value)})
    if isinstance(value, Mapping):
        return {k: snapshot(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(snapshot(v) for v in value)
    if isinstance(value, list):
        return [snapshot(v) for v in value]
    return copy.deepcopy(value)


def configuration_key(value):
    """Lossless, ordered key for sampler configuration; no truncated repr keys."""
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Sampler option names must be strings")
        return ("mapping", tuple(sorted((key, configuration_key(item)) for key, item in value.items())))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(configuration_key(item) for item in value))
    if value is None or isinstance(value, (str, bool, int)):
        return (type(value).__name__, value)
    if isinstance(value, float) and np.isfinite(value):
        return ("float", value)
    raise ValueError("Sampler options must be finite JSON values; use noise for tensor inputs")


def request_signature(request: InferenceRequest) -> tuple:
    def shape(value):
        if isinstance(value, Mapping):
            return tuple(sorted((k, shape(v)) for k,v in value.items()))
        if hasattr(value, "shape"):
            return (tuple(value.shape), str(value.dtype))
        if hasattr(value, "size") and hasattr(value, "mode"):
            return (value.size, value.mode)
        if value is None:
            return None
        return shape(np.asarray(value))
    obs = request.observation
    return (
        request.mode, tuple(sorted((k, shape(v)) for k, v in obs.cameras.items())),
        shape(obs.state), obs.prompt, obs.schema, shape(obs.context),
        shape(obs.context_mask), configuration_key(request.sampler),
        shape(request.noise),
    )


@dataclass
class Submission:
    submitted_at: float = field(default_factory=time.perf_counter)
    discarded: threading.Event = field(default_factory=threading.Event)
    finished: bool = False  # protected by Engine._lock, including the return boundary


class InferenceHandle:
    def __init__(self, session, generation: int, future: Future, submission: Submission):
        self._session, self._generation = session, generation
        self._future, self._submission = future, submission

    def done(self) -> bool:
        return self._future.done()

    def cancel(self) -> bool:
        with self._session._engine._lock:
            if self._future.done() or self._submission.finished:
                return False
            self._submission.discarded.set()
            self._future.cancel()
            return True

    def result(self, timeout: float | None = None) -> InferenceResult:
        result = self._future.result(timeout)
        with self._session._engine._lock:
            if self._submission.discarded.is_set():
                raise CancelledError()
            self._session._check_generation(self._generation)
            return result


class InferenceSession:
    def __init__(self, engine):
        self._engine = engine
        self.session_id = uuid4().hex
        self._generation = 0
        self._closed = False

    @property
    def generation(self) -> int:
        with self._engine._lock:
            return self._generation

    def _check_generation(self, generation: int):
        if self._closed or self._engine._closed or generation != self._generation:
            raise StaleResult("Result belongs to a reset/closed session")

    def submit(self, request: InferenceRequest) -> InferenceHandle:
        engine = self._engine
        submission = Submission()
        with engine._lock:
            self._check_generation(self._generation)
            if engine._pending >= engine.execution.max_pending_requests:
                raise QueueFull("Inference queue is full; wait for pending work or cancel queued handles")
            generation = self._generation
            engine._pending += 1
        try:
            # Reserve queue capacity before copying potentially large images.
            request = snapshot(request)
            with engine._lock:
                self._check_generation(generation)
                if request_signature(request) not in engine._prepared:
                    raise NeedsPrepare("Call engine.prepare with this shape, prompt and sampler first")
                future = engine._worker.submit(self._run, request, generation, submission)
                future.add_done_callback(engine._release_submission)
                return InferenceHandle(self, generation, future, submission)
        except BaseException:
            with engine._lock:
                engine._pending -= 1
            raise

    def _run(self, request, generation, submission):
        started = False
        try:
            with self._engine._lock:
                self._check_generation(generation)
                if submission.discarded.is_set():
                    raise CancelledError()
            start = time.perf_counter()
            started = True
            output = snapshot(self._engine._pipeline.run(request, self.session_id))
            obs = request.observation
            actions = None
            if request.mode in {"action", "joint"}:
                if output.actions is None:
                    raise RuntimeError("Pipeline omitted requested actions")
                actions = ActionChunk(output.actions, self._engine.model.action_schema,
                                      obs.sequence, obs.sequence_id, generation, self.session_id)
            if request.mode in {"video", "joint"} and output.video is None:
                raise RuntimeError("Pipeline omitted requested video")
            end = time.perf_counter()
            result = InferenceResult(
                request.request_id, actions, output.video, self._engine.precision.default,
                self._engine.execution.mode, output.cache_stats,
                {"inference_s": end - start, "queue_s": start - submission.submitted_at,
                 "end_to_end_s": end - submission.submitted_at},
                getattr(self._engine._pipeline, "precision_plan", None),
            )
            with self._engine._lock:
                self._check_generation(generation)
                if submission.discarded.is_set():
                    raise CancelledError()
                submission.finished = True
            return result
        except BaseException as error:
            if started:
                try:
                    self._engine._pipeline.reset_session(self.session_id)
                except BaseException as cleanup_error:
                    if hasattr(error, "add_note"):
                        error.add_note(f"Session cleanup also failed: {cleanup_error}")
            if submission.discarded.is_set() and not isinstance(error, CancelledError):
                raise CancelledError() from error
            raise
        finally:
            with self._engine._lock:
                submission.finished = True

    def infer(self, request: InferenceRequest) -> InferenceResult:
        return self.submit(request).result()

    def reset(self) -> None:
        with self._engine._lock:
            self._check_generation(self._generation)
            self._generation += 1
            future = self._engine._worker.submit(self._engine._pipeline.reset_session, self.session_id)
        future.result()

    def dispatch(self, chunk: ActionChunk, adapter, sink) -> None:
        """Validate the epoch and write atomically with respect to reset."""
        with self._engine._lock:
            self._check_generation(chunk.generation)
            if chunk.session_id != self.session_id:
                raise StaleResult("Action belongs to another session")
            if chunk.schema != self._engine.model.action_schema:
                raise ValueError("Action schema does not match this engine")
            sink.write(adapter.decode_action(chunk))

    def close(self) -> None:
        with self._engine._lock:
            if self._closed:
                return
            self._closed = True
            self._generation += 1
            if self._engine._closed:
                return
            future = self._engine._worker.submit(self._engine._pipeline.reset_session, self.session_id)
            self._engine._sessions.discard(self)
        future.result()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Engine:
    def __init__(self, *, model, device, precision, execution, reuse, pipeline, report, worker):
        self.model, self.device, self.precision = model, device, precision
        self.execution, self.reuse = execution, reuse
        self._pipeline, self._report, self._worker = pipeline, report, worker
        self._lock = threading.RLock()
        self._maintenance_lock = threading.Lock()
        self._preparing = False
        self._pending = 0
        self._closed = False
        self._prepared: set[tuple] = set()
        self._sessions: set[InferenceSession] = set()

    @classmethod
    def load(cls, *, model: ModelSpec, device: DeviceSpec = DeviceSpec(),
             precision: PrecisionSpec = PrecisionSpec(), execution: ExecutionSpec = ExecutionSpec(),
             reuse: ReuseSpec = ReuseSpec(), registry: Registry | None = None):
        model, precision, reuse = snapshot(model), snapshot(precision), snapshot(reuse)
        if "fp4" in (precision.default, *precision.overrides.values()):
            raise UnsupportedConfiguration("FP4 is interface-only; no H200 FP4 kernel is registered")
        if registry is None:
            from qi.pipelines import register_builtins
            register_builtins()
        adapter = (registry or models).get(model.family)
        report = adapter.describe(model, device)
        for feature in (f"variant:{model.variant}", f"precision:{precision.default}",
                        f"execution:{execution.mode}", f"reuse:{reuse.name}"):
            report.require(feature)
        adapter.validate(model, device, precision, execution, reuse)
        probe_device(device)
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qi-inference")
        try:
            pipeline = worker.submit(
                adapter.build_pipeline, model=model, device=device, precision=precision,
                execution=execution, reuse=reuse,
            ).result()
        except BaseException:
            worker.shutdown(wait=True, cancel_futures=True)
            raise
        return cls(model=snapshot(model), device=device, precision=snapshot(precision),
                   execution=execution, reuse=snapshot(reuse), pipeline=pipeline,
                   report=report, worker=worker)

    @classmethod
    def from_pipeline(cls, pipeline: ModelPipeline, *, model: ModelSpec,
                      report: CapabilityReport, device: DeviceSpec = DeviceSpec("cpu", "cpu"),
                      precision: PrecisionSpec = PrecisionSpec(),
                      execution: ExecutionSpec = ExecutionSpec(), reuse: ReuseSpec = ReuseSpec()):
        """Inject a loaded pipeline; the caller owns its capability claims."""
        return cls(model=snapshot(model), device=device, precision=snapshot(precision),
                   execution=execution, reuse=snapshot(reuse), pipeline=pipeline, report=report,
                   worker=ThreadPoolExecutor(max_workers=1, thread_name_prefix="qi-inference"))

    def describe(self) -> CapabilityReport:
        return self._report

    def _release_submission(self, future):
        with self._lock:
            self._pending -= 1

    def prepare(self, requests: Sequence[InferenceRequest]) -> None:
        requests = snapshot(list(requests))
        if not requests:
            raise ValueError("prepare needs at least one example")
        signatures = {request_signature(r) for r in requests}
        # Maintenance serializes prepare/close, but workers never need this lock.
        # Never wait on a worker Future while holding the session state lock.
        with self._maintenance_lock:
            with self._lock:
                if self._closed:
                    raise RuntimeError("Engine is closed")
                if self._sessions:
                    raise RuntimeError("Prepare before opening sessions")
                if len(signatures | self._prepared) > self.execution.graph_cache_budget:
                    raise ValueError("Prepared signature budget exceeded")
                self._preparing = True
                future = self._worker.submit(self._pipeline.prepare, requests)
            try:
                future.result()
            except BaseException:
                with self._lock:
                    # A custom pipeline may have partially replaced resources.
                    # Do not admit inference against an unknown preparation state.
                    self._prepared.clear()
                raise
            else:
                with self._lock:
                    self._prepared.update(signatures)
            finally:
                with self._lock:
                    self._preparing = False

    def open_session(self) -> InferenceSession:
        with self._lock:
            if self._closed:
                raise RuntimeError("Engine is closed")
            if self._preparing:
                raise NeedsPrepare("Preparation is still in progress")
            if not self._prepared:
                raise NeedsPrepare("Prepare an example before opening a session")
            session = InferenceSession(self)
            self._sessions.add(session)
            return session

    def close(self):
        with self._maintenance_lock:
            with self._lock:
                if self._closed:
                    return
                self._closed = True
                for session in self._sessions:
                    session._closed = True
                    session._generation += 1
                self._sessions.clear()
                future = self._worker.submit(self._pipeline.close)
            try:
                future.result()
            finally:
                self._worker.shutdown(wait=True, cancel_futures=True)
                with self._lock:
                    self._prepared.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
