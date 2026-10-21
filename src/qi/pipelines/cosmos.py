"""Cosmos workers keep the Edge and Nano framework ABIs out of the host process."""
from __future__ import annotations
import io
import os
from pathlib import Path
import pickle
import select
import struct
import subprocess
import sys
import time
import numpy as np

from qi.specs import Capability, CapabilityReport, UnsupportedConfiguration


def _restore_array(dtype, shape, data, scalar=False):
    array = np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape).copy()
    return array[()] if scalar else array


class _WirePickler(pickle.Pickler):
    """Keep ndarray payloads independent of NumPy's private pickle modules.

    Host and isolated native runtimes may use different NumPy major versions.
    Only numeric/string arrays cross this boundary, never object pointers.
    """
    def reducer_override(self, value):
        if isinstance(value, (np.ndarray, np.generic)):
            array = np.asarray(value)
            if array.dtype.hasobject:
                raise TypeError('Object arrays are not supported by the worker protocol')
            dtype = array.dtype.descr if array.dtype.fields else array.dtype.str
            return (_restore_array, (dtype, array.shape, array.tobytes(order='C'),
                                     isinstance(value, np.generic)))
        return NotImplemented


def send(stream, value):
    buffer = io.BytesIO()
    _WirePickler(buffer, protocol=5).dump(value)
    data = buffer.getvalue()
    if len(data) > 2**32:
        raise ValueError('Oversized local worker request')
    for part in (struct.pack('!Q',len(data)),data):
        remaining=memoryview(part)
        while remaining:
            written=stream.write(remaining)
            if not written: raise BrokenPipeError('Worker pipe closed during write')
            remaining=remaining[written:]
    stream.flush()


def receive(stream, timeout=1200):
    deadline = time.monotonic() + timeout
    def exact(count):
        chunks = []
        while count:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([stream], [], [], remaining)[0]:
                raise TimeoutError('Cosmos worker response timed out')
            chunk = os.read(stream.fileno(), min(count, 1024 * 1024))
            if not chunk:
                raise RuntimeError('Cosmos worker exited before completing its response')
            chunks.append(chunk)
            count -= len(chunk)
        return b''.join(chunks)
    size = struct.unpack('!Q', exact(8))[0]
    if size > 2**32:
        raise RuntimeError('Oversized local worker response')
    return pickle.loads(exact(size))


class CosmosPlugin:
    def describe(self, model, device):
        features = ['variant:edge', 'variant:nano', 'precision:bf16', 'precision:int4', 'precision:int8', 'precision:fp8', 'execution:eager',
                    'reuse:none', 'reuse:sparse_wam']
        return CapabilityReport('cosmos3', device.target, tuple(Capability(f, 'implemented') for f in features))

    def validate(self, model, device, precision, execution, reuse):
        if device.target != 'sm90':
            raise UnsupportedConfiguration('v2 Cosmos currently targets H200 / sm90')
        from qi.precision import validate_precision
        validate_precision(precision, reuse=reuse, model_family='cosmos3')
        if reuse.version != '1' or reuse.parameters:
            raise UnsupportedConfiguration('Cosmos uses the pinned Core80/Stable104 preset')
        path = Path(model.checkpoint)
        if not path.is_dir():
            raise FileNotFoundError(f'Provide a downloaded Cosmos checkpoint directory: {path}')
        from qi.hardware import probe_device
        info = probe_device(device)
        # Nano offloads UND but its resident GEN + vision + workspaces need headroom.
        minimum = (24 if model.variant == 'nano' else 16) * 1024**3
        budget = info.free_memory
        if device.memory_budget_gb is not None:
            budget = min(budget, int(device.memory_budget_gb * 1024**3))
        if budget < minimum:
            raise UnsupportedConfiguration(f'Cosmos {model.variant} preflight requires {minimum/1024**3:.0f} GiB; available {budget/1024**3:.1f} GiB')

    def load_weights(self, model, device, precision, *, execution=None, reuse=None):
        from qi.specs import ExecutionSpec, ReuseSpec
        return CosmosPipeline(model=model,device=device,precision=precision,
                              execution=execution or ExecutionSpec(),reuse=reuse or ReuseSpec())

    def preprocess(self, observation):
        if observation.context is not None:
            raise UnsupportedConfiguration("Cosmos service accepts a prompt, not external text embeddings")
        if not isinstance(observation.state,dict):
            raise ValueError('Cosmos state needs named joint_position/gripper_position or eef_pos/eef_quat fields')
        native={'prompt':observation.prompt}
        for key,value in {**observation.cameras,**observation.state}.items():
            native[key if key.startswith('observation/') else 'observation/'+key]=value
        return native

    def postprocess(self, output):
        from qi.interfaces import PipelineOutput
        return PipelineOutput(output.get('action'),output.get('video'))

    def build_pipeline(self, **specs):
        return self.load_weights(**specs)


class CosmosPipeline:
    def __init__(self, **specs):
        self.execution = specs['execution']
        model, device = specs['model'], specs['device']
        env = dict(os.environ)
        # Resolve CUDA's current logical index before the child renumbers to cuda:0.
        index = int(device.device.split(':')[1]) if ':' in device.device else 0
        visible = env.get('CUDA_VISIBLE_DEVICES')
        env['CUDA_VISIBLE_DEVICES'] = visible.split(',')[index] if visible else str(index)
        env['PYTHONPATH'] = str(Path(__file__).resolve().parents[2])
        if 'hf_cache' in model.assets:
            env['HF_HUB_CACHE'] = model.assets['hf_cache']
        executable = model.assets.get('python', sys.executable)
        runtime = Path(__file__).resolve().parents[1] / '_vendor' / 'cosmos' / model.variant
        self.process = subprocess.Popen([executable, '-m', 'qi.pipelines.cosmos_worker'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, cwd=runtime, bufsize=0)
        self._closed = False
        try:
            self._call('load', specs)
        except BaseException:
            self._terminate()
            raise

    def _call(self, operation, payload=None, *, timeout=1200):
        if self._closed:
            raise RuntimeError('Cosmos pipeline is closed')
        try:
            send(self.process.stdin, (operation, payload))
            ok, result = receive(self.process.stdout, timeout=timeout)
        except Exception:
            self._terminate()
            raise
        if not ok:
            raise RuntimeError(f'Cosmos worker: {result}')
        return result

    def prepare(self, requests):
        self.precision_plan = self._call('prepare', requests)

    def run(self, request, session_id):
        return self._call('run', (request, session_id))

    def reset_session(self, session_id):
        if not self._closed:
            self._call('reset', session_id)

    def _terminate(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()
        self._closed = True

    def close(self):
        if not self._closed:
            try:
                self._call('close', timeout=10)
                self.process.wait(timeout=10)
            finally:
                self._terminate()
