"""Private local IPC worker. Never expose this pickle protocol over a network."""
from __future__ import annotations
import dataclasses
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

from qi.pipelines.cosmos import send, receive
from qi.specs import UnsupportedConfiguration


class Worker:
    def __init__(self):
        self.service = None
        self._temporary = None
        self.active_session = None
        self.active_signature = None

    def load(self, specs):
        from qi._vendor.sparse_wam.config import SparseWAMConfig
        from qi._vendor.sparse_wam.service import create_service
        from qi.precision import PrecisionPreparation
        self.quantization = PrecisionPreparation(specs['precision'], 'cosmos3')
        self.specs = specs
        model = specs['model']
        config = SparseWAMConfig(model.variant, execution='eager')
        native = model.native_config or {}
        if isinstance(native, str):
            native = json.loads(Path(native).read_text())
        native = {**native, 'deterministic_seed': True}
        self._temporary = tempfile.TemporaryDirectory(prefix='qi-cosmos-')
        directory = self._temporary.name
        config_path = Path(directory)/'native.json'
        config_path.write_text(json.dumps(native))
        self.service, _ = create_service(config, checkpoint=model.checkpoint,
            mode='sparse' if specs['reuse'].name == 'sparse_wam' else 'dense',
            native_config=str(config_path), output_dir=directory)
        self.reset()

    def reset(self, session_id=None):
        if session_id is not None and session_id != self.active_session:
            return
        # Only the active session retains native instruction memory. Another
        # session's reset must not evict it; switching sessions always does.
        if self.service is not None:
            self.service.model._policy_reasoner_memory_cache = None
            self.service.sparse_wam_runner.last_summary = None
        self.active_session = None
        self.active_signature = None

    def run(self, request, session_id):
        if request.noise is not None:
            raise UnsupportedConfiguration('Native Cosmos service accepts deterministic seed only')
        expected = {'num_steps': 4, 'guidance': 3.0, 'shift': 5.0}
        if set(request.sampler) - set(expected):
            raise UnsupportedConfiguration('Unsupported Cosmos sampler option')
        for key, value in request.sampler.items():
            if value != expected[key]:
                raise UnsupportedConfiguration(f'Pinned Cosmos sampler requires {key}={expected[key]}')
        from qi.engine import request_signature
        signature = request_signature(request)
        if self.active_session != session_id or self.active_signature != signature:
            self.reset()
            self.active_session = session_id
            self.active_signature = signature
        obs = request.observation
        from qi.pipelines.cosmos import CosmosPlugin
        native = CosmosPlugin().preprocess(obs)
        self.service.cfg = dataclasses.replace(self.service.cfg,
            seed=0 if request.seed is None else request.seed,
            deterministic_seed=request.seed is not None,
            decode_video=request.mode in {'joint', 'video'})
        try:
            output = self.service.infer(native)
        except BaseException:
            self.reset()
            raise
        result = CosmosPlugin().postprocess(output)
        result.cache_stats = self.service.sparse_wam_runner.last_summary or {}
        return result

    def prepare(self, requests):
        try:
            self.quantization.prepare(self.service.model.net, requests, lambda r: self.run(r, "calibration"))
            for request in requests:
                for _ in range(self.specs['execution'].warmup):
                    self.run(request, 'prepare')
            return self.quantization.plan
        finally:
            self.reset()

    def close(self):
        try:
            self.reset()
        finally:
            self.service = None
            try:
                if self._temporary is not None:
                    self._temporary.cleanup()
                    self._temporary = None
            finally:
                # The isolated worker owns the native single-rank process group.
                torch = sys.modules.get('torch')
                if (torch is not None and torch.distributed.is_available()
                        and torch.distributed.is_initialized()):
                    torch.distributed.destroy_process_group()


def main():
    # Native libraries can print at fd level; preserve a separate protocol fd.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'wb', buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    worker = Worker()
    try:
        while True:
            try:
                operation, payload = receive(sys.stdin.buffer, timeout=86400)
            except (RuntimeError, EOFError):
                return
            try:
                if operation == 'run':
                    result = worker.run(*payload)
                elif operation == 'close':
                    worker.close()
                    send(protocol, (True, None))
                    return
                elif operation in {'load', 'prepare', 'reset'}:
                    result = getattr(worker, operation)(payload)
                else:
                    raise ValueError(f'Unknown operation: {operation}')
                send(protocol, (True, result))
            except BaseException:
                send(protocol, (False, traceback.format_exc()))
    finally:
        try:
            worker.close()
        finally:
            protocol.close()


if __name__ == '__main__':
    main()
