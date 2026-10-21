"""Versioned Engine transport, independent of any robot or simulator SDK."""
from __future__ import annotations
from dataclasses import asdict
from multiprocessing.connection import Client, Listener
from qi.configuration import EngineConfig
from qi.specs import InferenceRequest, NeedsPrepare

PROTOCOL_VERSION=2


class EnginePolicy:
    def __init__(self, config: EngineConfig):
        self.engine=config.load()
        self.session=None

    def prepare(self, requests):
        self.disconnect()
        self.engine.prepare(requests)
        self.session=self.engine.open_session()

    def infer(self, request):
        if self.session is None: raise NeedsPrepare('Send prepare before inference')
        return self.session.infer(request)

    def reset(self):
        if self.session is not None: self.session.reset()

    def disconnect(self):
        session, self.session = self.session, None
        if session is not None:
            session.close()

    def close(self):
        try:
            self.engine.close()
        finally:
            self.session = None


def serve_engine_policy(config, *, host='127.0.0.1', port=8765, authkey='wam'):
    """Local/trusted Python IPC, preserving schemas and session provenance."""
    key=authkey.encode() if isinstance(authkey,str) else authkey
    policy=EnginePolicy(config)
    try:
        with Listener((host,port),authkey=key) as listener:
            shutdown=False
            while not shutdown:
                with listener.accept() as connection:
                    try:
                        while True:
                            message=connection.recv()
                            try:
                                if not isinstance(message,dict) or message.get('version')!=PROTOCOL_VERSION:
                                    raise ValueError('Expected Qi engine protocol version 2')
                                op=message['op']
                                if op=='describe':
                                    output={'capabilities':asdict(policy.engine.describe()),
                                            'action_schema':asdict(config.model.action_schema)}
                                elif op=='prepare':
                                    policy.prepare(message['requests']); output=None
                                elif op=='infer':
                                    request=message['request']
                                    if not isinstance(request,InferenceRequest): raise TypeError('Expected InferenceRequest')
                                    output=policy.infer(request)
                                elif op=='reset':
                                    policy.reset(); output=None
                                elif op=='shutdown':
                                    shutdown=True; output=None
                                else: raise ValueError(f'Unknown operation: {op}')
                                connection.send({'ok':True,'result':output})
                                if shutdown: break
                            except Exception as error:
                                connection.send({'ok':False,'error':f'{type(error).__name__}: {error}'})
                    except (EOFError,ConnectionError):
                        pass
                    finally:
                        policy.disconnect()
    finally:
        policy.close()


class EngineRemoteClient:
    def __init__(self, *, host='127.0.0.1', port=8765, authkey='wam'):
        key=authkey.encode() if isinstance(authkey,str) else authkey
        self.connection=Client((host,port),authkey=key)

    def _call(self,operation,**payload):
        self.connection.send({'version':PROTOCOL_VERSION,'op':operation,**payload})
        response=self.connection.recv()
        if not response['ok']: raise RuntimeError(response['error'])
        return response['result']

    def describe(self): return self._call('describe')
    def prepare(self,requests): return self._call('prepare',requests=list(requests))
    def infer(self,request): return self._call('infer',request=request)
    def reset(self): return self._call('reset')
    def close(self): self.connection.close()
    def __enter__(self): return self
    def __exit__(self,*exc): self.close()
