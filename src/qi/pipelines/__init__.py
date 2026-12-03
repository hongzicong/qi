"""Built-in adapters; no heavyweight model import during registration."""
from threading import Lock
from qi.registry import models, hardware, reuse, environments, kernels

_lock = Lock()


def _lowbit_provider(*args, **kwargs):
    from qi.kernels.lowbit import LowBitKernelProvider
    return LowBitKernelProvider(*args, **kwargs)



def register_builtins():
    from .fastwam import FastWAMPlugin
    from .spacedreamer import SpaceDreamerPlugin
    from .cosmos import CosmosPlugin
    from qi.hardware import NvidiaBackend
    from qi.reuse import NoReuse, FixedStepReuse
    from qi.environments import PiperAdapter, LiberoAdapter, RoboTwinAdapter
    with _lock:
        for name, plugin in (("fastwam", FastWAMPlugin()), ("cosmos3", CosmosPlugin()),
                             ("spacedreamer", SpaceDreamerPlugin())):
            if name not in models.names():
                models.register(name, plugin)
        for registry, entries in (
            (hardware, {'nvidia': NvidiaBackend()}),
            (kernels, {'sm90_lowbit': _lowbit_provider}),
            (reuse, {'none': NoReuse(), 'fixed_step': FixedStepReuse()}),
            (environments, {'piper': PiperAdapter, 'libero': LiberoAdapter, 'robotwin': RoboTwinAdapter}),
        ):
            for name, implementation in entries.items():
                if name not in registry.names():
                    registry.register(name, implementation)
