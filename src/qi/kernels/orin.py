"""Load the packaged SM87 operators on demand."""
from functools import lru_cache
from importlib.util import find_spec


@lru_cache(maxsize=1)
def load_orin_ops():
    """Register the CUDA and Meta implementations and return torch.ops.qi_flashrt."""
    import torch

    spec = find_spec("qi.kernels._orin_ops")
    if spec is None or spec.origin is None:
        raise RuntimeError("Rebuild Qi with QI_BUILD_ORIN_OPS=1 in the Orin CUDA/Torch environment.")
    torch.ops.load_library(spec.origin)
    return torch.ops.qi_flashrt


@lru_cache(maxsize=1)
def load_w4a8_ops():
    import torch

    spec = find_spec("qi.kernels._steer_ops")
    if spec is None or spec.origin is None:
        raise RuntimeError("Rebuild Qi with QI_BUILD_STEERQUANT=1 and QI_CUTLASS_DIR on Orin")
    torch.ops.load_library(spec.origin)
    return torch.ops.qi_w4a8


@lru_cache(maxsize=1)
def load_w8a8_ops():
    """Load the scheduled INT8 variant registered by the same SteerQuant extension."""
    import torch

    load_w4a8_ops()
    return torch.ops.qi_w8a8_steer
