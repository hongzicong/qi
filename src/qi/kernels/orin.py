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
