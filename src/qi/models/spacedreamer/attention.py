"""Opt-in FA2 with per-call mask semantics and thread-local selection."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import Lock

_active = ContextVar("spacedreamer_fa2", default=False)
_lock = Lock()


def _wrap(original):
    import torch
    from qi.kernels.orin import load_orin_ops

    @wraps(original)
    def dispatch(q, k, v, num_heads, ctx_mask=None, compatibility_mode=True):
        if (
            _active.get()
            and q.is_cuda
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and q.ndim == k.ndim == v.ndim == 3
            and q.shape[0] == k.shape[0] == 1
            and q.shape[-1] == k.shape[-1] == 3072
            and k.shape == v.shape
            and num_heads == 24
            and compatibility_mode
            and (
                ctx_mask is None
                or (
                    ctx_mask.device == q.device
                    and ctx_mask.dtype == torch.bool
                    and ctx_mask.ndim <= 4
                    and all(
                        m == 1 or m == n
                        for m, n in zip(
                            reversed(ctx_mask.shape),
                            (k.shape[1], q.shape[1], num_heads, 1),
                        )
                    )
                    and bool(ctx_mask.all())
                )
            )
        ):
            q4, k4, v4 = (t.reshape(1, -1, 24, 128).contiguous() for t in (q, k, v))
            out = torch.empty_like(q4)
            lse = torch.empty((1, 24, q4.size(1)), device=q.device, dtype=torch.float32)
            load_orin_ops().attention_out(q4, k4, v4, out, lse)
            return out.flatten(2)
        return original(q, k, v, num_heads, ctx_mask, compatibility_mode)

    dispatch.qi_fa2_dispatch = True
    return dispatch


@contextmanager
def attention_route(route):
    if route == "fa2":
        from fastwam.models.wan22 import mot, wan_video_dit

        with _lock:
            for mod in (mot, wan_video_dit):
                if not getattr(mod.flash_attention, "qi_fa2_dispatch", False):
                    mod.flash_attention = _wrap(mod.flash_attention)
    token = _active.set(route == "fa2")
    try:
        yield
    finally:
        _active.reset(token)
