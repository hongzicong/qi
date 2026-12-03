"""Isolate dequantization, framework quantization and native W4 GPU kernel activity."""

import json
from pathlib import Path

# Reuse exactly the event protocol and shape-derived compact inputs of the main bench.
from measure import capture, out, ops, keep, measure, diff
import torch
from fastwam_steerquant.kernels.w4a8.ops import (
    pack_signed_int4,
    symmetric_scheduled_stream_linear,
)


def inspect(m, k, n):
    source_m = 576 if m == 448 else m
    x, w, b = torch.load(capture / f"linear_{source_m}_{k}_{n}_1.pt", weights_only=True)
    x, w, b = x.cuda(), w.cuda(), b.cuda()
    if m == 448:
        x = x.index_select(0, keep)
    qa = torch.empty_like(x, dtype=torch.int8)
    sa = torch.empty(m, device="cuda")
    ops.quant_out(x, qa, sa, True)
    sw = w.float().abs().amax(1).clamp_min(1e-8) / 127
    qw = (w.float() / sw[:, None]).round().clamp(-127, 127).char()
    acc = torch._int_mm(qa, qw.T)
    y = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    one = sw[:1].contiguous()

    def dq():
        ops.dequant_out(acc, one, one, y)
        return y

    torch.testing.assert_close(
        dq(), (acc.float() * (one * one)).bfloat16(), rtol=0, atol=0
    )

    def torch_quant():
        xf = x.float()
        scales = (xf.abs().amax(1) / 127).clamp_min(1e-10)
        return (xf * scales.reciprocal()[:, None]).round().clamp(
            -127, 127
        ).char(), scales

    def int_mm_linear():
        ops.quant_out(x, qa, sa, True)
        z = torch._int_mm(qa, qw.T)
        return (z.float() * sa[:, None] * sw + b).bfloat16()

    methods = {
        "flash_quant": lambda: ops.quant_out(x, qa, sa, True),
        "torch_quant": torch_quant,
        "flash_scalar_dequant": dq,
        "torch_scalar_dequant": lambda: (acc.float() * (one * one)).bfloat16(),
        "aten_int_mm": lambda: torch._int_mm(qa, qw.T),
        "aten_int_mm_linear": int_mm_linear,
    }
    checks = {
        "scalar_dequant": "exact",
        "int_mm_linear": diff(
            int_mm_linear(), (acc.float() * sa[:, None] * sw + b).bfloat16()
        ),
    }
    # CUPTI reports the actual GEMM device duration inside the original W4 extension.
    packed = pack_signed_int4((qw.float() / 18).round().clamp(-7, 7).char())
    counts = [64] * 9 if m == 576 else [64] + [48] * 8
    gains = torch.ones((1, 9), device="cuda")
    clip = torch.ones(1, device="cuda")
    inverse = torch.ones(k, device="cuda")

    def part(v, cs, g):
        return symmetric_scheduled_stream_linear(
            v, packed, sw, b, inverse, clip, g, cs, 0
        )

    def full():
        if m == 576:
            return part(x, counts, gains)
        return torch.cat(
            (
                part(x[:64], counts[:1], gains[:, :1]),
                part(x[64:], counts[1:], gains[:, 1:]),
            )
        )

    for _ in range(10):
        full()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        for _ in range(10):
            full()
        torch.cuda.synchronize()
    gpu = [e for e in prof.events() if "CUDA" in str(e.device_type)]
    times = {}
    for event in gpu:
        times.setdefault(event.name, []).append(event.time_range.elapsed_us())
    row = dict(
        case=f"mm_{m}_{k}_{n}",
        timings=measure(methods),
        checks=checks,
        w4_device_us=times,
    )
    with (out / "auxiliary.jsonl").open("a") as f:
        print(json.dumps(row), file=f)
    print(m, k, n, [(name[:70], len(v)) for name, v in times.items()], flush=True)


if __name__ == "__main__":
    completed = set()
    if (out / "auxiliary.jsonl").exists():
        completed = {
            json.loads(l)["case"]
            for l in (out / "auxiliary.jsonl").read_text().splitlines()
        }
    for m in (448, 576):
        for k, n in [(3072, 3072), (3072, 14336), (14336, 3072)]:
            if f"mm_{m}_{k}_{n}" not in completed:
                inspect(m, k, n)
