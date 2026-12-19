"""Compare the complete two-Linear FFN on real first-block captures."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from qi.kernels.orin import load_w4a8_ops


def check(capture, m, k, n):
    rows = 576 if m == 448 else m

    def linear_capture(a, b):
        return [
            t.cuda()
            for t in torch.load(
                capture / f"linear_{rows}_{a}_{b}_1.pt", weights_only=True
            )
        ]

    x, w1, b1 = linear_capture(k, n)
    _, w2, b2 = linear_capture(n, k)
    if m == 448:
        keep = torch.cat(
            [torch.arange(64), *(i * 64 + torch.arange(48) for i in range(1, 9))]
        ).cuda()
        x = x.index_select(0, keep)
    hidden = torch.empty((m, n), dtype=x.dtype, device=x.device)

    def original():
        return F.linear(F.gelu(F.linear(x, w1, b1), approximate="tanh"), w2, b2)

    def fused():
        torch.ops.qi_wan.bias_gelu_out(F.linear(x, w1), b1, hidden)
        return F.linear(hidden, w2, b2)

    diff = original().float() - fused().float()
    ms = {"original": [], "fused": []}
    methods = [("original", original), ("fused", fused)]
    for i in range(24):
        for name, fn in methods[:: 1 if i % 2 == 0 else -1]:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            fn()
            end.record()
            end.synchronize()
            if i >= 4:
                ms[name].append(start.elapsed_time(end))
    return dict(
        rows=m,
        width=k,
        hidden=n,
        total=diff.numel(),
        different=int(diff.count_nonzero()),
        max_abs=float(diff.abs().max()),
        rmse=float(diff.square().mean().sqrt()),
        timing_ms={
            k: dict(p50=np.median(v), p95=np.percentile(v, 95), samples=v)
            for k, v in ms.items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("captures", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    load_w4a8_ops()
    with torch.inference_mode():
        results = [
            check(a.captures, *shape)
            for shape in ((32, 576, 2304), (448, 3072, 14336), (576, 3072, 14336))
        ]
    a.report.write_text(json.dumps(results, indent=2) + "\n")
