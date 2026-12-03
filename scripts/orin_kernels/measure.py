"""Paired Orin microbenchmarks. Real dense operands; deterministic compact K48 proxies."""

import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F

out = Path("/output")
capture = out / "capture"
torch.ops.load_library(str(out / "build/ops.so"))
ops = torch.ops.qi_orin
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
keep = torch.cat(
    [torch.arange(64), *[64 * i + torch.arange(48) for i in range(1, 9)]]
).cuda()
parser = argparse.ArgumentParser()
parser.add_argument("group", choices=["attention", "linear"])
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--samples", type=int, default=200)
parser.add_argument("--warmup", type=int, default=30)
args = parser.parse_args() if __name__ == "__main__" else parser.parse_args(["linear"])
log = out / (args.group + ".jsonl")


def save(row):
    with log.open("a") as file:
        print(json.dumps(row, allow_nan=False), file=file)
    print(row["case"], row.get("best", ""), flush=True)


def diff(actual, reference):
    delta = (actual.float() - reference.float()).abs()
    return dict(
        max_abs=delta.max().item(),
        rmse=delta.square().mean().sqrt().item(),
        relative_rmse=(
            delta.square().mean().sqrt()
            / reference.float().square().mean().sqrt().clamp_min(1e-12)
        ).item(),
        exact=torch.equal(actual, reference),
    )


def measure(methods):
    """Events bound individual eager calls; alternate provider order between rounds."""
    rows = {name: [] for name in methods}
    for r in range(args.rounds):
        order = list(methods)
        random.Random(741 + r).shuffle(order)
        for name in order:
            fn = methods[name]
            for _ in range(args.warmup):
                fn()
            torch.cuda.synchronize()
            events = [
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for _ in range(args.samples)
            ]
            for start, end in events:
                start.record()
                fn()
                end.record()
            torch.cuda.synchronize()
            rows[name].append([start.elapsed_time(end) * 1000 for start, end in events])
    return {
        name: dict(
            p50=float(np.median(v)),
            p95=float(np.percentile(v, 95)),
            round_p50=np.median(v, axis=1).tolist(),
        )
        for name, v in rows.items()
    }


def graph_check(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = fn()
    graph.replay()
    torch.cuda.synchronize()
    return y


def attention(file, sparse):
    q, k, v, h, mask = torch.load(file, weights_only=True)
    q, k, v = [t.cuda().reshape(1, -1, h, 128) for t in (q, k, v)]
    mask = mask.cuda() if mask is not None else None
    if sparse:
        if q.size(1) == 576:
            q = q.index_select(1, keep)
            if mask is not None and mask.size(-2) > 1:
                mask = mask.index_select(-2, keep)
        if k.size(1) == 608:
            indices = torch.cat([keep, torch.arange(576, 608, device="cuda")])
            k, v = k.index_select(1, indices), v.index_select(1, indices)
            if mask is not None:
                mask = mask.index_select(-1, indices)
    m, l = q.size(1), k.size(1)
    qh, kh, vh = (x.transpose(1, 2) for x in (q, k, v))
    scores = qh.float() @ kh.float().transpose(-1, -2) / math.sqrt(128)
    if mask is not None:
        scores.masked_fill_(~mask, -torch.inf)
    true_lse = torch.logsumexp(scores, -1)
    reference = (scores.softmax(-1) @ vh.float()).transpose(1, 2).contiguous()

    def sdpa(mask):
        return (
            F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask)
            .transpose(1, 2)
            .contiguous()
        )

    methods = {"sdpa_native": lambda: sdpa(mask)}
    checks = {"sdpa_native": diff(methods["sdpa_native"](), reference)}
    all_true = mask is None or mask.all().item()
    if all_true:
        methods["sdpa_nomask"] = lambda: sdpa(None)
        o = torch.empty(q.shape, device="cuda", dtype=q.dtype)
        lse = torch.empty((1, h, m), device="cuda")

        def fa():
            ops.attention_out(q.contiguous(), k.contiguous(), v.contiguous(), o, lse)
            return o

        fa()
        checks["fa2"] = diff(o, reference)
        checks["lse"] = diff(lse, true_lse)
        torch.testing.assert_close(lse, true_lse, rtol=1e-4, atol=2e-4)
        assert checks["fa2"]["relative_rmse"] < 0.01
        graph_check(fa)
        methods["fa2"] = fa
    save(
        dict(
            case=f"attn_{m}_{l}",
            timings=measure(methods),
            checks=checks,
            all_true=bool(all_true),
        )
    )


def int_product(a, w):
    # Each FP32 product sum below 2^24 is exact, including the K=14336 case.
    result = torch.zeros((a.size(0), w.size(0)), device="cuda", dtype=torch.int32)
    for i in range(0, a.size(1), 512):
        result += (a[:, i : i + 512].float() @ w[:, i : i + 512].float().T).int()
    return result


def linear(file, sparse):
    x, w, b = torch.load(file, weights_only=True)
    x, w, b = x.cuda(), w.cuda(), b.cuda()
    if sparse:
        x = x.index_select(0, keep)
    m, k = x.shape
    n = w.size(0)
    case = f"mm_{m}_{k}_{n}"
    methods = {
        "bf16_linear": lambda: F.linear(x, w, b),
        "bf16_gemm": lambda: F.linear(x, w),
    }
    checks = {}
    ref = F.linear(x.float(), w.float(), b.float())
    checks["bf16_linear"] = diff(methods["bf16_linear"](), ref)
    if n % 8 == 0 and k % 32 == 0:
        scales = w.float().abs().amax(1).clamp_min(1e-8) / 127
        qw = (w.float() / scales[:, None]).round().clamp(-127, 127).to(torch.int8)
        a = torch.empty_like(x, dtype=torch.int8)
        s = torch.empty(m, device="cuda")
        y = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        # CUDA tensor division by a scalar can multiply by its rounded reciprocal.
        # The pinned kernels use rounded FP32 division then reciprocal, then RN-even.
        host = x.float().cpu().numpy()
        hs = np.maximum(
            np.max(np.abs(host), axis=1) / np.float32(127), np.float32(1e-10)
        )
        ref_s = torch.from_numpy(hs).cuda()
        ref_a = torch.from_numpy(
            np.rint(host * (np.float32(1) / hs)[:, None])
            .clip(-127, 127)
            .astype(np.int8)
        ).cuda()
        acc = int_product(ref_a, qw)
        real = acc.float() * ref_s[:, None] * scales

        def quant(flash):
            ops.quant_out(x, a, s, flash)
            return a

        fallback = {False: False, True: False}

        def matmul(flash, fused):
            ops.gemm_out(
                a, qw, s, scales, b if fused else None, y, flash, fallback[flash]
            )
            return y

        def complete(flash):
            quant(flash)
            result = matmul(flash, not flash)
            return result.add_(b) if flash else result

        for name, flash in (("qi", False), ("flash", True)):
            quant(flash)
            assert torch.equal(a, ref_a), case + ": quant integers differ"
            torch.testing.assert_close(s, ref_s, rtol=2e-7, atol=0)
            methods[name + "_quant"] = lambda f=flash: quant(f)
            try:
                actual = matmul(flash, False)
                torch.cuda.synchronize()
            except RuntimeError as exc:
                checks[name + "_default_error"] = str(exc)
                fallback[flash] = True
                actual = matmul(flash, False)
                torch.cuda.synchronize()
                checks[name + "_fallback"] = "64x128"
            check = diff(actual, real.bfloat16())
            assert check["relative_rmse"] < 0.001, (case, check)
            methods[name + "_gemm"] = lambda f=flash: matmul(f, False)
            expected = real.bfloat16() + b if flash else (real + b).bfloat16()
            got = complete(flash)
            checks[name + "_linear"] = diff(got, expected)
            assert checks[name + "_linear"]["relative_rmse"] < 0.001
            methods[name + "_linear"] = lambda f=flash: complete(f)
            graph_check(methods[name + "_linear"])
        # Native W4A8 with test scales on these weights (no task calibration).
        from fastwam_steerquant.kernels.w4a8.ops import (
            pack_signed_int4,
            symmetric_scheduled_stream_linear,
        )

        sw = w.float().abs().amax(1).clamp_min(1e-8) / 7
        w4 = (w.float() / sw[:, None]).round().clamp(-7, 7).char()
        packed = pack_signed_int4(w4)
        counts = {576: [64] * 9, 448: [64] + [48] * 8, 32: [4] * 8, 129: [128, 1]}.get(
            m, [m]
        )
        gain = (
            torch.tensor(
                [1 if i % 2 == 0 else 0.5 for i in range(len(counts))], device="cuda"
            )
            .float()
            .view(1, -1)
        )
        clip = (x.float().abs().max() / 127).clamp_min(1e-9).reshape(1)
        inverse = torch.ones(k, device="cuda")

        def w4part(inp, g, cs):
            return symmetric_scheduled_stream_linear(
                inp, packed, sw, b, inverse, clip, g, cs, 0
            )

        def w4full():
            if m == 448:
                return torch.cat(
                    (
                        w4part(x[:64], gain[:, :1], counts[:1]),
                        w4part(x[64:], gain[:, 1:], counts[1:]),
                    )
                )
            return w4part(x, gain, counts)

        gains = gain.flatten().repeat_interleave(torch.tensor(counts, device="cuda"))
        wa = (x.float() * (gains / clip)[:, None]).round().clamp(-127, 127).char()
        wref = (
            int_product(wa, w4).float() * (clip / gains)[:, None] * sw + b
        ).bfloat16()
        checks["w4_linear"] = diff(w4full(), wref)
        assert checks["w4_linear"]["relative_rmse"] < 0.001, (case, checks["w4_linear"])
        methods["w4_linear"] = w4full
    timings = measure(methods)
    save(
        dict(
            case=case,
            timings=timings,
            checks=checks,
            best=min(
                (s for s in timings if s.endswith("_linear")),
                key=lambda s: timings[s]["p50"],
            ),
        )
    )


if __name__ == "__main__":
    seen = set()
    if log.exists():
        seen = {json.loads(line)["case"] for line in log.read_text().splitlines()}
    with torch.inference_mode():
        for file in sorted(capture.glob(args.group + "_*.pt")):
            fields = file.stem.split("_")
            for sparse in [False, True]:
                if args.group == "attention":
                    q, k = map(int, fields[1:])
                    if sparse and q != 576 and k != 608:
                        continue
                    case = f"attn_{448 if sparse and q==576 else q}_{480 if sparse and k==608 else k}"
                    fn = attention
                else:
                    m, k, n = map(int, fields[1:4])
                    if sparse and m != 576:
                        continue
                    case = f"mm_{448 if sparse else m}_{k}_{n}"
                    fn = linear
                if case not in seen:
                    fn(file, sparse)
