"""Validate scheduled activation quantization and compare SM87 FFN tiles."""
import json
import statistics

import torch
from fastwam_steerquant.kernels.w4a8.ops import pack_signed_int4
from qi.kernels.orin import load_w4a8_ops, load_w8a8_ops


def operands(m, k, n, bits):
    maximum = 2**(bits-1)
    w = torch.randint(-maximum, maximum, (n,k), dtype=torch.int8)
    weight = pack_signed_int4(w) if bits == 4 else w
    x = torch.randn(m, k, dtype=torch.bfloat16)
    inv = torch.ones(k)
    inv[1::2] = 0.5
    gains = torch.ones(4, m)
    gains[:, :min(m, 64)] = 2
    gains[2:] *= 0.5
    clips = torch.tensor([1., 2., 4., 8.]) / 128
    scales = torch.full((n,), 1/32.)
    bias = torch.arange(n).remainder(16).bfloat16()
    args = [t.cuda() for t in (x, weight, scales, inv, clips, gains, torch.tensor(0, dtype=torch.int32),
                               bias, torch.empty_like(x, dtype=torch.int8), torch.empty(m),
                               torch.empty((m,n), dtype=torch.bfloat16))]
    return args, w


def check(op, bits, m):
    args, w = operands(m, 64, 72, bits)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        op(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            op(*args)
    torch.cuda.current_stream().wait_stream(stream)
    for step in range(4):
        args[6].fill_(step)
        args[0].neg_()
        graph.replay()
        x, _, scales, inv, clips, gains, _, bias, q, row, out = (t.cpu() for t in args)
        scale = clips[step] / gains[step]
        expected_q = (x.float() * inv / scale[:, None]).round().clamp(-127,127).int()
        expected = ((expected_q @ w.int().T).float() * scale[:,None] * scales + bias).bfloat16()
        for actual, ref in ((row, scale), (q.int(), expected_q), (out, expected)):
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)


def bench(op, args):
    for _ in range(4):
        op(*args)
    samples = []
    for _ in range(15):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        for _ in range(5):
            op(*args)
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b)/5)
    return round(statistics.median(samples), 6)


if __name__ == "__main__":
    torch.manual_seed(42)
    for bits, ops in ((4, load_w4a8_ops()), (8, load_w8a8_ops())):
        for op in (ops.linear_out, ops.linear_128_out):
            for rows in (32,128,448,576):
                check(op, bits, rows)
        print("PASS", bits, "bits, 2 tiles x 4 layouts x 4 steps", flush=True)
        for m in (448,576):
            for k, n in ((3072,14336),(14336,3072)):
                args, _ = operands(m, k, n, bits)
                fast = bench(ops.linear_out, args)
                result = args[-1].clone()
                small = bench(ops.linear_128_out, args)
                torch.testing.assert_close(args[-1], result, atol=0, rtol=0)
                print(json.dumps(dict(bits=bits, m=m, k=k, n=n, ms256=fast, ms128=small)), flush=True)
