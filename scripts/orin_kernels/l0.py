"""Boundary and graph-replay tests supplement per-shape real-tensor references."""

from pathlib import Path
import json
import torch

out = Path("/output")
torch.ops.load_library(str(out / "build/ops.so"))
ops = torch.ops.qi_orin
results = {}
torch.manual_seed(761)
for m in (32, 128, 448, 576):
    k, n = 128, 256
    x = torch.randint(-127, 128, (m, k), device="cuda").bfloat16()
    x[:, 0] = 127
    x[:, 1:5] = torch.tensor([0.5, -0.5, 1.5, -1.5], device="cuda")
    x[0] = 0
    w = torch.randint(-9, 10, (n, k), device="cuda", dtype=torch.int8)
    ones = torch.ones(n, device="cuda")
    y = torch.empty((m, n), dtype=x.dtype, device="cuda")
    q = torch.empty_like(x, dtype=torch.int8)
    s = torch.empty(m, device="cuda")
    expected = x.float().round().char()
    accumulator = expected.float() @ w.float().T
    for flash in (False, True):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            ops.quant_out(x, q, s, flash)
            ops.gemm_out(q, w, s, ones, None, y, flash, True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                ops.quant_out(x, q, s, flash)
                ops.gemm_out(q, w, s, ones, None, y, flash, True)
            q.fill_(41)
            y.fill_(float("nan"))
            graph.replay()
        stream.synchronize()
        torch.testing.assert_close(q, expected, rtol=0, atol=0)
        assert s[0].item() > 0 and torch.all(s[1:] == 1)
        torch.testing.assert_close(y, accumulator.bfloat16(), rtol=0, atol=0)
        results[f"{m}_{'flash' if flash else 'qi'}"] = (
            "integer_quant_exact_bf16_gemm_exact_graph"
        )
    a = torch.tensor([0.25], device="cuda")
    scale = torch.tensor([0.125], device="cuda")
    acc = accumulator.int().contiguous()
    ops.dequant_out(acc, a, scale, y)
    torch.testing.assert_close(y, (acc.float() * a * scale).bfloat16(), rtol=0, atol=0)
    # Scalar dequant has different semantics from the row/column GEMM epilogue.
    results[f"dequant_{m}"] = "exact"
with torch.device("meta"):
    mx = torch.empty(32, 128, dtype=torch.bfloat16)
    ops.quant_out(mx, torch.empty_like(mx, dtype=torch.int8), torch.empty(32), True)
(out / "l0.json").write_text(json.dumps(results, indent=2))
print(results)
