"""Check standalone static tensor quantization on SM87 incl. graph replays."""
import torch

from qi.kernels.orin import load_w4a8_ops


def main():
    load_w4a8_ops()
    op = torch.ops.qi_wan.static_int8_out
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for length in (32, 448, 576):
            x = torch.randn(length, 3072, dtype=torch.bfloat16, device="cuda")
            x[0, :8] = torch.tensor([-999, -126.5, -1.5, -0.5, 0.5, 1.5, 126.5, 999])
            out = torch.empty_like(x, dtype=torch.int8)
            scale = torch.ones((), dtype=torch.float32, device="cuda")
            op(x, scale, out)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                op(x, scale, out)
            for delta in (1.0, 0.01, 0.03125):
                scale.fill_(delta)
                graph.replay()
                torch.testing.assert_close(out, (x.float()/scale).round().clip(-127, 127).to(torch.int8))
                x.neg_()
    meta = torch.empty(9, device="meta", dtype=torch.bfloat16)
    op(meta, torch.empty((), device="meta"), meta.to(torch.int8))
    try:
        op(meta, torch.empty(2, device="meta"), meta.to(torch.int8))
    except RuntimeError:
        pass
    else:
        raise AssertionError("Invalid static scale shape accepted")
    print("PASS static INT8: three shapes x three changing scales and Meta validation")


if __name__ == "__main__":
    main()
