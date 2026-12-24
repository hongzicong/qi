"""SM87 L0 tests. No weights, cameras, or robot APIs."""

import unittest

import torch
from torch.nn import functional as F
from qi.kernels.orin import load_w4a8_ops, load_w8a8_ops


def bf(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        fn()
        with torch.cuda.graph(graph, stream=stream):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    return graph


def exact(a, b):
    torch.testing.assert_close(a, b, atol=0, rtol=0)


@unittest.skipUnless(torch.cuda.is_available(), "SM87 CUDA required")
class SpaceDreamerFusions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(24)
        cls.ops = (load_w4a8_ops(), load_w8a8_ops())
        cls.wan = torch.ops.qi_wan
        print(torch.__version__, torch.version.cuda, torch.cuda.get_device_properties(0))

    def test_video(self):
        for keep in (48, 56):
            n = 64 + 8 * keep
            pos = torch.arange(n, device="cuda")
            x, t, mod = bf(576, 3072), bf(576, 3072), bf(576, 6, 3072)
            outs = [torch.empty_like(a[:n]) for a in (x, t, mod)]
            base, updates, merged = bf(576, 576), bf(n, 576), bf(9, 16, 16, 144)

            def apply():
                self.wan.compact_video_out(x, t, mod, pos, *outs)
                self.wan.scatter_velocity_out(base, updates, pos, merged)

            graph = capture(apply)
            for _ in range(3):
                pos.copy_(torch.randperm(576, device="cuda")[:n].sort().values)
                base.neg_()
                graph.replay()
                for a, b in zip(outs, (x, t, mod)):
                    exact(a, b.index_select(0, pos))
                gold = base.index_copy(0, pos, updates).view(9, 8, 8, 2, 2, 144)
                exact(merged, gold.permute(0, 1, 3, 2, 4, 5).reshape_as(merged))

    def test_gather_rope(self):
        for src, n, length in ((576, 448, 576), (448, 448, 576), (576, 576, 576), (32, 32, 32)):
            q, k, v = [bf(src, 24, 128) for _ in range(3)]
            out = bf(3, n + 64, 24, 128)
            qo, ko, vo = out[:, 32 : 32 + n].unbind()
            freqs = torch.randn((length, 64), device="cuda", dtype=torch.complex128)
            pos = torch.arange(n, device="cuda")
            graph = capture(lambda: self.wan.gather_rope_out(q, k, v, freqs, pos, qo, ko, vo))
            for _ in range(2):
                pos.copy_(torch.randperm(length, device="cuda")[:n])
                graph.replay()

                def take(a):
                    return a.index_select(0, pos) if src == length else a

                exact(vo, take(v))
                for dst, a in ((qo, q), (ko, k)):
                    z = torch.view_as_complex(take(a).double().view(n, 24, 64, 2))
                    exact(dst, torch.view_as_real(z * freqs[pos, None]).flatten(2).bfloat16())

    def test_adaln(self):
        for n in (448, 512, 576):
            x = bf(n, 3072)
            mod = bf(n, 6, 3072)
            scale, shift = mod[:, 4], mod[:, 3]
            inv = torch.rand(3072, device="cuda") + 0.5
            clips = torch.tensor([0.04, 0.03, 0.025, 0.02], device="cuda")
            gains = torch.rand((4, n), device="cuda") + 0.5
            step = torch.zeros((), device="cuda", dtype=torch.int32)
            q = torch.empty_like(x, dtype=torch.int8)
            rows = torch.empty(n, device="cuda")
            args = (x, scale, shift, 1e-6, inv, clips, gains, step, q, rows)
            self.wan.adaln_quant_out(*(a.to("meta") if torch.is_tensor(a) else a for a in args))
            with self.assertRaises(RuntimeError):
                self.wan.adaln_quant_out(*args[:-1], rows[:-1])
            graph = capture(lambda: self.wan.adaln_quant_out(*args))
            changed = 0
            for i in range(4):
                step.fill_(i)
                x.normal_()
                graph.replay()
                ref = F.layer_norm(x, (3072,), eps=1e-6) * (1 + scale) + shift
                gold = (
                    (ref.float() * inv * (gains[i] / clips[i])[:, None])
                    .round()
                    .clamp(-127, 127)
                    .to(torch.int8)
                )
                exact(rows, clips[i] / gains[i])
                changed += (q != gold).sum().item()
                exact(q, gold)
            print("AdaLN", n, "changed A8", changed, "/", 4 * x.numel())
            self.assertEqual(changed, 0)

    def test_gated_and_prequantized(self):
        from fastwam_steerquant.kernels.w4a8.ops import pack_signed_int4

        for bits, op in zip((4, 8), self.ops):
            for m, k, n in ((448, 64, 72), (576, 14336, 3072), (448, 3072, 14336)):
                x = bf(m, k)
                w = torch.randint(-(1 << (bits - 1)), 1 << (bits - 1), (n, k), dtype=torch.int8)
                packed = (pack_signed_int4(w) if bits == 4 else w).cuda()
                scales = torch.rand(n, device="cuda") * 0.025
                inv = torch.rand(k, device="cuda") + 0.5
                gains = torch.rand((4, m), device="cuda") + 0.5
                step = torch.zeros((), device="cuda", dtype=torch.int32)
                clips = torch.tensor([0.03, 0.02, 0.04, 0.05], device="cuda")
                bias = bf(n) if k != 64 else None
                args = (x, packed, scales, inv, clips, gains, step, bias)
                mod = bf(m, 6, n)
                gate, residual = mod[:, 5], bf(m, n)
                q, rows = torch.empty_like(x, dtype=torch.int8), torch.empty(m, device="cuda")
                ref, got, plain = bf(m, n), bf(m, n), bf(m, n)

                def apply():
                    op.gated_128_out(*args, gate, residual, q, rows, got)
                    op.gemm_128_out(q, packed, scales, rows, bias, plain)

                graph = capture(apply)
                for i in range(4):
                    step.fill_(i)
                    gate.neg_()
                    x.neg_()
                    graph.replay()
                    op.linear_128_out(*args, q, rows, ref)
                    exact(plain, ref)
                    exact(got, residual + gate * ref)
                print("epilogue exact", bits, m, k, n)


if __name__ == "__main__":
    unittest.main(verbosity=2)
