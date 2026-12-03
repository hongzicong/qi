"""Exercise the public operators from a Qi installation on an SM87 GPU."""
import math
import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 7),
                     "requires a Jetson Orin GPU")
class OrinInstallTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qi.kernels.orin import load_orin_ops
        cls.ops = load_orin_ops()
        torch.manual_seed(0)

    def test_attention_and_lse(self):
        for rows, keys in ((576, 608), (32, 608), (576, 128), (32, 129),
                           (448, 480), (32, 480), (448, 128)):
            with self.subTest(rows=rows, keys=keys):
                make = lambda size: torch.randn((1, size, 24, 128), device="cuda", dtype=torch.bfloat16)
                q, k, v = make(rows), make(keys), make(keys)
                out = torch.empty_like(q)
                lse = torch.empty((1, 24, rows), device="cuda")
                self.ops.attention_out(q, k, v, out, lse)
                scores = (q.float().transpose(1, 2) @ k.float().transpose(1, 2).transpose(-2, -1)) / math.sqrt(128)
                ref = (scores.softmax(-1) @ v.float().transpose(1, 2)).transpose(1, 2)
                rel_rmse = (out.float() - ref).square().mean().sqrt() / ref.square().mean().sqrt()
                self.assertLess(rel_rmse.item(), 0.01)
                torch.testing.assert_close(lse, scores.logsumexp(-1), rtol=1e-4, atol=2e-4)

    def test_quant_dequant_and_existing_gemm(self):
        from qi.quantization.backends.int8_w8a8_ops import load_int8_w8a8_ops
        load_int8_w8a8_ops()
        for rows in (32, 128, 448, 576):
            with self.subTest(rows=rows):
                x = torch.randint(-127, 128, (rows, 128), device="cuda").bfloat16()
                x[:, 0] = 127
                x[:, 1:5] = torch.tensor([0.5, -0.5, 1.5, -1.5], device="cuda")
                x[0].zero_()
                q = torch.empty_like(x, dtype=torch.int8)
                scales = torch.empty(rows, device="cuda")
                self.ops.quant_out(x, q, scales)
                expected = x.round().to(torch.int8)
                torch.testing.assert_close(q, expected, rtol=0, atol=0)
                self.assertGreater(scales[0].item(), 0)
                torch.testing.assert_close(scales[1:], torch.ones_like(scales[1:]), rtol=0, atol=0)
                w = torch.randint(-9, 10, (256, 128), dtype=torch.int8, device="cuda")
                acc = (expected.float() @ w.float().T).int()
                unit = torch.ones(256, device="cuda")
                actual = torch.ops.qi_int8_w8a8.linear(x, w, unit)
                torch.testing.assert_close(actual, acc.bfloat16(), rtol=0, atol=0)
                out = torch.empty_like(actual)
                scale = torch.tensor([0.25], device="cuda")
                self.ops.dequant_out(acc, scale, scale, out)
                torch.testing.assert_close(out, (acc.float() / 16).bfloat16(), rtol=0, atol=0)

    def test_nondefault_stream_graph(self):
        q = torch.randn((1, 32, 24, 128), device="cuda", dtype=torch.bfloat16)
        out = torch.empty_like(q)
        lse = torch.empty((1, 24, 32), device="cuda")
        x = q.view(32, -1)
        quantized = torch.empty_like(x, dtype=torch.int8)
        scales = torch.empty(32, device="cuda")
        acc = torch.arange(32, dtype=torch.int32, device="cuda")
        unit = torch.ones(1, device="cuda")
        decoded = torch.empty(32, dtype=torch.bfloat16, device="cuda")

        def run():
            self.ops.attention_out(q, q, q, out, lse)
            self.ops.quant_out(x, quantized, scales)
            self.ops.dequant_out(acc, unit, unit, decoded)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
            results = (out, lse, quantized, scales, decoded)
            expected = [tensor.clone() for tensor in results]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                run()
            for tensor in results:
                tensor.zero_()
            graph.replay()
        torch.cuda.current_stream().wait_stream(stream)
        for tensor, ref in zip(results, expected):
            torch.testing.assert_close(tensor, ref, rtol=0, atol=0)

    def test_meta_and_invalid_inputs(self):
        x = torch.empty((2, 32), device="meta", dtype=torch.bfloat16)
        q = torch.empty_like(x, dtype=torch.int8)
        self.ops.quant_out(x, q, torch.empty(2, device="meta"))
        with self.assertRaises(RuntimeError):
            self.ops.quant_out(x, q, torch.empty(3, device="meta"))
        z = torch.zeros((1, 32, 24, 128), dtype=torch.bfloat16, device="cuda")
        with self.assertRaises(RuntimeError):
            self.ops.attention_out(z, z, z, z, torch.empty((1, 24, 32), device="cuda"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
