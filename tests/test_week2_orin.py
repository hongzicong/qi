"""Week-two CUDA/Meta contracts, measured with an installed wheel on SM87."""

import unittest

import torch
from torch.nn import functional as F
from qi.kernels.orin import load_w4a8_ops


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 7),
    "requires SM87",
)
class OrinWeek2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w4 = load_w4a8_ops()
        cls.wan = torch.ops.qi_wan
        torch.manual_seed(13)

    def test_gelu(self):
        for rows, width in ((32, 2304), (576, 14336), (448, 14336)):
            x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
            bias = torch.randn(width, device=x.device, dtype=x.dtype)
            out = torch.empty_like(x)
            self.wan.bias_gelu_out(x, bias, out)
            ref = F.gelu(x + bias, approximate="tanh")
            torch.testing.assert_close(out, ref, rtol=0, atol=2e-6)

    def test_norm_modulate(self):
        for rows, width, groups in ((32, 576, 1), (576, 3072, 9), (448, 3072, 448)):
            x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
            residual = torch.randn_like(x)
            scale, shift = (
                torch.randn(groups, width, device=x.device, dtype=x.dtype) * 0.1
                for _ in range(2)
            )
            ref = F.layer_norm(residual + x, (width,), eps=1e-6)
            ref = (
                ref.view(groups, -1, width) * (1 + scale[:, None]) + shift[:, None]
            ).view_as(x)
            y = torch.empty_like(x)
            self.wan.residual_ln_mod_out(residual, x, scale, shift, 1e-6, y)
            torch.testing.assert_close(y, ref, rtol=0.016, atol=0.016)
            print("norm", rows, "max abs", float((y.float() - ref).abs().max()))

    def test_rope(self):
        for rows in (32, 448, 576):
            # Build time/height/width bands in the same channel order as Wan.
            positions = torch.arange(576, device="cuda")
            coords = (positions // 64, positions // 8 % 8, positions % 8)
            widths = (22, 21, 21)
            phase = torch.cat(
                [
                    c.double()[:, None]
                    * 10000 ** (-torch.arange(n, device="cuda").double() / n)
                    for c, n in zip(coords, widths)
                ],
                dim=1,
            )
            if rows == 32:
                phase = positions.double()[:, None] * 10000 ** (
                    -torch.arange(64, device="cuda").double() / 64
                )
            freqs = torch.polar(torch.ones_like(phase), phase)
            ids = (
                positions[:rows]
                if rows != 448
                else torch.cat(
                    (positions[:64], positions[64:].view(8, 64)[:, :48].flatten())
                )
            )
            q, k = (
                torch.randn(rows, 24, 128, device="cuda", dtype=torch.bfloat16)
                for _ in range(2)
            )
            qo, ko = torch.empty_like(q), torch.empty_like(k)
            self.wan.rope_out(q, k, freqs, ids, qo, ko)
            for src, out in ((q, qo), (k, ko)):
                z = torch.view_as_complex(src.double().reshape(rows, 24, 64, 2))
                expected = (
                    torch.view_as_real(z * freqs[ids, None, :]).flatten(2).bfloat16()
                )
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_attention_mask_routing(self):
        from unittest.mock import Mock
        from qi.models.spacedreamer.attention import _active, _wrap

        def sdpa(q, k, v, heads, mask, compatibility):
            q, k, v = (t.reshape(1, -1, heads, 128).transpose(1, 2) for t in (q, k, v))
            return (
                F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                .transpose(1, 2)
                .flatten(2)
            )

        original = Mock(side_effect=sdpa)
        dispatch = _wrap(original)
        q, k, v = (
            torch.randn(1, n, 3072, device="cuda", dtype=torch.bfloat16)
            for n in (32, 128, 128)
        )
        visible = torch.ones(1, 1, 32, 128, device="cuda", dtype=torch.bool)
        hidden = visible.clone()
        hidden[..., -64:] = False
        token = _active.set(True)
        try:
            for mask in (None, visible):
                actual = dispatch(q, k, v, 24, mask)
                torch.testing.assert_close(
                    actual, sdpa(q, k, v, 24, mask, True), atol=0.012, rtol=0.02
                )
            original.assert_not_called()
            for mask in (hidden, (~hidden).to(q.dtype) * -100.0):
                actual = dispatch(q, k, v, 24, mask)
                torch.testing.assert_close(
                    actual, sdpa(q, k, v, 24, mask, True), rtol=0, atol=0
                )
            self.assertEqual(original.call_count, 2)
        finally:
            _active.reset(token)

    def test_real_w4_shapes(self):
        for rows, k, n, use_bias in (
            (576, 3072, 14336, False),
            (448, 14336, 3072, True),
        ):
            # Known signed W4 weights per column. Separate even/odd contributions
            # exercise nibble order over the real K extent and an exact INT32 oracle.
            x = torch.randint(-127, 128, (rows, k), device="cuda").bfloat16()
            w = torch.full((n, k // 2), 0x87, dtype=torch.uint8, device="cuda")
            scales = torch.ones(n, device="cuda") * 0.125
            inv = torch.ones(k, device="cuda")
            clip = torch.ones(1, device="cuda")
            gains = torch.ones(1, rows, device="cuda")
            step = torch.zeros((), device="cuda", dtype=torch.int32)
            bias = (
                torch.arange(n, device="cuda").remainder(17).bfloat16()
                if use_bias
                else None
            )
            q = torch.empty_like(x, dtype=torch.int8)
            row = torch.empty(rows, device="cuda")
            y = torch.empty(rows, n, device="cuda", dtype=x.dtype)
            self.w4.linear_out(x, w, scales, inv, clip, gains, step, bias, q, row, y)
            torch.testing.assert_close(q, x.to(torch.int8), rtol=0, atol=0)
            codes = x.int()
            acc = 7 * codes[:, ::2].sum(1, dtype=torch.int32) - 8 * codes[:, 1::2].sum(
                1, dtype=torch.int32
            )
            expected = acc[:, None] * scales
            if bias is not None:
                expected += bias
            torch.testing.assert_close(y, expected.bfloat16(), rtol=0, atol=0)

    def test_meta_and_invalid(self):
        for device in ("meta", "cuda"):

            def make(shape, dtype):
                return torch.empty(shape, dtype=dtype, device=device)

            x = make((4, 32), torch.bfloat16)
            args = [
                x,
                make((8, 16), torch.uint8),
                make(8, torch.float32),
                make(32, torch.float32),
                make(4, torch.float32),
                make((4, 4), torch.float32),
                make((), torch.int32),
                None,
                make((4, 32), torch.int8),
                make(4, torch.float32),
                make((4, 8), torch.bfloat16),
            ]
            if device == "meta":
                self.w4.linear_out(*args)
            for index, bad in (
                (5, make((4, 3), torch.float32)),
                (0, x[:, ::2]),
                (9, make(4, torch.int32)),
            ):
                with self.assertRaises(RuntimeError):
                    self.w4.linear_out(*args[:index], bad, *args[index + 1 :])


if __name__ == "__main__":
    unittest.main(verbosity=2)
