"""Four-step SpaceDreamer checkpoint adapter for reference and native Orin W4A8/W8A8."""

from pathlib import Path

import torch
from torch import nn

from qi.kernels.orin import load_w4a8_ops, load_w8a8_ops


class SteerQuantLinear(nn.Module):
    """Inference-only, batch-one Linear with persistent CUDA Graph buffers."""

    step_dependent = True

    def __init__(self, source, entry, counts, device_step, bits=4, keep=64):
        super().__init__()
        from fastwam_steerquant.kernels.w4a8.ops import pack_signed_int4

        device = source.weight.device
        rows = sum(counts)
        self.ops = load_w4a8_ops() if bits == 4 else load_w8a8_ops()
        self.register_buffer("step", device_step, persistent=False)
        weight = pack_signed_int4(entry.qweight) if bits == 4 else entry.qweight.contiguous()
        self.register_buffer("packed", weight.to(device))
        self.register_buffer(
            "scales", entry.weight_scales.reshape(-1).float().to(device)
        )
        self.register_buffer(
            "inverse", entry.input_scale.float().reciprocal().to(device)
        )
        self.register_buffer("clips", (entry.clipping_ranges.float() / 127).to(device))
        gains = entry.gamma_gains.float().repeat_interleave(torch.tensor(counts), dim=1)
        self.register_buffer("gains", gains.contiguous().to(device))
        self.compact_rows = 0
        if keep < 64 and tuple(counts) == (64,) * 9:
            # Frame zero is protected. Sorted selections keep each later frame contiguous.
            compact_counts = torch.tensor([64] + [keep] * 8)
            compact = entry.gamma_gains.float().repeat_interleave(compact_counts, dim=1)
            self.register_buffer("compact_gains", compact.contiguous().to(device))
            self.compact_rows = 64 + 8 * keep
        self.register_buffer(
            "bias", None if source.bias is None else source.bias.detach()
        )
        for name, shape, dtype in (
            ("q", (rows, source.in_features), torch.int8),
            ("row", (rows,), torch.float32),
            ("out", (rows, source.out_features), torch.bfloat16),
        ):
            self.register_buffer(
                name, torch.empty(shape, device=device, dtype=dtype), persistent=False
            )

    def _layout(self, x):
        rows = x.shape[1] if x.ndim == 3 else 0
        if x.ndim != 3 or x.shape[0] != 1 or x.shape[2] != self.q.shape[1] or not rows or rows not in (self.q.size(0), self.compact_rows):
            raise ValueError(f"Unexpected token layout {tuple(x.shape)}")
        return rows, self.gains if rows == self.q.size(0) else self.compact_gains

    def from_adaln(self, x, scale, shift, eps):
        rows, gains = self._layout(x)
        q, row, out = self.q[:rows], self.row[:rows], self.out[:rows]
        torch.ops.qi_wan.adaln_quant_out(
            x[0], scale[0], shift[0], eps, self.inverse, self.clips, gains, self.step, q, row
        )
        self.ops.gemm_128_out(q, self.packed, self.scales, row, self.bias, out)
        return out.unsqueeze(0)

    def forward(self, x, *, gate=None, residual=None):
        rows, gains = self._layout(x)
        if (gate is None) != (residual is None):
            raise ValueError("Gated projection requires both gate and residual")
        if gate is None:
            linear = self.ops.linear_128_out if rows in (448, 576) else self.ops.linear_out
            extra = ()
        else:
            linear = self.ops.gated_128_out
            extra = (gate[0], residual[0])
        linear(
            x[0].contiguous(),
            self.packed,
            self.scales,
            self.inverse,
            self.clips,
            gains,
            self.step,
            self.bias,
            *extra,
            self.q[:rows],
            self.row[:rows],
            self.out[:rows],
        )
        return self.out[:rows].unsqueeze(0)


def install(policy, checkpoint, backend, weights_sha, *, bits=4, keep=64):
    from fastwam_steerquant.checkpoint import QuantizedSite
    from fastwam_steerquant.runtime import WAMQuantLinear
    from fastwam_steerquant.state import DenoiseCallState
    from fastwam_steerquant.streams import FastWAMStreamConfig, resolve_stream_layout
    from fastwam_steerquant.topology import (
        enumerate_fastwamjoint_linears,
        resolve_site_parent,
    )

    if bits not in (4, 8):
        raise ValueError("SteerQuant requires a four or eight bit weight profile")
    payload = torch.load(Path(checkpoint), weights_only=True, map_location="cpu")
    if (
        payload.get("weights_sha256") != weights_sha
        or payload.get("format") != f"jimmy_spacedreamer_w{bits}a8_v1"
    ):
        raise ValueError(f"W{bits}A8 checkpoint belongs to another base model or format")
    if (
        payload.get("steps") != 4
        or payload.get("task") != policy.task_dir.name
    ):
        raise ValueError("Expected four denoising steps for the selected task")
    if backend not in ("steerquant_native", "steerquant_reference"):
        raise ValueError("Unknown SteerQuant backend")
    sites = {s.module_name: s for s in enumerate_fastwamjoint_linears(policy.model)}
    state = DenoiseCallState(4)
    step = torch.zeros((), dtype=torch.int32, device=policy.device)
    entries = [QuantizedSite(**row) for row in payload["sites"]]
    if not entries or len({e.module_name for e in entries}) != len(entries):
        raise ValueError("Expected distinct calibrated sites")
    for entry in entries:
        entry.validate(4)
        site = sites[entry.module_name]
        cfg = FastWAMStreamConfig(
            video_latent_frames=9,
            action_chunks=8,
            split_context=site.expert == "action",
        )
        rows = (
            (128 if site.expert == "video" else 129)
            if site.stream_kind == "context"
            else (576 if site.expert == "video" else 32)
        )
        layout = resolve_stream_layout(site, rows, cfg)
        if (
            entry.rotation != "none"
            or entry.site_index != site.index
            or entry.expert != site.expert
            or entry.operation != site.operation
            or tuple(entry.stream_names) != layout.names
            or entry.qweight.shape != site.module.weight.shape
            or (bits == 4 and (entry.qweight.min() < -8 or entry.qweight.max() > 7))
        ):
            raise ValueError(f"Incompatible checkpoint at {entry.module_name}")
        if backend == "steerquant_native":
            module = SteerQuantLinear(site.module, entry, layout.token_counts, step, bits, keep)
        else:
            module = WAMQuantLinear(
                site.module,
                entry,
                state=state,
                stream_config=cfg,
                weight_bits=bits,
                activation_bits=8,
                backend="reference",
            ).to(policy.device)
        parent, name = resolve_site_parent(policy.model, entry.module_name)
        setattr(parent, name, module.eval())
    return state, step
