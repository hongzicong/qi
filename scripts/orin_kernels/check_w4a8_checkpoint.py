"""Compare the existing CUTLASS provider and Qi with real captured input and calibration."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import torch
from qi.kernels.orin import load_w4a8_ops
from fastwam_steerquant.kernels.w4a8.ops import (
    pack_signed_int4,
    symmetric_scheduled_stream_linear,
)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "capture", "report"):
        p.add_argument(key, type=Path)
    p.add_argument("--legacy-output",type=Path)
    a = p.parse_args()
    if a.legacy_output is None:
        tmp=tempfile.TemporaryDirectory()
        snapshot=Path(tmp.name)/"legacy.pt"
        subprocess.run([sys.executable,__file__,*sys.argv[1:],"--legacy-output",str(snapshot)],check=True)
        legacy=torch.load(snapshot,weights_only=True)

    entry = torch.load(a.checkpoint, map_location="cpu", weights_only=True)["sites"][0]
    x, _, bias = torch.load(a.capture, map_location="cpu", weights_only=True)
    x, bias = x.cuda(), bias.cuda()
    assert entry["module_name"] == "video_expert.blocks.0.ffn.2" and x.shape == (
        576,
        14336,
    )
    packed = pack_signed_int4(entry["qweight"]).cuda()
    scales = entry["weight_scales"].float().view(-1).cuda()
    inv = entry["input_scale"].float().reciprocal().cuda()
    clips = (entry["clipping_ranges"].float() / 127).cuda()
    gains = entry["gamma_gains"].float().cuda()
    expanded = gains.repeat_interleave(64, dim=1).contiguous()
    codes = torch.empty_like(x, dtype=torch.int8)
    row = torch.empty(len(x), device="cuda")
    y = torch.empty(len(x), len(scales), device="cuda", dtype=x.dtype)
    rows = []
    for step in range(4):
        if a.legacy_output:
            rows.append(symmetric_scheduled_stream_linear(x,packed,scales,bias,inv,clips,gains,[64]*9,step).cpu())
            continue
        old=legacy[step].cuda()
        load_w4a8_ops().linear_out(
            x,
            packed,
            scales,
            inv,
            clips,
            expanded,
            torch.tensor(step, dtype=torch.int32, device="cuda"),
            bias,
            codes,
            row,
            y,
        )
        d = (y.float() - old.float()).abs()
        rows.append(
            dict(
                step=step,
                total=d.numel(),
                different=int(d.count_nonzero()),
                max_abs=float(d.max()),
            )
        )
    if a.legacy_output:
        torch.save(rows,a.legacy_output)
        sys.exit(0)
    a.report.write_text(json.dumps(rows, indent=2) + "\n")
