"""Time the raw SteerQuant code for each eligible shape and measure DRAM copy bandwidth."""

import json
from measure import capture, out, keep, measure, int_product
import torch
from fastwam_steerquant.kernels.w4a8.ops import pack_signed_int4


def copy_bandwidth():
    x = torch.arange(1 << 26, dtype=torch.float32, device="cuda")
    y = torch.empty_like(x)
    results = measure({"device_copy": lambda: y.copy_(x)})["device_copy"]
    prop = torch.cuda.get_device_properties(0)
    row = dict(
        timing_us=results,
        bytes_read_and_written=x.numel() * x.element_size() * 2,
        device=prop.name,
        SMs=prop.multi_processor_count,
        device_bytes=prop.total_memory,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        sm=torch.cuda.get_device_capability(0),
    )
    (out / "bandwidth.json").write_text(json.dumps(row, indent=2))


def run():
    torch.ops.load_library(str(out / "build/w4raw.so"))
    gemm_out = torch.ops.qi_orin_w4bench.gemm_out
    log = out / "raw_w4.jsonl"
    seen = (
        {json.loads(l)["case"] for l in log.read_text().splitlines()}
        if log.exists()
        else set()
    )
    for file in sorted(capture.glob("linear_*.pt")):
        rows, k, n = map(int, file.stem.split("_")[1:4])
        if k % 32 or n % 8:
            continue
        for m in ([rows, 448] if rows == 576 else [rows]):
            case = f"mm_{m}_{k}_{n}"
            if case in seen:
                continue
            x, w, _ = torch.load(file, weights_only=True)
            x = x.cuda() if m == rows else x.cuda().index_select(0, keep)
            w = w.cuda()
            a_scale = (x.float().abs().amax(1) / 127).clamp_min(1e-10)
            w_scale = (w.float().abs().amax(1) / 7).clamp_min(1e-10)
            a = (x.float() / a_scale[:, None]).round().clamp(-127, 127).char()
            wi = (w.float() / w_scale[:, None]).round().clamp(-7, 7).char()
            packed = pack_signed_int4(wi)
            y = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")

            def gemm():
                gemm_out(a, packed, a_scale, w_scale, y)

            gemm()
            ref = (int_product(a, wi).float() * a_scale[:, None] * w_scale).bfloat16()
            torch.testing.assert_close(y, ref, rtol=0.008, atol=0.00001)
            if m == 448:

                def split():
                    gemm_out(a[:64], packed, a_scale[:64], w_scale, y[:64])
                    gemm_out(a[64:], packed, a_scale[64:], w_scale, y[64:])

                methods = {"w4_gemm": gemm, "w4_gemm_two_parts": split}
            else:
                methods = {"w4_gemm": gemm}
            with log.open("a") as f:
                print(json.dumps(dict(case=case, timings=measure(methods))), file=f)
    copy_bandwidth()


if __name__ == "__main__":
    with torch.inference_mode():
        run()
