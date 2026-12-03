"""Emit long-form latency CSV, reproducible cost model and measured scope."""

import argparse
import csv
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("output", type=Path)
root = p.parse_args().output


def read(name):
    return json.loads((root / name).read_text())


timings = {}
allrows = []
for group in ("linear", "attention", "auxiliary", "raw_w4"):
    for line in (root / (group + ".jsonl")).read_text().splitlines():
        row = json.loads(line)
        key = row["case"]
        for impl, t in row["timings"].items():
            phase = {
                "linear": "linear_or_component",
                "attention": "attention",
                "auxiliary": "auxiliary",
                "raw_w4": "prequantized_gemm",
            }[group]
            allrows.append(
                (group, key, impl, phase, t["p50"], t["p95"], *t["round_p50"])
            )
            # Keep main timing if auxiliary protocol repeats a component.
            timings.setdefault(key, {}).setdefault(impl, t["p50"])
with (root / "timings.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        (
            "suite",
            "shape_M_K_N_or_Q_KV",
            "implementation",
            "stage",
            "p50_us",
            "p95_us",
            "round1_p50_us",
            "round2_p50_us",
            "round3_p50_us",
        )
    )
    w.writerows(allrows)
inventory = read("capture/inventory.json")
# Rated GPU-only Tensor Core ceilings at the 64 GB module's maximum clock.
peak = {
    "bf16": 42.5,
    "w8": 85.0,
    "w4": 85.0,
}  # TFLOP/s or TOP/s, dense operand arithmetic
# W4 is unpacked for INT8 arithmetic; sparse token layouts are dense GEMMs on fewer rows.
empirical = {mode: 0.0 for mode in peak}
for key, t in timings.items():
    if not key.startswith("mm_"):
        continue
    m, k, n = map(int, key.split("_")[1:])
    for mode, impls in [
        ("bf16", ["bf16_gemm"]),
        ("w8", ["qi_gemm", "flash_gemm", "aten_int_mm"]),
        ("w4", ["w4_gemm"]),
    ]:
        for impl in impls:
            if impl in t:
                empirical[mode] = max(empirical[mode], 2 * m * k * n / t[impl] / 1e6)
bw = read("bandwidth.json")
bw_emp = bw["bytes_read_and_written"] / bw["timing_us"]["p50"] / 1000


def estimate(recipe, k48):
    micros = 0
    arithmetic = {mode: 0 for mode in peak}
    traffic = 0
    for step in range(4):
        sparse = k48 and step > 0
        weights = {}
        for group, ncalls in inventory["counts"].items():
            count = ncalls // 4
            assert count * 4 == ncalls
            if group.startswith("attention"):
                q, kv = map(int, group.split("_")[1:])
                if sparse:
                    q = 448 if q == 576 else q
                    kv = 480 if kv == 608 else kv
                t = timings[f"attn_{q}_{kv}"]
                method = "sdpa_native" if recipe == "dense_bf16" else "fa2"
                micros += count * t[method]
                arithmetic["bf16"] += 4 * q * kv * 3072 * count
                continue
            m, k, n = map(int, group.split("_")[1:4])
            video_ffn = m == 576 and {k, n} == {3072, 14336}
            if sparse and m == 576:
                m = 448
            t = timings[f"mm_{m}_{k}_{n}"]
            mode = "bf16"
            choices = ["bf16_linear"]
            if recipe == "w8_fa2" and "qi_linear" in t:
                mode = "w8"
                choices = ["qi_linear", "flash_linear"]
            if recipe == "w4_video_ffn_fa2" and video_ffn:
                mode = "w4"
                choices = ["w4_linear"]
            if recipe == "mixed_ffn_fa2" and video_ffn:
                mode = "w4" if k == 14336 else "w8"
                choices = ["w4_linear"] if mode == "w4" else ["qi_linear"]
            micros += min(t[x] for x in choices) * count
            arithmetic[mode] += 2 * m * k * n * count
            for site in inventory["sites"][group]:
                weights[site] = k * n * {"bf16": 2, "w8": 1, "w4": 0.5}[mode]
        # Give the model a generous 16 MiB of on-chip cross-step weight reuse.
        traffic += max(0, sum(weights.values()) - 16 * 1024**2)

    def bound(rates, bandwidth):
        compute = sum(arithmetic[g] / (rates[g] * 1e12) for g in rates)
        return max(compute, traffic / (bandwidth * 1e9))

    return dict(
        covered_p50_sum_s=micros / 1e6,
        ideal_hardware_floor_s=bound(peak, 204.8),
        measured_peak_model_s=bound(empirical, bw_emp),
        linear_weight_read_bytes=traffic,
        math_ops=arithmetic,
    )


results = {
    f"{recipe}_{'1dense3k48' if sparse else '4dense'}": estimate(recipe, sparse)
    for sparse in (False, True)
    for recipe in (
        "dense_bf16",
        "bf16_fa2",
        "w8_fa2",
        "w4_video_ffn_fa2",
        "mixed_ffn_fa2",
    )
}
(root / "budget.json").write_text(
    json.dumps(
        dict(peak=peak, empirical=empirical, bw_emp_GBs=bw_emp, results=results),
        indent=2,
    )
)
for key, v in results.items():
    print(
        key,
        *[
            round(v[k], 4)
            for k in (
                "ideal_hardware_floor_s",
                "measured_peak_model_s",
                "covered_p50_sum_s",
            )
        ],
    )
