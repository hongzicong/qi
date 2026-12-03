"""Build the pinned SM87 microbench libraries with nvcc inside the Orin image."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import shutil

FLASH_REV = "33be2af632383e38bd93825a0a82f1a20096238b"
root = Path(os.environ["FLASHRT_ROOT"])
cutlass = Path(os.environ["CUTLASS_PATH"])
src = Path(__file__).resolve().parents[2] / "src/qi/quantization/csrc/int8_w8a8"
out = Path(os.environ["BUILD_DIR"])
out.mkdir(exist_ok=True, parents=True)
revision = subprocess.check_output(
    ["git", "-c", f"safe.directory={root}", "-C", str(root), "rev-parse", "HEAD"],
    text=True,
).strip()
if revision != FLASH_REV:
    raise RuntimeError(f"Expected FlashRT {FLASH_REV}, got {revision}")
for name in ("LICENSE", "NOTICE"):
    shutil.copyfile(root / name, out / ("FlashRT-" + name))
fa = root / "csrc/attention/flash_attn_2_src"
flags = [
    "nvcc",
    "-std=c++17",
    "-O3",
    "-arch=sm_87",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "-Xcompiler=-fPIC",
]


def build(job):
    name, source, options = job
    obj = out / (name + ".o")
    if not obj.exists() or obj.stat().st_mtime < source.stat().st_mtime:
        with (out / (name + ".log")).open("w") as log:
            subprocess.run(
                flags + options + ["-c", str(source), "-o", str(obj)],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    return obj


def write_if_changed(file, content):
    if not file.exists() or file.read_text() != content:
        file.write_text(content)


qsrc = (root / "csrc/kernels/quantize.cu").read_text()


def section(start, end):
    return qsrc[qsrc.index(start) : qsrc.index(end, qsrc.index(start))]


quant = out / "quant.cu"
write_if_changed(
    quant,
    "#include <cuda_bf16.h>\n#include <cuda_runtime.h>\n#include <cstdint>\n"
    + section("__global__ void quantize_int8_rowwise_kernel(", "// ── Static per-row")
    + section(
        "__global__ void dequant_int32_to_bf16_kernel(", "// ── Fused norm/activation"
    )
    + '\nextern "C" void flash_quant(const __nv_bfloat16*x,int8_t*q,float*s,int m,int k,cudaStream_t t){quantize_int8_rowwise(x,q,s,m,k,t);}\n'
    + 'extern "C" void flash_dequant(const int32_t*x,__nv_bfloat16*y,const float*a,const float*w,int n,cudaStream_t t){dequant_int32_to_bf16(x,y,a,w,n,t);}\n',
)
qwrap = out / "qi_quant.cu"
write_if_changed(
    qwrap,
    '#include "quantize_int8.cu"\nextern "C" void qi_quant(const __nv_bfloat16*x,int8_t*q,float*s,int m,int k,cudaStream_t t){qi_quantize_int8_rowwise(x,q,s,m,k,t);}\n',
)
gemm_flags = [
    "-I" + str(cutlass / "include"),
    "-I" + str(cutlass / "tools/util/include"),
]
fa_flags = [
    "-I" + str(root / "csrc"),
    "-I" + str(fa),
    "-I" + str(fa / "cutlass/include"),
    "-I" + str(fa / "flash_attn"),
    "-DFA2_HAS_HDIM_128",
    "-DFA2_HAS_BF16",
    "-DFLASH_NAMESPACE=fa2_vendor",
    "-DFLASHATTENTION_DISABLE_DROPOUT",
    "-DFLASHATTENTION_DISABLE_ALIBI",
    "-DFLASHATTENTION_DISABLE_SOFTCAP",
    "-DFLASHATTENTION_DISABLE_LOCAL",
    "-DFLASHATTENTION_DISABLE_UNEVEN_K",
    "--use_fast_math",
]
jobs = [("quant", quant, []), ("qi_quant", qwrap, ["-I" + str(src)])]
jobs += [(p.stem, p, gemm_flags) for p in sorted(src.glob("cutlass*.cu"))]
jobs += [
    (p.stem, p, gemm_flags)
    for p in (
        root / "csrc/gemm" / f
        for f in [
            "cutlass_sm80_int8_rowwise.cu",
            "cutlass_sm80_int8_rowwise_t64x128.cu",
        ]
    )
]
jobs += [
    (p.stem, p, fa_flags)
    for p in [
        root / "csrc/attention/fa2_wrapper.cu",
        fa / "flash_attn/flash_fwd_hdim128_bf16_sm80.cu",
        fa / "flash_attn/flash_fwd_split_hdim128_bf16_sm80.cu",
    ]
]
if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        objects = list(pool.map(build, jobs))
    subprocess.run(
        [
            "nvcc",
            "-shared",
            "-Xlinker=--no-undefined",
            *map(str, objects),
            "-o",
            str(out / "kernels.so"),
        ],
        check=True,
    )
