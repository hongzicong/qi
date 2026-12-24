from __future__ import annotations

import os
from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).resolve().parent


def _project_metadata() -> dict[str, object]:
    return {
        "name": "qi",
        "version": "0.1.0",
        "package_dir": {"": "src"},
        "packages": find_packages("src"),
    }


def _truthy(value: str | None) -> bool:
    return value is not None and value.lower() in {"1", "true", "on", "yes"}


def _is_orin() -> bool:
    compatible = Path("/proc/device-tree/compatible")
    return compatible.is_file() and b"nvidia,tegra234" in compatible.read_bytes()


def _build_int8_extension():
    build_mode = os.environ.get("QI_BUILD_INT8_W8A8", "auto").lower()
    if build_mode in {"0", "false", "off", "no"}:
        return [], {}

    cutlass_env = os.environ.get("QI_CUTLASS_DIR")
    cutlass_dir = Path(cutlass_env).resolve() if cutlass_env else (ROOT / "third_party" / "cutlass").resolve()
    cutlass_include = cutlass_dir / "include"
    cutlass_tools = cutlass_dir / "tools" / "util" / "include"
    missing_cutlass = not (cutlass_include / "cutlass" / "cutlass.h").exists()
    if missing_cutlass:
        message = (
            f"CUTLASS headers were not found at {cutlass_include}. "
            "Clone CUTLASS v4.4.2 to third_party/cutlass or set QI_CUTLASS_DIR."
        )
        if build_mode in {"1", "true", "on", "yes"}:
            raise RuntimeError(message)
        print(f"warning: skipping qi INT8 W8A8 CUDA extension: {message}")
        return [], {}

    try:
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension
    except Exception as exc:
        if build_mode in {"1", "true", "on", "yes"}:
            raise
        print(f"warning: skipping qi INT8 W8A8 CUDA extension: could not import torch CUDA extension support: {exc}")
        return [], {}

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.7;8.9;9.0")

    src_dir = ROOT / "src" / "qi" / "quantization" / "csrc" / "int8_w8a8"
    sources = [
        src_dir / "bindings.cpp",
        src_dir / "quantize_int8.cu",
        src_dir / "cutlass_int8_rowwise.cu",
        src_dir / "cutlass_int8_rowwise_t64x128.cu",
        src_dir / "cutlass_int8_rowwise_t64x256.cu",
        src_dir / "cutlass_int8_rowwise_t32x128.cu",
        src_dir / "cutlass_int8_rowwise_t128x64.cu",
    ]
    try:
        ext = CUDAExtension(
            name="qi.quantization._int8_w8a8_ops",
            sources=[path.relative_to(ROOT).as_posix() for path in sources],
            include_dirs=[str(src_dir), str(cutlass_include), str(cutlass_tools)],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "--use_fast_math",
                    "--expt-relaxed-constexpr",
                    "-std=c++17",
                ],
            },
        )
    except Exception as exc:
        if _truthy(build_mode):
            raise
        print(f"warning: skipping qi INT8 W8A8 CUDA extension: {exc}")
        return [], {}

    return [ext], {"build_ext": BuildExtension}


def _build_orin_extension():
    mode = os.environ.get("QI_BUILD_ORIN_OPS", "auto").lower()
    if not (_truthy(mode) or (mode == "auto" and _is_orin())):
        return [], {}
    try:
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME
    except ImportError:
        if _truthy(mode):
            raise
        return [], {}
    if CUDA_HOME is None and not _truthy(mode):
        return [], {}

    kernels = Path("src/qi/kernels")
    vendor = kernels / "third_party/flashrt/csrc"
    fa = vendor / "attention/flash_attn_2_src"
    inst = fa / "flash_attn"
    sources = [
        kernels / "csrc/orin.cpp", vendor / "kernels/quantize.cu",
        vendor / "attention/fa2_wrapper.cu", inst / "flash_fwd_hdim128_bf16_sm80.cu",
        inst / "flash_fwd_split_hdim128_bf16_sm80.cu",
    ]
    extension = CUDAExtension(
        name="qi.kernels._orin_ops",
        sources=[str(path) for path in sources],
        include_dirs=[str(ROOT / path) for path in (vendor, inst, fa / "cutlass/include")],
        extra_compile_args={
            "cxx": ["-O2", "-g0", "-std=c++17"],
            "nvcc": ["-O3", "-std=c++17", "-gencode=arch=compute_87,code=sm_87",
                     "--expt-relaxed-constexpr", "--expt-extended-lambda",
                     "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__",
                     "-DFA2_HAS_HDIM_128", "-DFA2_HAS_BF16", "-DFLASH_NAMESPACE=qi_fa2",
                     "-DFLASHATTENTION_DISABLE_DROPOUT", "-DFLASHATTENTION_DISABLE_ALIBI",
                     "-DFLASHATTENTION_DISABLE_SOFTCAP", "-DFLASHATTENTION_DISABLE_LOCAL",
                     "-DFLASHATTENTION_DISABLE_UNEVEN_K"],
        },
    )
    return [extension], {"build_ext": BuildExtension}


def _build_steerquant():
    mode = os.environ.get("QI_BUILD_STEERQUANT", "auto").lower()
    if not (_truthy(mode) or (mode == "auto" and _is_orin())):
        return [], {}
    include = Path(os.environ.get("QI_CUTLASS_DIR", ROOT / "third_party/cutlass")).resolve() / "include"
    if not (include / "cutlass/cutlass.h").is_file():
        if _truthy(mode):
            raise RuntimeError("QI_BUILD_STEERQUANT requires QI_CUTLASS_DIR")
        return [], {}
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension
    return [CUDAExtension("qi.kernels._steer_ops", ["src/qi/kernels/csrc/steer.cu", "src/qi/kernels/csrc/wan_ops.cu",
                                                    "src/qi/kernels/csrc/spacedreamer.cu"],
                          include_dirs=[str(include)],
                          extra_compile_args={"nvcc": ["-O3", "-std=c++17", "--expt-relaxed-constexpr",
                                                       "--expt-extended-lambda", "-gencode=arch=compute_87,code=sm_87"]})], {"build_ext": BuildExtension}


ext_modules, cmdclass = _build_int8_extension()
orin_modules, orin_commands = _build_orin_extension()
ext_modules.extend(orin_modules)
cmdclass.update(orin_commands)

steer_modules, steer_commands = _build_steerquant()
ext_modules.extend(steer_modules)
cmdclass.update(steer_commands)

setup(**_project_metadata(), ext_modules=ext_modules, cmdclass=cmdclass)
