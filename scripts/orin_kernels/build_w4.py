"""Rebuild a measurement-only raw entry using the original provider's source and tile selection."""

from pathlib import Path
import os
import sysconfig
import subprocess
import torch
from torch.utils.cpp_extension import include_paths, library_paths

src = Path(__file__).with_name("w4_raw.cu")
csrc = "/opt/steerquant/real_robot/src/fastwam_steerquant/kernels/w4a8/csrc"
cmd = [
    "nvcc",
    "-std=c++17",
    "-O3",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "-arch=sm_87",
    "-Xcompiler=-fPIC",
    "-shared",
    "-D_GLIBCXX_USE_CXX11_ABI=" + str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
    "-I" + csrc,
    "-I" + os.environ["CUTLASS_PATH"] + "/include",
    "-I" + sysconfig.get_path("include"),
    *["-I" + p for p in include_paths(cuda=True)],
    str(src),
    *["-L" + p for p in library_paths(cuda=True)],
    "-lc10",
    "-lc10_cuda",
    "-ltorch_cpu",
    "-ltorch_cuda",
    "-ltorch_python",
    "-o",
    os.environ["BUILD_DIR"] + "/w4raw.so",
]
with open(os.environ["BUILD_DIR"] + "/w4raw.log", "w") as f:
    subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
