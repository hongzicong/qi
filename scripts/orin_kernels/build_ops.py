"""Link PyTorch custom ops to the slim FA2 / GEMM library."""

import os
from pathlib import Path
import subprocess
import torch
from torch.utils.cpp_extension import include_paths, library_paths

out = Path(os.environ["BUILD_DIR"])
src = Path(__file__).with_name("ops.cpp")
libs = library_paths(cuda=True)
subprocess.run(
    [
        "g++",
        "-O2",
        "-fPIC",
        "-shared",
        "-std=c++17",
        str(src),
        *["-I" + p for p in include_paths(cuda=True)],
        "-I" + os.environ["FLASHRT_ROOT"] + "/csrc",
        "-D_GLIBCXX_USE_CXX11_ABI=" + str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
        *["-L" + p for p in libs],
        "-L" + str(out),
        "-l:kernels.so",
        "-ltorch_cpu",
        "-ltorch_cuda",
        "-lc10_cuda",
        "-lc10",
        "-lcudart",
        "-Wl,-rpath,$ORIGIN",
        "-o",
        str(out / "ops.next.so"),
    ],
    check=True,
)

(out / "ops.next.so").replace(out / "ops.so")
