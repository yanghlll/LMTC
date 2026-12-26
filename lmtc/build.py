import os
import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

SOURCE = Path(__file__).parent / "csrc" / "lmtc.cu"


def load_kernel(repeat, heads):
    arch = os.environ.get("LMTC_ARCH") or "{}.{}".format(*torch.cuda.get_device_capability())
    os.environ["TORCH_CUDA_ARCH_LIST"] = arch
    os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]
    name = f"lmtc_r{repeat}h{heads}_sm{arch.replace('.', '')}"
    build = Path(os.environ.get("LMTC_BUILD_DIR", Path.home() / ".cache" / "lmtc")) / name
    build.mkdir(parents=True, exist_ok=True)
    shape = [f"-DLMTC_R={repeat}", f"-DLMTC_KVS={heads.bit_length() - 1}"]
    return load(name=name, sources=[str(SOURCE)], build_directory=str(build), extra_cflags=["-O3", "-std=c++17"],
                extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++17", *shape])
