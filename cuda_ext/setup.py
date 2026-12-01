"""
Build with:  python cuda_ext/setup.py install
(run from the project root; requires a CUDA toolkit + NVCC matching your
 installed PyTorch's CUDA version)

The sources live next to this file, so the paths below are resolved relative
to this script's directory rather than the caller's working directory.
"""

import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

_HERE = os.path.dirname(os.path.abspath(__file__))

setup(
    name="fused_attention_cuda",
    ext_modules=[
        CUDAExtension(
            name="fused_attention_cuda",
            sources=[
                os.path.join(_HERE, "fused_attention_kernel.cu"),
                os.path.join(_HERE, "prefill_kernel.cu"),
                os.path.join(_HERE, "binding.cpp"),
            ],
            extra_compile_args={
                "cxx": ["/O2" if os.name == "nt" else "-O3"],
                "nvcc": ["-O3"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
