import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# Set TORCH_CUDA_ARCH_LIST (e.g. "7.5" for T4, "8.0" for A100, "8.6" for A10, "8.9" for L4) to build
# only for your GPU; otherwise PyTorch builds for the visible GPU.
nvcc_flags = ["-O3", "-lineinfo"]  # -lineinfo lets Nsight Compute map stalls to source; no fast-math (accuracy)
if os.environ.get("FK_PTXAS_VERBOSE"):
    nvcc_flags += ["-Xptxas", "-v"]  # print registers / shared memory / spills per kernel

setup(
    name="fused_kernels",
    version="0.1.0",
    packages=["fused_kernels"],
    ext_modules=[
        CUDAExtension(
            name="fused_kernels._C",
            sources=["csrc/bindings.cpp", "csrc/rmsnorm.cu", "csrc/softmax.cu", "csrc/attention.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": nvcc_flags},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
