import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))  # so tests can `import reference`, `import numpy_port`

try:
    import torch

    HAS_CUDA = torch.cuda.is_available()
except ImportError:  # numpy-port tests still run without torch
    HAS_CUDA = False

requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="needs an NVIDIA GPU and the built extension")


@pytest.fixture(scope="session")
def fk():
    if not HAS_CUDA:
        pytest.skip("needs an NVIDIA GPU and the built extension")
    import fused_kernels

    return fused_kernels
