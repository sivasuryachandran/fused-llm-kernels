"""Does the L2 flush evict our data, and does it leave write-back work behind? (used by the cold-mode check)

    ncu --cache-control none --metrics dram__bytes_read.sum,dram__bytes_write.sum -k regex:rmsnorm_vec4 \
        --launch-skip 5 -c 1 python bench/flush_probe.py --flush write

Runs add+RMSNorm at 1024x2048 (32 MB of traffic, fits in the 72 MB L2) five times to warm the cache, then
applies the flush (none / write / read) and runs it once more: that sixth launch is the one profiled.
With --cache-control none, ncu leaves the cache as the flush left it.
  dram read  ~ 0 MB      -> our inputs were still in L2 (flush didn't evict them)
  dram read  ~ 16.8 MB   -> inputs came from DRAM (evicted)
  dram write >> 0        -> this kernel paid for writing back someone else's dirty lines (or its own outputs)
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fused_kernels as fk  # noqa: E402
from bench import l2_flush  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--flush", choices=["none", "write", "read"], required=True)
a = ap.parse_args()
x, r, w = torch.randn(1024, 2048, device="cuda"), torch.randn(1024, 2048, device="cuda"), torch.rand(2048, device="cuda")
for _ in range(5):
    fk.add_rmsnorm(x, r, w, 1e-6)
if a.flush != "none":
    l2_flush(a.flush)
fk.add_rmsnorm(x, r, w, 1e-6)
torch.cuda.synchronize()
