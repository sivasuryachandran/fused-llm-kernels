"""Target for F1 (bench/followup2.py): run one add + RMSNorm op once, cold, inside a profiler range.

    ncu --profile-from-start off --cache-control none --replay-mode application ... python bench/ncu_cold_target.py --op torch

Order: make x, r, w; write a 256 MB junk buffer so L2 holds none of our data; then start the profiler range,
run the op, stop. Nsight sees only the op's kernels. With --cache-control none, L2 reuse *between* the op's
kernels is kept, which is what G4 (default --cache-control all, a flush before every kernel) could not see.
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fused_kernels as fk  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--op", choices=["torch", "fused"], required=True)
ap.add_argument("--rows", type=int, default=4096)
ap.add_argument("--H", type=int, default=2048)
a = ap.parse_args()

torch.manual_seed(0)
x = torch.randn(a.rows, a.H, device="cuda")
r = torch.randn(a.rows, a.H, device="cuda")
w = torch.rand(a.H, device="cuda") + 0.5
junk = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
junk.fill_(1)  # write flush: evicts x and r from the 72 MB L2
torch.cuda.synchronize()

torch.cuda.profiler.start()
if a.op == "torch":
    F.rms_norm(x + r, (a.H,), w, 1e-6)
else:
    fk.add_rmsnorm(x, r, w, 1e-6)
torch.cuda.synchronize()
torch.cuda.profiler.stop()
