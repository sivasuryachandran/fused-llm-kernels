"""Run one kernel once on realistic inputs, for Nsight Compute / compute-sanitizer.

    ncu --set full -k regex:flash_attn_fwd_v2 -c 1 -o results/attn_v2 python bench/profile_one.py --kernel attention --version 2 --N 2048
"""
import argparse

import torch
import torch.nn.functional as F

import fused_kernels as fk

ap = argparse.ArgumentParser()
ap.add_argument("--kernel", required=True,
                choices=["rmsnorm", "add_rmsnorm", "softmax", "softmax3", "attention", "torch_rmsnorm", "torch_softmax",
                         "torch_sdpa", "unfused_cublas", "softmax_1exp", "attention_variant", "softmax_variant"])
ap.add_argument("--version", type=int, default=3, help="attention version 1/2/3")
ap.add_argument("--rows", type=int, default=4096)
ap.add_argument("--H", type=int, default=2048, help="hidden size (norm) or columns (softmax)")
ap.add_argument("--BH", type=int, default=32)
ap.add_argument("--N", type=int, default=2048)
ap.add_argument("--D", type=int, default=64)
ap.add_argument("--non-causal", action="store_true")
ap.add_argument("--bc", type=int, default=32, help="tile size for --kernel attention_variant")
ap.add_argument("--fastexp", action="store_true", help="attention_variant: v2 with __expf")
ap.add_argument("--acc", default="serial", choices=["serial", "kahan", "pairwise", "fp64"],
                help="softmax_variant: per-thread sum (accuracy study)")
a = ap.parse_args()
causal = not a.non_causal
torch.backends.cuda.matmul.allow_tf32 = False

if a.kernel in ("rmsnorm", "add_rmsnorm", "torch_rmsnorm"):
    x = torch.randn(a.rows, a.H, device="cuda")
    r = torch.randn(a.rows, a.H, device="cuda")
    w = torch.rand(a.H, device="cuda")
    if a.kernel == "rmsnorm":
        fk.rmsnorm(x, w)
    elif a.kernel == "add_rmsnorm":
        fk.add_rmsnorm(x, r, w)
    else:
        F.rms_norm(x + r, (a.H,), w, 1e-6)
elif a.kernel == "softmax_variant":
    x = torch.randn(a.rows, a.H, device="cuda")
    x[0, 3] = float("-inf")  # exercise the -inf skip
    fk.softmax_variant(x, a.acc)
elif a.kernel in ("softmax", "softmax3", "torch_softmax", "softmax_1exp"):
    x = torch.randn(a.rows, a.H, device="cuda")
    {"softmax": fk.softmax, "softmax3": fk.softmax3, "softmax_1exp": fk.softmax_1exp,
     "torch_softmax": lambda t: torch.softmax(t, -1)}[a.kernel](x)
else:
    q, k, v = (torch.randn(a.BH, a.N, a.D, device="cuda") for _ in range(3))
    if a.kernel == "attention":
        fk.attention_version(q, k, v, causal, a.version)
    elif a.kernel == "attention_variant":
        fk.attention_variant(q, k, v, causal, a.version, a.bc, a.fastexp)
    elif a.kernel == "torch_sdpa":
        F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    else:
        s = (q @ k.transpose(-1, -2)) / a.D ** 0.5
        if causal:
            s = s.masked_fill(torch.ones(a.N, a.N, dtype=torch.bool, device="cuda").triu(1), float("-inf"))
        torch.softmax(s, -1) @ v
torch.cuda.synchronize()
