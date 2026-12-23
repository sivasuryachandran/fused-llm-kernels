"""Step 2 of the performance model: measure every case in results/predictions.csv, warm and cold L2.

    python bench/measure_for_model.py          # writes results/measured_for_model.csv

Same timing as bench.py (time_ms: CUDA events around one call, warmup 10, median of 100 runs, 30 for
attention) and the same cold mode (bench.py --cold: a 256 MB write flush before every timed run, outside the
timed region). The read-flush column is the cross-check described in bench.py.
"""
import csv
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fused_kernels as fk  # noqa: E402
from bench import flush_check, time_ms  # noqa: E402


def make_case(kernel, impl, size):
    if kernel in ("add_rmsnorm", "softmax"):
        rows, H = map(int, size.split("x"))
        x = torch.randn(rows, H, device="cuda")
        if kernel == "softmax":
            return lambda: fk.softmax(x), 100
        r, w = torch.randn(rows, H, device="cuda"), torch.rand(H, device="cuda") + 0.5
        if impl == "ours_fused":
            return lambda: fk.add_rmsnorm(x, r, w, 1e-6), 100
        return lambda: F.rms_norm(x + r, (H,), w, 1e-6), 100
    f = size.split()
    BH, N, D = int(f[1][2:]), int(f[2][1:]), int(f[3][1:])
    q, k, v = (torch.randn(BH, N, D, device="cuda") for _ in range(3))
    return lambda: fk.attention_version(q, k, v, True, 2), 30


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    ok, _ = flush_check()
    if not ok:
        raise SystemExit("L2 flush check failed: cold numbers would be meaningless")
    preds = list(csv.DictReader(open("results/predictions.csv")))
    out = []
    for p in preds:
        fn, reps = make_case(p["kernel"], p["impl"], p["size"])
        t = {m: time_ms(fn, reps=reps, flush=m) for m in (None, "write", "read")}
        out.append(dict(kernel=p["kernel"], impl=p["impl"], size=p["size"], warm_us=round(t[None] * 1e3, 2),
                        cold_us=round(t["write"] * 1e3, 2), cold_readflush_us=round(t["read"] * 1e3, 2), reps=reps,
                        gpu=torch.cuda.get_device_name(), torch=torch.__version__))
        print(f"{p['kernel']:12s} {p['impl']:14s} {p['size']:36s} warm {out[-1]['warm_us']:9.1f} us  "
              f"cold {out[-1]['cold_us']:9.1f} us  (read flush {out[-1]['cold_readflush_us']:9.1f})  "
              f"predicted {float(p['predicted_us']):9.1f} us")
        del fn
        torch.cuda.empty_cache()
    with open("results/measured_for_model.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print("wrote results/measured_for_model.csv")


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    main()
