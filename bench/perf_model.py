"""Roofline performance model: predict every kernel's time from the code, BEFORE measuring it.

    python bench/perf_model.py                    # reads results/machine_numbers.json, writes results/predictions.csv

predicted time (per kernel launch) = max(DRAM bytes / BW_measured, FLOPs / peak_fp32) + t_launch
A path of several launches (the unfused PyTorch RMSNorm) is the sum over its launches.

Machine numbers come from bench/machine_numbers.py on the GPU being predicted. Peak compute is the RTX 4090's
spec fp32 number (82.6 TFLOP/s: 16,384 CUDA cores x 2 FLOP per FMA x 2.52 GHz boost). No kernel modelled here uses
tensor cores: ours are scalar fp32 FMAs, PyTorch's add / RMSNorm are elementwise fp32, and TF32 is off, so the
tensor-core peak never applies. exp counts as 1 FLOP (it runs on the special-function unit, not the FMA pipe).

Byte counts below are written from the code in csrc/ (line references in the comments). They are DRAM bytes:
a re-read of data that a block itself loaded or wrote moments earlier is counted as a cache hit, and listed
separately so Nsight's dram__bytes can confirm or refute that assumption.
"""
import csv
import json
import os

H = 2048                                   # TinyLlama hidden size (the shape used in every bench table)
TOKENS = [1024, 2048, 4096, 8192, 16384]
ATTN = [("qwen2.5-0.5b", 14), ("tinyllama-1.1b", 32)]  # (model, batch*heads) as in bench.py, D = 64, causal
ATTN_N = [128, 512, 1024, 2048, 4096]
D = 64
F = 4                                      # bytes per fp32


def rmsnorm_fused(n_tok):
    n = n_tok * H
    reads = {"x (pass 1)": F * n, "residual (pass 1)": F * n, "weight (once from DRAM, then cached)": F * H}
    writes = {"residual = x + residual (pass 1)": F * n, "y (pass 2)": F * n}
    cached = {"residual re-read in pass 2 (this block's own 8 KB row, just written)": F * n}
    # rmsnorm.cu: pass 1 per element: add, mul, add (sum of squares) = 3; pass 2: h * inv * g = 2
    flops = 5 * n
    return [dict(launch="rmsnorm_vec4_kernel<HAS_RES>", reads=reads, writes=writes, cached=cached, flops=flops)]


def rmsnorm_unfused(n_tok):
    n = n_tok * H
    add = dict(launch="elementwise add (x + residual)", reads={"x": F * n, "residual": F * n},
               writes={"h": F * n}, cached={}, flops=n)
    norm = dict(launch="RMSNorm kernel (F.rms_norm)", reads={"h": F * n, "weight": F * H}, writes={"y": F * n},
                cached={"h re-read for the normalize pass (assumed cached per row)": F * n}, flops=4 * n)
    return [add, norm]


def softmax_online(n_tok):
    n = n_tok * H
    # softmax.cu online_softmax_kernel: pass 1 per element: max, sub, exp, sub, exp, mul, add = 7; pass 2: sub, exp, mul = 3
    return [dict(launch="online_softmax_kernel", reads={"x (pass 1)": F * n}, writes={"y (pass 2)": F * n},
                 cached={"x re-read in pass 2 (this block's own 8 KB row)": F * n}, flops=10 * n)]


def attention_v2(BH, N):
    """attention.cu flash_attn_fwd_v2<64, Bc=32>: grid (N/64, BH), 64 threads, one query row per thread."""
    kBr, Bc = 64, 32
    T = -(-N // kBr)                                   # query blocks per head
    q = o = BH * N * D * F
    kv_ideal = 2 * BH * N * D * F
    # load_kv_tile runs for j0 = 0, 32, ... < kvEnd = min(N, (bx+1)*64): block bx loads (bx+1)*64 K rows and V rows
    kv_rows = sum(min(N, (bx + 1) * kBr) for bx in range(T))
    kv_tiling = 2 * BH * kv_rows * D * F
    pairs = BH * N * (N + 1) // 2                       # causal: row r uses keys 0..r
    tiles = BH * sum(-(-(r + 1) // Bc) for r in range(N))  # tile_update calls with nvalid > 0
    flops = (pairs * 4 * D            # q.k (D FMA) + p*v (D FMA), 2 FLOP per FMA
             + pairs * 4              # max, sub, exp, add per score
             + tiles * (D + 3)        # per tile: o *= corr (D), l *= corr, exp, max
             + BH * N * 2 * D)        # q *= scale on load, o * inv on store
    return [dict(launch="flash_attn_fwd_v2", reads={"Q (once)": q, "K, V (once each, ideal)": kv_ideal},
                 writes={"O (once)": o}, cached={"K, V re-reads by later query blocks (assumed L2 hits)": kv_tiling - kv_ideal},
                 flops=flops, kv_tiling=kv_tiling, kv_ideal=kv_ideal, kv_reread_factor=kv_rows / N)]


def predict(launches, bw, peak, t_launch):
    tot = dict(dram=0, flops=0, t_mem=0, t_comp=0, t=0)
    for L in launches:
        dram = sum(L["reads"].values()) + sum(L["writes"].values())
        t_mem, t_comp = dram / bw, L["flops"] / peak
        tot["dram"] += dram
        tot["flops"] += L["flops"]
        tot["t_mem"] += t_mem
        tot["t_comp"] += t_comp
        tot["t"] += max(t_mem, t_comp) + t_launch
    tot["limiter"] = "memory" if tot["t_mem"] >= tot["t_comp"] else "compute"
    return tot


def describe(launches):
    parts = []
    for L in launches:
        r = ", ".join(f"read {k}" for k in L["reads"])
        w = ", ".join(f"write {k}" for k in L["writes"])
        c = ("; cached: " + ", ".join(L["cached"])) if L["cached"] else ""
        parts.append(f"[{L['launch']}] {r}, {w}{c}")
    return " + ".join(parts)


def main():
    m = json.load(open("results/machine_numbers.json"))
    bw, t_launch, peak = m["copy_gbps"] * 1e9, m["t_launch_us"] * 1e-6, m["peak_fp32_tflops"] * 1e12
    rows = []

    def add(kernel, impl, size, launches, extra=None):
        p = predict(launches, bw, peak, t_launch)
        r = dict(kernel=kernel, impl=impl, size=size, launches=len(launches), dram_bytes_counted=p["dram"],
                 flops=p["flops"], ai_flop_per_byte=round(p["flops"] / p["dram"], 3),
                 t_mem_us=round(p["t_mem"] * 1e6, 2), t_compute_us=round(p["t_comp"] * 1e6, 2),
                 t_launch_us=round(t_launch * 1e6 * len(launches), 2), predicted_us=round(p["t"] * 1e6, 2),
                 limiter=p["limiter"], peak_used="fp32 CUDA cores (no tensor cores)", bytes_breakdown=describe(launches))
        r.update(extra or {})
        rows.append(r)

    for t in TOKENS:
        add("add_rmsnorm", "ours_fused", f"{t}x{H}", rmsnorm_fused(t))
        add("add_rmsnorm", "torch_unfused", f"{t}x{H}", rmsnorm_unfused(t))
    for t in TOKENS:
        add("softmax", "ours_online", f"{t}x{H}", softmax_online(t))
    for model, BH in ATTN:
        for N in ATTN_N:
            L = attention_v2(BH, N)
            a = L[0]
            tiling_bytes = a["kv_tiling"] + 2 * BH * N * D * F
            t_if_dram = max(tiling_bytes / bw, a["flops"] / peak) + t_launch
            add("attention", "ours_v2", f"{model} BH{BH} N{N} D{D} causal", L, dict(
                bytes_ideal_a=2 * BH * N * D * F + a["kv_ideal"], bytes_tiling_b=tiling_bytes,
                kv_reread_factor=round(a["kv_reread_factor"], 2), predicted_us_if_rereads_hit_dram=round(t_if_dram * 1e6, 2)))

    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open("results/predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['kernel']:12s} {r['impl']:14s} {r['size']:36s} {r['dram_bytes_counted'] / 1e6:9.1f} MB "
              f"{r['flops'] / 1e9:8.2f} GFLOP  pred {r['predicted_us']:9.1f} us  {r['limiter']}")
    print(f"machine: {m}\nwrote results/predictions.csv")


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    main()
