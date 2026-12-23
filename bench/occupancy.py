"""Theoretical occupancy per kernel from the compiler's ptxas report (no Nsight needed).

The build log (FK_PTXAS_VERBOSE=1, saved by scripts/run_all_gpu.sh as logs/03_build.log) lists registers per
thread and static shared memory per block for every kernel. With the SM's limits that gives how many blocks fit
on one SM, i.e. the *theoretical* occupancy: an upper bound. Achieved occupancy needs Nsight Compute
(sm__warps_active), which also sees stalls and tail effects.

    python bench/occupancy.py [--log logs/03_build.log] [--arch sm_89]
"""
import argparse
import csv
import os
import re
import subprocess

# Per-SM limits (CUDA C Programming Guide, compute capability table).
ARCH = {
    "sm_75": dict(regs=65536, threads=1024, blocks=16, smem=65536, reserved=0),        # T4
    "sm_80": dict(regs=65536, threads=2048, blocks=32, smem=167936, reserved=1024),    # A100
    "sm_86": dict(regs=65536, threads=1536, blocks=16, smem=102400, reserved=1024),    # A10, RTX 30xx
    "sm_89": dict(regs=65536, threads=1536, blocks=24, smem=102400, reserved=1024),    # L4, RTX 4090
    "sm_90": dict(regs=65536, threads=2048, blocks=32, smem=233472, reserved=1024),    # H100
}
BLOCK = {"rmsnorm": 256, "softmax": 256, "flash_attn": 64}  # threads per block used by the launchers


def demangle(names):
    try:
        out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.split("\n")
        return [o or n for o, n in zip(out, names)]
    except OSError:
        return names


def parse(log, arch):
    text = open(log, errors="replace").read()
    entries = re.findall(rf"Compiling entry function '(\w+)' for '{arch}'(.*?)(?=Compiling entry function|\Z)", text, re.S)
    out = []
    for mangled, body in entries:
        regs = re.search(r"Used (\d+) registers", body)
        smem = re.search(r"(\d+) bytes smem", body)
        spill = re.search(r"(\d+) bytes spill stores", body)
        if regs:
            out.append((mangled, int(regs.group(1)), int(smem.group(1)) if smem else 0, int(spill.group(1)) if spill else 0))
    names = demangle([m for m, *_ in out])
    return [(n, *rest) for n, (_, *rest) in zip(names, out) if "EmptyKernel" not in n]


def occupancy(regs, smem, threads, lim):
    warps = (threads + 31) // 32
    regs_per_warp = ((regs + 7) // 8) * 8 * 32          # registers are allocated per warp, per thread rounded up to 8
    by_regs = lim["regs"] // (regs_per_warp * warps)
    by_smem = lim["smem"] // (smem + lim["reserved"]) if smem else lim["blocks"]
    by_threads = lim["threads"] // threads
    blocks = min(by_regs, by_smem, by_threads, lim["blocks"])
    limiter = min((by_regs, "registers"), (by_smem, "shared memory"), (by_threads, "threads"), (lim["blocks"], "block limit"))[1]
    return blocks, 100.0 * blocks * warps / (lim["threads"] // 32), limiter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/03_build.log")
    ap.add_argument("--arch", default="sm_89")
    ap.add_argument("--out", default="results/occupancy_theoretical.csv")
    a = ap.parse_args()
    lim = ARCH[a.arch]
    rows = []
    for name, regs, smem, spill in parse(a.log, a.arch):
        threads = next(v for k, v in BLOCK.items() if k in name)
        blocks, occ, limiter = occupancy(regs, smem, threads, lim)
        short = re.sub(r"\(anonymous namespace\)::|\(.*\)$", "", name)
        rows.append(dict(kernel=short, threads_per_block=threads, registers=regs, smem_bytes=smem, spill_bytes=spill,
                         blocks_per_sm=blocks, theoretical_occupancy_pct=round(occ, 1), limited_by=limiter))
        print(f"{short:42s} {regs:4d} regs {smem:6d} B smem -> {blocks:2d} blocks/SM, {occ:5.1f}% ({limiter})")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
