# GPU runbook

How to reproduce every GPU number in the README, and how to get the missing Nsight Compute profiles.

**Time:** the full pipeline took under 3 minutes of GPU time on an RTX 4090 (build 66 s, tests 3 s, sanitizer
38 s, benchmarks 10 s). Nsight Compute adds roughly 10–30 minutes (`--set full` replays each kernel dozens of
times). With setup, plan on well under 1 hour per machine. Every step has a timeout (`STEP_TIMEOUT`, default
3,600 s), so a hung step can't burn hours.

## 1. Pick the machine

| Option | Build, tests, sanitizer, benchmarks | Nsight Compute (`ncu`) |
| --- | --- | --- |
| Docker container (Vast.ai, RunPod, most "PyTorch templates") | Yes | **No**: `ERR_NVGPUCTRPERM`, and you can't fix it from inside |
| Full VM or bare metal where you have `sudo` (Lambda Cloud, GCP/AWS VM with L4/A10G, SJSU lab machine) | Yes | Yes, with `sudo` or one driver setting (section 5) |

The README's main benchmark numbers came from a Vast.ai RTX 4090 *container*. Nsight Compute was done later on an
RTX 4090 VM: see the README's "Nsight Compute: memory-bound or not" section and `logs/vm_nsight_run/`.

## 2. Set up the machine

Check what is already there; most GPU images come with the driver, CUDA and PyTorch:

```bash
nvidia-smi                      # GPU, driver, highest CUDA version the driver supports
nvcc --version; ncu --version; compute-sanitizer --version
python3 -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

On the Vast.ai PyTorch image, Python is **not** on the default PATH: run `source /venv/main/bin/activate` first.

**If the CUDA toolkit is missing** (Ubuntu 24.04; for 22.04 replace `ubuntu2404` with `ubuntu2204`):

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-4     # X-Y = your PyTorch's CUDA version; includes ncu and compute-sanitizer
export PATH=/usr/local/cuda/bin:$PATH
```

Two rules:
- **Never install the `cuda` meta-package or any `nvidia-driver-*` package on a rented machine.** They replace
  the host's driver and break the GPU. Only install `cuda-toolkit-X-Y`, with X.Y no higher than the CUDA
  version `nvidia-smi` shows.
- **`nvcc` and PyTorch must have the same CUDA major version** (both 12.x or both 13.x), or the extension won't
  build. The script's `env` step prints `OK` or `MAJOR VERSION MISMATCH`.

**If PyTorch is missing**, make a venv and install the wheel matching your toolkit (`cu124` for CUDA 12.4, and so
on; the selector on pytorch.org lists the current ones):

```bash
python3 -m venv ~/fk && source ~/fk/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## 3. Copy the project over and run it

From your Mac (replace PORT and HOST with your instance's SSH details):

```bash
rsync -az --exclude .git --exclude build --exclude '*.egg-info' --exclude __pycache__ \
  -e "ssh -p PORT" ~/Documents/nv/fused-llm-kernels/ root@HOST:~/fused-llm-kernels/
ssh -p PORT root@HOST
```

On the GPU machine:

```bash
cd ~/fused-llm-kernels
source /venv/main/bin/activate                 # or your own venv
MEASURED_GBPS=897 scripts/run_all_gpu.sh       # everything, in order
```

The steps are `env ncu_probe build pytest sanitize bench ncu roofline pack`. Each writes
`logs/NN_<step>.log`, and a failed step doesn't stop the others. `logs/summary.txt` lists PASS/FAIL and the
time for each step. You can run only some steps, e.g. `scripts/run_all_gpu.sh env ncu_probe` to check
profiling permission first (costs seconds). `MEASURED_GBPS` adds the "% of measured bandwidth" column. Drop it,
or set it to the copy bandwidth `bench.py` prints for your card.

For a **Nsight-only** run on a VM after the container run:

```bash
scripts/run_all_gpu.sh env ncu_probe build bench ncu roofline pack
```

(`bench` takes 10 s and writes `results/bench_env.txt`, which `roofline.py` reads for the peak numbers.)

## 4. Copy the results back

The `pack` step prints `TARBALL=/root/fused-llm-kernels/fused-llm-kernels_results_<GPU>_<date>.tar.gz`.
It holds `results/` (CSVs, plots, `.ncu-rep` files) and `logs/`. From your Mac:

```bash
mkdir -p ~/Documents/nv/gpu_runs
scp -P PORT 'root@HOST:~/fused-llm-kernels/fused-llm-kernels_results_*.tar.gz' ~/Documents/nv/gpu_runs/
ls -l ~/Documents/nv/gpu_runs/                 # confirm it arrived, then stop the instance
tar -xzf ~/Documents/nv/gpu_runs/<file>.tar.gz -C ~/Documents/nv/fused-llm-kernels   # updates results/ and logs/
```

To be sure the copy is complete, compare `shasum -a 256 <file>` on the Mac with `sha256sum <file>` on the instance.

`.ncu-rep` files can be tens of MB each and are git-ignored. Keep them in the tarball, or attach them to a GitHub
Release. Commit the plots and `results/ncu_metrics.csv`.

## 5. If ncu says `ERR_NVGPUCTRPERM`

The NVIDIA driver restricts GPU performance counters to admin users by default. The message looks like
`The user does not have permission to access NVIDIA GPU Performance Counters`.

- **In a Docker container** (Vast.ai, RunPod): this is a host setting, so you can't change it, even as `root`
  inside the container. Run everything else there and do Nsight on a VM or bare metal.
- **On a VM or bare metal with sudo**, quickest fix, just for this run (keeps your venv's Python on PATH):

  ```bash
  sudo -E env "PATH=$PATH" PYTHON="$(which python)" scripts/run_all_gpu.sh ncu_probe ncu roofline pack
  ```

- **Permanent fix** (needs a reboot):

  ```bash
  echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-profiling.conf
  sudo update-initramfs -u && sudo reboot
  grep RmProfilingAdminOnly /proc/driver/nvidia/params      # 0 after the reboot = allowed
  ```

- **SJSU lab or HPC cluster without sudo**: ask the admin to set the option above, or to run `ncu` for you.

Rerun `scripts/run_all_gpu.sh ncu_probe` until it passes. The `ncu` step refuses to run while the latest probe
log says permission was denied.

## 6. Follow-up measurements (G1–G21)

The predictions are committed first, in `results/gap_predictions.md`. After setup (sections 2–3, on a VM so
Nsight works), one command runs everything and can be left alone:

```bash
scripts/run_gaps.sh                 # build, all tests, sanitizer (4 tools), then G1..G21, then a tarball
scripts/run_gaps.sh g13 g20         # only some items
```

- **Logs:** each step logs to `logs/gaps_run/NN_<step>.log`.
- **Clock log:** SM/memory clock, temperature and power are sampled every 0.5 s into `logs/gaps_run/clocks.csv`.
- **Summary:** printed at the end and saved to `logs/gaps_run/summary.txt`, with PASS / FAIL / SKIP per step.
- **Correctness failures:** an item fails if any timed result misses its float64 bound.
- **Skipped items:** anything that couldn't run (for example Nsight without counter access) is listed in
  `logs/gaps_run/SKIPPED.md` with the reason.

Expected GPU time: well under 1 hour. The slow parts are the build (more template instantiations), the sanitizer
(4 tools × 13 cases) and G3 (the main benchmark 3 times).
