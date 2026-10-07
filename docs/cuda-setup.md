# CUDA Setup

Two separate GPU questions in this project. They have different answers, and
conflating them is how a week disappears.

| | What it accelerates | Needs WSL? | Worth doing? |
|---|---|---|---|
| **Part 1 — PyTorch CUDA** | ResNet18 feature extraction (task 3.1) | No, native Windows | **Yes** |
| **Part 2 — qiskit-aer-gpu** | 8-qubit statevector simulation (task 6.5) | Yes, Linux-only | **Probably not** |

Verified on this machine, 2026-08-16: RTX 4060 Laptop (8 GB), driver 610.88,
CUDA UMD 13.3.

---

## Part 1 — PyTorch with CUDA (recommended)

The currently installed `torch 2.13.0` is a **CPU-only build**
(`torch.cuda.is_available()` returns `False`), so the 4060 sits idle during
feature extraction. Fixing this is worthwhile: task 3.1 runs 10,000 forward
passes through a frozen ResNet18, which is genuinely GPU-shaped work.

No WSL, no CUDA Toolkit, no `nvcc`. The PyTorch wheels bundle their own CUDA
runtime; the NVIDIA driver is the only system requirement, and yours already
exceeds it.

### 1. Confirm the driver

```powershell
nvidia-smi
```

Look at `CUDA UMD Version` in the header. It reads **13.3** here, which covers
the `cu130` wheels. If it read 12.x, use `cu126` below instead — that channel
also carries torch 2.13.0.

### 2. Install the CUDA build into the project venv

```powershell
.venv\Scripts\python.exe -m pip install --force-reinstall `
  --index-url https://download.pytorch.org/whl/cu130 `
  torch==2.13.0 torchvision==0.28.0
```

`--force-reinstall` is required: pip sees `2.13.0` as already satisfied and
would otherwise do nothing, leaving the CPU build in place. Expect roughly
2.5 GB.

Channels confirmed available for these exact versions:

| Channel | torch | torchvision |
|---|---|---|
| `cu126` | 2.13.0+cu126 | 0.28.0+cu126 |
| `cu130` | 2.13.0+cu130 | 0.28.0+cu130 |

(`cu128` tops out at torch 2.11.0 and `cu129` at 2.9.0 — neither matches our
pin, so don't use them.)

### 3. Verify

```powershell
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expect `2.13.0+cu130 True NVIDIA GeForce RTX 4060 Laptop GPU`.

Then confirm the environment is still coherent:

```powershell
.venv\Scripts\python.exe -m qml_colon.versioncheck
```

It reports `ok ... installed 2.13.0+cu130 (local build tag +cu130)` and still
passes. The check accepts a PEP 440 local build tag against a bare pin — the
CUDA and CPU builds are both torch 2.13.0 — while surfacing the variant,
because it changes device availability and numerics and therefore belongs in
the run manifest.

### Notes

- **8 GB VRAM is ample here.** ResNet18 inference at 224×224 fits easily; batch
  size 64–128 is comfortable. The backbone is frozen, so there are no optimizer
  states or activations to hold.
- If CUDA initialisation fails at runtime, the extraction stage falls back to
  CPU and records the fallback rather than dying — 10,000 forward passes on the
  Ryzen 7 8845HS is slow but perfectly survivable as a one-off.

---

## Part 2 — qiskit-aer-gpu under WSL2 (optional, expected to lose)

**Read this before spending the afternoon.** Two independent facts:

1. `qiskit-aer-gpu` publishes `manylinux_2_17_x86_64` wheels only. There is no
   Windows build, so WSL2 is the only route.
2. More decisively: our circuit is **8 qubits**, a 256-amplitude statevector —
   about 4 KB. cuStateVec kernel-launch latency is comparable to or larger than
   the entire CPU cost of simulating one such circuit. The GPU is expected to be
   **slower**.

The real bottleneck is per-circuit Python and primitive overhead across roughly
13 million circuit evaluations, not linear algebra throughput. That is a
batching problem, solved in CPU-side code by parameter broadcasting and epoch
subsampling (design D3). No amount of GPU addresses it.

This is why design D2 gates the GPU path behind a benchmark: get the CPU
baseline from task 6.4 first, and only then decide.

### The one good reason to do it anyway

Turning the negative result into a **reportable finding**. "cuStateVec was N×
slower than CPU at 8 qubits because launch overhead dominates below ~20 qubits"
is a useful Methods sentence, and it corrects a common reviewer assumption that
GPU always helps. That is a publication decision, not an engineering one.

### Steps, if you proceed

```powershell
wsl --install            # if WSL2 is not present; reboot when prompted
wsl -l -v                # confirm VERSION is 2
```

Then inside WSL:

```bash
nvidia-smi               # should already list the 4060 via the Windows driver
```

If that works, GPU passthrough is functioning and **no Linux NVIDIA driver is
needed** — installing one inside WSL breaks passthrough and must be avoided.

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip
python3 -m venv ~/qml-venv && source ~/qml-venv/bin/activate
pip install qiskit==2.5.2 qiskit-aer-gpu==0.17.2
```

`qiskit-aer-gpu` targets CUDA 12. If your WSL CUDA runtime is 11.x, install
`qiskit-aer-gpu-cu11` instead. Pin whichever you choose in the `gpu` extra of
`pyproject.toml` so `versioncheck` stays honest.

Then benchmark both paths on the real circuit and batch shape and record the
comparison:

```bash
python -m qml_colon.training.benchmark    # task 6.4 / 6.5
```

Design D2 requires that the GPU path is refused unless a recorded benchmark
shows it winning. If it loses, drop the arm and report the measurement.
