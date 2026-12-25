# Simple Windows GPU guide

Use this guide on the Windows computer with the NVIDIA RTX 4060.

You do **not** need to install the CUDA Toolkit or cuDNN. The project installs
the required CUDA 12.8 libraries with PyTorch.

## Part 1 — Install Python with normal Windows screens

The Python that `uv` downloaded automatically was blocked by Windows Smart App
Control. Install the official signed Python instead:

1. Open this page in your browser:
   <https://www.python.org/downloads/release/python-31314/>
2. Scroll to **Files**.
3. Under **Windows**, click **Windows installer (64-bit)**.
4. Open the downloaded installer.
5. Select **Add python.exe to PATH**.
6. Click **Install Now**.
7. When installation finishes, close the installer.

Install Python **3.13**, not Python 3.14. The locked PyTorch 2.8.0 CUDA build
does not provide a Windows wheel for Python 3.14. Do not turn off Smart App
Control.

## Part 2 — Open one terminal

1. Open this project folder in File Explorer:

   `C:\Users\Rafael\Desktop\_FAS_2_MMD_Directivity__Segment_Wise_Multi_Mode_Deformation`

2. Right-click an empty area inside the folder.
3. Select **Open in Terminal**.

All commands below are single lines. There are no PowerShell variables,
registry commands, `winget` commands, or `uv` commands.

## Part 3 — Remove the blocked environment

Copy this short command:

```powershell
rm -r -force .venv
```

This deletes only the replaceable project environment. It does not delete the
source code or simulation results. If PowerShell says `.venv` does not exist,
continue normally.

## Part 4 — Check Python

Copy this command and press Enter:

```powershell
python --version
```

It should show Python 3.13. If it says that Python is not found, restart Windows
once and try again.

## Part 5 — Create the environment

Copy these commands one at a time:

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python -m pip install --upgrade pip
```

```powershell
.\.venv\Scripts\python -m pip install -r requirements-gpu.txt
```

The requirements file selects PyTorch 2.8.0 with CUDA 12.8 and installs the
project. The first installation can take time because PyTorch is large.

## Part 6 — Check the GPU

Copy this command:

```powershell
.\.venv\Scripts\python scripts\check_gpu.py
```

The result should contain:

```text
PyTorch: 2.8.0+cu128
CUDA: 12.8
GPU ready: True
GPU: NVIDIA GeForce RTX 4060
```

Stop and ask for help if `GPU ready` is `False`.

## Part 7 — Run the tests

Copy these commands one at a time:

```powershell
.\.venv\Scripts\python -m pytest -m smoke_cuda -q
```

```powershell
.\.venv\Scripts\python -m pytest -q
```

Continue only if the tests pass. The CUDA test must pass rather than skip.

## Part 8 — Run the small GPU simulation

```powershell
.\.venv\Scripts\python -m sra_optimization.cli smoke --config configs\smoke_cuda.json --output artifacts
```

This is a small end-to-end check. It is not the final scientific campaign.

## Part 9 — Run the pilot

```powershell
.\.venv\Scripts\python -m sra_optimization.cli pilot --config configs\pilot_cuda.json --output artifacts
```

The pilot is larger and can take considerably longer.

## Stop after the pilot

Do not run the final campaign yet. Run the paired multi-seed pilot analysis:

```powershell
.\.venv\Scripts\python -m sra_optimization.cli pilot-analysis --config configs\pilot_analysis_cuda.json --output artifacts
```

This trains five independent float64 pilot replicates, evaluates the complete
paired six-method matrix on validation directions, runs two paired float32
precision replicates, estimates hierarchical uncertainty, and proposes the
number of test directions for a 0.2 dB confidence-interval half-width. It can
take roughly one to two hours on the RTX 4060.

Send its final output back to Codex. The proposal must be reviewed and committed
before the final campaign is allowed to open the test set.

## Final campaign — only after the protocol is frozen

First run the memory preflight. It performs one real training update for both
models but does not open the scientific test set or create campaign artifacts:

```powershell
.\.venv\Scripts\python scripts\check_confirmatory_memory.py
```

Continue only if both models report `"status": "passed"`. Then run:

```powershell
.\.venv\Scripts\python -m sra_optimization.cli campaign --config configs\confirmatory.json --output artifacts
```

The frozen campaign has 14 training replicates and 2,496 test directions. It is
extremely expensive and has no checkpoint/resume support. Training uses sixteen
deterministic gradient-accumulation microbatches per epoch so it fits an 8 GiB
RTX 4060 without changing the full-batch mean gradient.

## More detail

If something unusual happens, use the complete guide:
[`WINDOWS_CUDA_RUNBOOK.md`](WINDOWS_CUDA_RUNBOOK.md).
