# Simple Windows CPU-only guide

Use this guide to run the project without an NVIDIA GPU. It uses ordinary
Python `venv`, `pip`, and `requirements-cpu.txt`. It does not use `uv`.

## 1 — Install Python 3.13

1. Open <https://www.python.org/downloads/release/python-31314/>.
2. Scroll to **Files**.
3. Under **Windows**, click **Windows installer (64-bit)**.
4. Open the installer.
5. Select **Add python.exe to PATH**.
6. Click **Install Now**.

Use Python 3.13, not Python 3.14. The locked PyTorch 2.8.0 environment does not
provide the required Windows Python 3.14 wheel.

## 2 — Open the terminal in the project

Open this folder in File Explorer:

`C:\Users\Rafael\Desktop\_FAS_2_MMD_Directivity__Segment_Wise_Multi_Mode_Deformation`

Right-click an empty area and select **Open in Terminal**.

## 3 — Remove the old environment

```powershell
rm -r -force .venv
```

If `.venv` does not exist, continue. This command does not remove source code or
simulation results.

## 4 — Check Python

```powershell
python --version
```

It should show Python 3.13.

## 5 — Install the CPU environment

Run these commands one at a time:

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python -m pip install --upgrade pip
```

```powershell
.\.venv\Scripts\python -m pip install -r requirements-cpu.txt
```

## 6 — Check the CPU environment

```powershell
.\.venv\Scripts\python scripts\check_cpu.py
```

The final line should be:

```text
CPU environment ready: True
```

## 7 — Run the tests

```powershell
.\.venv\Scripts\python -m pytest -m "unit or smoke_cpu" -q
```

```powershell
.\.venv\Scripts\python -m pytest -q
```

The CUDA test may skip. The CPU tests must pass.

## 8 — Run the small CPU simulation

```powershell
.\.venv\Scripts\python -m sra_optimization.cli smoke --config configs\smoke.json --output artifacts
```

## 9 — Run the CPU pilot

```powershell
.\.venv\Scripts\python -m sra_optimization.cli pilot --config configs\pilot.json --output artifacts
```

Stop after the pilot and send its final printed line back to Codex. The pilot
must be analyzed before the confirmatory test size is frozen.

## Final campaign — do not run yet

The supplied final configuration initially targets CUDA. It must be changed to
CPU, scientifically frozen, and committed before this command is valid:

```powershell
.\.venv\Scripts\python -m sra_optimization.cli campaign --config configs\confirmatory.json --output artifacts
```

The full CPU campaign is extremely slow and has no checkpoint/resume support.
Use the pilot time to decide whether CPU execution is practical.

For detailed scientific and troubleshooting notes, see
[`WINDOWS_CPU_RUNBOOK.md`](WINDOWS_CPU_RUNBOOK.md).
