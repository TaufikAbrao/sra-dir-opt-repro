# Windows CUDA environment and simulation runbook

For a shorter guide with normal graphical Python installation steps, use
[`START_HERE_WINDOWS_GPU.md`](START_HERE_WINDOWS_GPU.md).

This is the copy-paste runbook for the SRA optimization rewrite on Windows with
an NVIDIA GPU. Run the commands from a **64-bit PowerShell** terminal. Commands
that can consume substantial time or disk space are explicitly marked.

The repository provides mutually exclusive `cpu` and `cu128` dependency
profiles. This guide selects PyTorch 2.8.0 with the official CUDA 12.8 Windows
wheel (`torch==2.8.0+cu128`). The wheel contains the CUDA runtime libraries that
PyTorch needs. A separate CUDA Toolkit or cuDNN installation is not required
unless you later compile custom CUDA extensions. A current NVIDIA display
driver is still required.

## 1. Check the machine

```powershell
nvidia-smi
```

This must display the NVIDIA GPU and driver without an error. On the target
machine it should identify the GeForce RTX 4060. If `nvidia-smi` is missing or
fails, install/update the NVIDIA driver and reboot before continuing.

Check that enough disk space is available. The final campaign can create large
pattern CSV files, so measure the pilot artifacts before deciding how much is
enough for the confirmatory campaign.

```powershell
Get-PSDrive -Name C
```

## 2. Install `uv`

Skip the installation command if `uv --version` already works.

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close and reopen PowerShell so the updated `PATH` is loaded, then verify:

```powershell
uv --version
```

## 3. Enter the repository and inspect its revision

```powershell
Set-Location 'C:\Users\Rafael\Desktop\_FAS_2_MMD_Directivity__Segment_Wise_Multi_Mode_Deformation'
git log -1 --oneline
git status --short
```

Do not start a publication campaign from an uncommitted source tree. The final
`git status --short` command must print nothing before the campaign is launched.

## 4. Create a clean CUDA environment

The following removal affects only the local, reproducible `.venv` directory.
It is appropriate when replacing an earlier CPU-only PyTorch environment.

```powershell
if (Test-Path -LiteralPath '.venv') {
    Remove-Item -Recurse -Force -LiteralPath '.venv'
}
uv sync --extra cu128 --frozen
```

`uv sync --extra cu128 --frozen` installs the exact CUDA environment recorded
in `uv.lock`. The `cu128` extra selects the PyTorch CUDA 12.8 wheel. Do not
follow it with an unqualified `pip install torch`, because that can replace the
locked build.

## 5. Prove that PyTorch sees the GPU

```powershell
uv run --extra cu128 python -c "import torch; print('torch=', torch.__version__); print('cuda_runtime=', torch.version.cuda); print('cuda_available=', torch.cuda.is_available()); print('gpu=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None); assert torch.cuda.is_available(), 'CUDA is unavailable'; assert str(torch.version.cuda).startswith('12.8'), 'Expected the CUDA 12.8 PyTorch build'"
```

The important results are:

- the PyTorch version ends in `+cu128`;
- `cuda_runtime` is `12.8`;
- `cuda_available` is `True`;
- the GPU name is the expected NVIDIA device.

Capture a reproducibility record:

```powershell
New-Item -ItemType Directory -Force -Path 'artifacts\environment' | Out-Null
uv run --extra cu128 python -m torch.utils.collect_env | Tee-Object -FilePath 'artifacts\environment\torch_collect_env.txt'
nvidia-smi | Tee-Object -FilePath 'artifacts\environment\nvidia_smi.txt'
git rev-parse HEAD | Set-Content -Encoding utf8 'artifacts\environment\source_commit.txt'
```

If the check still reports a CPU build, inspect what is installed:

```powershell
uv pip show torch
uv run --extra cu128 python -c "import torch; print(torch.__version__, torch.version.cuda, torch.__file__)"
```

Then remove only `.venv` and repeat `uv sync --extra cu128 --frozen`. The project lock and
index configuration should make a manual PyTorch install unnecessary. As a
diagnostic fallback, the equivalent official wheel command inside the active
project environment is:

```powershell
uv pip install --reinstall torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

After using that fallback, repeat the GPU proof and run `uv sync --extra cu128 --frozen` to
ensure the installed environment still agrees with the repository lock.

## 6. Validate configs and run the test gates

First validate the two GPU configurations:

```powershell
uv run --extra cu128 python -m sra_optimization.cli validate --config 'configs\smoke_cuda.json'
uv run --extra cu128 python -m sra_optimization.cli validate --config 'configs\pilot_cuda.json'
```

Run the dedicated CUDA test. It must **pass**, not skip:

```powershell
uv run --extra cu128 pytest -m smoke_cuda -q
```

Then run the complete suite:

```powershell
uv run --extra cu128 pytest -q
```

Stop here if any test fails, if CUDA is skipped, or if PyTorch silently uses the
CPU. The implementation deliberately raises an error rather than falling back
when a config requests `"device": "cuda"`.

## 7. Run the tiny production-path CUDA smoke simulation

```powershell
uv run --extra cu128 python -m sra_optimization.cli smoke --config 'configs\smoke_cuda.json' --output 'artifacts'
```

This runs the real end-to-end path with tiny non-publication dimensions. It
trains both model types, evaluates all 12 model/method arms, writes parameters,
positions, optimization traces, radiation patterns, statistics, figures and
validated final model archives.

The final console line prints the immutable run directory. Inspect all smoke
results with:

```powershell
Get-ChildItem -Path 'artifacts\smoke_cuda' -Recurse -Filter 'smoke_result.json'
Get-ChildItem -Path 'artifacts\smoke_cuda' -Recurse -Filter 'qa.json'
Get-ChildItem -Path 'artifacts\smoke_cuda' -Recurse -Filter 'manifest.json'
```

Runs are content-addressed and immutable. If the same config/source/seed target
already exists, do not delete or overwrite scientific output. Use a separate
output root for an intentionally independent rerun, for example
`--output 'artifacts_rerun_01'`.

## 8. Run the CUDA pilot

The pilot is training/validation only. Its config has `test: 0`, and the code
records that no confirmatory test split was opened.

Before starting:

```powershell
git status --short
uv run --extra cu128 python -m sra_optimization.cli pilot --config 'configs\pilot_cuda.json' --output 'artifacts'
```

While it runs, a second PowerShell terminal can monitor utilization and memory:

```powershell
nvidia-smi -l 2
```

After completion, locate the pilot records:

```powershell
Get-ChildItem -Path 'artifacts\pilot_cuda' -Recurse -Filter 'pilot_result.json'
Get-ChildItem -Path 'artifacts\pilot_cuda' -Recurse -Filter 'test_access_audit.json'
Get-ChildItem -Path 'artifacts\pilot_cuda' -Recurse -Filter 'manifest.json'
```

The current pilot configuration performs approximately 4.92 million
per-scenario objective evaluations across training and validation. Record its
wall time, peak GPU memory, artifact size and numerical behavior before scaling
up.

## 9. Required scientific stop after the pilot

Do **not** launch the confirmatory campaign immediately after a successful
pilot. These decisions must be made and documented first:

1. Use pilot variance/effect information from the paired hierarchical analysis
   to choose the confirmatory test-direction count.
2. Run and review a numerical precision sensitivity comparison before changing
   `float64` to `float32`. An RTX 4060 has limited FP64 throughput, but speed is
   not a valid reason to change the frozen numerical protocol without evidence.
3. Check that the confirmatory batch sizes and pattern grids fit GPU memory and
   disk. Reduce them only through a documented protocol revision made before
   opening the confirmatory test split.
4. Archive the pilot output and decision record.

The first `pilot` command trains and validates both model archives. It does not
by itself calculate the confirmatory sample size. Run the dedicated paired,
multi-seed analysis next:

```powershell
.\.venv\Scripts\python -m sra_optimization.cli pilot-analysis --config 'configs\pilot_analysis_cuda.json' --output 'artifacts'
```

This analysis uses validation directions only, evaluates all six methods,
estimates hierarchical seed/direction variance, targets a 0.2 dB 95% interval
half-width, and performs an end-to-end float32/float64 sensitivity comparison.
Its proposal remains a manual scientific gate: review it before freezing the
confirmatory config.

## 10. Freeze the confirmatory protocol

The approved protocol is already frozen in `configs\confirmatory.json`:

- 14 independent training seeds;
- 2,496 test directions;
- float64 CUDA execution;
- 128-direction training microbatches;
- 8-direction evaluation batches.

Validate it with this single command:

```powershell
.\.venv\Scripts\python -c "from sra_optimization.config import load_config; c=load_config('configs/confirmatory.json'); c.validate(campaign=True); print(c.hash)"
```

## 11. Estimate the full campaign before launching it

The default confirmatory config is intentionally expensive:

- 14 independent training replicates;
- 2 model types by 6 evaluated methods per replicate;
- 2,048 training, 512 validation and 2,496 test directions;
- 500 training epochs and 44 DU-SPSA steps;
- 16 deterministic gradient-accumulation microbatches per epoch;
- 361 by 720 radiation-pattern metrics evaluated in batches, with the two
  representative polished DU-SPSA grids retained for the full-sphere figure;
- about 4.76 billion per-scenario objective evaluations for offline training,
  before the online evaluations and pattern generation.

There is no checkpoint/resume mechanism. Each training replicate writes one
atomic final archive only after successful validation. Use the measured pilot
time and memory to estimate runtime, ensure uninterrupted power, and provision
enough storage before the next command.

## 12. Launch all currently orchestrated confirmatory simulations

**This is the expensive command. Run it only after every preceding gate is
satisfied.**

```powershell
.\.venv\Scripts\python scripts\check_confirmatory_memory.py
```

Continue only when both models pass. Then launch:

```powershell
.\.venv\Scripts\python -m sra_optimization.cli campaign --config configs\confirmatory.json --output artifacts
```

Monitor the GPU from another terminal:

```powershell
nvidia-smi -l 2
```

The final console JSON must report `"status": "passed"` and
`"training_replicates": 14`. Then confirm the source is still clean:

```powershell
git status --short
```

If a run is interrupted, do not edit a partial run in place. Preserve it as a
failed-run record and rerun the affected replicate from its deterministic root
seed in a new output root. Because there is no resume support, resuming from an
intermediate checkpoint would violate the implemented protocol.

## 13. Scope of “all simulations”

The `campaign` command runs everything currently orchestrated by this clean
rewrite: both physical models, all six registered methods, 14 training seeds,
nominal evaluation, pattern metrics plus representative full-sphere grids,
statistics, figures, QA and
fresh-process model-archive checks.

It does **not** automatically sweep every conditional study family described in
the scientific specification. In particular, sum-rate (E11), landscape claims
(E13), and credible hardware/model-mismatch studies (E14) remain conditional.
Other dedicated ablation or scaling grids also need separately frozen configs
and orchestration. A passed nominal campaign must not be reported as evidence
for those studies.

## Official references

- PyTorch installation selector: <https://docs.pytorch.org/get-started/locally/>
- Official PyTorch 2.8.0 CUDA 12.8 wheel command:
  <https://pytorch.org/get-started/previous-versions/>
- Official `uv` Windows installation:
  <https://docs.astral.sh/uv/getting-started/installation/>
- Official `uv` PyTorch integration and explicit indexes:
  <https://docs.astral.sh/uv/guides/integration/pytorch/>
- PyTorch clarification that official wheels bundle their CUDA dependencies:
  <https://discuss.pytorch.org/t/how-do-i-get-started-with-cuda-and-pytorch/223816>
