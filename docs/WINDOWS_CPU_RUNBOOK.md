# Windows CPU-only environment and simulation runbook

For a shorter guide using standard `venv` and `pip`, use
[`START_HERE_WINDOWS_CPU.md`](START_HERE_WINDOWS_CPU.md).

This is the copy-paste guide for running the SRA optimization rewrite on a
Windows computer without an NVIDIA GPU. Run the commands from a **64-bit
PowerShell** terminal.

The repository provides mutually exclusive `cpu` and `cu128` dependency
profiles. This guide installs the official CPU-only PyTorch 2.8.0 wheel, so it
does not download CUDA libraries and does not require an NVIDIA driver, CUDA
Toolkit, or cuDNN.

## 1. Check Windows and available resources

The project requires 64-bit Python 3.11, 3.12, or 3.13. `uv` will obtain a
compatible Python automatically when necessary.

```powershell
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, OSArchitecture
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory
Get-PSDrive -Name C
```

CPU simulations are much slower than GPU simulations. Ensure the machine has
enough memory and disk space, and use the measured pilot duration before
deciding whether a full confirmatory campaign is practical.

## 2. Install `uv`

Skip the installation command if `uv --version` already works.

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close and reopen PowerShell, then verify:

```powershell
uv --version
```

## 3. Enter the repository

```powershell
Set-Location 'C:\Users\Rafael\Desktop\_FAS_2_MMD_Directivity__Segment_Wise_Multi_Mode_Deformation'
git log -1 --oneline
git status --short
```

Publication-eligible runs require a clean source tree. Before launching a final
campaign, `git status --short` must print nothing.

## 4. Create a clean CPU-only environment

The project uses one `.venv` at a time. If it currently contains the CUDA
profile, remove only this reproducible virtual environment and install the CPU
profile:

```powershell
if (Test-Path -LiteralPath '.venv') {
    Remove-Item -Recurse -Force -LiteralPath '.venv'
}
uv sync --extra cpu --frozen
```

Do not enable both `cpu` and `cu128`; the project marks them as conflicting so
`uv` will reject that ambiguous environment.

## 5. Prove that the CPU-only PyTorch build is installed

```powershell
uv run --extra cpu python -c "import platform, torch; print('python=', platform.python_version()); print('torch=', torch.__version__); print('cuda_runtime=', torch.version.cuda); print('cuda_available=', torch.cuda.is_available()); print('threads=', torch.get_num_threads()); assert torch.version.cuda is None, 'Expected a CPU-only PyTorch build'; assert not torch.cuda.is_available(), 'Expected CPU-only execution'"
```

The PyTorch version should end in `+cpu`, `cuda_runtime` should be `None`, and
`cuda_available` should be `False`.

Capture the environment for reproducibility:

```powershell
New-Item -ItemType Directory -Force -Path 'artifacts\environment_cpu' | Out-Null
uv run --extra cpu python -m torch.utils.collect_env | Tee-Object -FilePath 'artifacts\environment_cpu\torch_collect_env.txt'
git rev-parse HEAD | Set-Content -Encoding utf8 'artifacts\environment_cpu\source_commit.txt'
Get-CimInstance Win32_Processor | Format-List * | Out-File -Encoding utf8 'artifacts\environment_cpu\processor.txt'
```

## 6. Validate the CPU configs and run tests

```powershell
uv run --extra cpu python -m sra_optimization.cli validate --config 'configs\smoke.json'
uv run --extra cpu python -m sra_optimization.cli validate --config 'configs\pilot.json'
uv run --extra cpu pytest -m "unit or smoke_cpu" -q
uv run --extra cpu pytest -q
```

The full test suite may report the CUDA-only test as skipped. That is expected
in this profile; the unit and CPU smoke tests must pass.

## 7. Run the tiny CPU smoke simulation

```powershell
uv run --extra cpu python -m sra_optimization.cli smoke --config 'configs\smoke.json' --output 'artifacts'
```

This uses the real production path at tiny non-publication dimensions. It
trains both model types, evaluates the 12 model/method arms and writes
parameters, positions, traces, patterns, statistics, figures, QA records and
final model archives.

Inspect its immutable output:

```powershell
Get-ChildItem -Path 'artifacts\smoke' -Recurse -Filter 'smoke_result.json'
Get-ChildItem -Path 'artifacts\smoke' -Recurse -Filter 'qa.json'
Get-ChildItem -Path 'artifacts\smoke' -Recurse -Filter 'manifest.json'
```

If the same config/source/seed run already exists, preserve it. Use another
output root, such as `--output 'artifacts_cpu_rerun_01'`, for an intentionally
independent rerun.

## 8. Run the CPU pilot

The pilot is training/validation only and does not open a confirmatory test
split. It can take substantially longer than the smoke run.

```powershell
git status --short
uv run --extra cpu python -m sra_optimization.cli pilot --config 'configs\pilot.json' --output 'artifacts'
```

After it completes:

```powershell
Get-ChildItem -Path 'artifacts\pilot' -Recurse -Filter 'pilot_result.json'
Get-ChildItem -Path 'artifacts\pilot' -Recurse -Filter 'test_access_audit.json'
Get-ChildItem -Path 'artifacts\pilot' -Recurse -Filter 'manifest.json'
```

Record wall time, peak system memory, CPU utilization and artifact size. The
pilot performs approximately 4.92 million per-scenario objective evaluations
across its training and validation passes.

## 9. Required stop after the pilot

Do not launch the confirmatory campaign yet. First:

1. Use paired hierarchical pilot variance/effect information to justify the
   confirmatory test-direction count.
2. Review numerical precision sensitivity before changing `float64`.
3. Use the CPU pilot duration to estimate whether the final workload is
   operationally feasible.
4. Archive the pilot output and decision record.

The current `pilot` command trains and validates the two model archives, but it
does not automatically run the complete paired six-method pilot analysis or
calculate the confirmatory sample size. This remains a manual scientific gate;
do not invent a test count just to pass validation.

## 10. Freeze a CPU confirmatory protocol

The supplied `configs\confirmatory.json` initially targets CUDA. Only after the
pilot analysis produces a justified test-direction count, replace the example
`256` below and freeze a CPU version:

```powershell
$testDirections = 256 # REPLACE with the pilot-derived integer
$configPath = 'configs\confirmatory.json'
$cfg = Get-Content -Raw -LiteralPath $configPath | ConvertFrom-Json
$cfg.device = 'cpu'
$cfg.protocol_frozen = $true
$cfg.splits.test = $testDirections
$cfg.sample_size_status = 'frozen_from_pilot'
$cfg | ConvertTo-Json -Depth 10 | Set-Content -Encoding utf8 -LiteralPath $configPath
```

Review and apply the campaign-specific validation gate:

```powershell
git diff -- 'configs\confirmatory.json'
uv run --extra cpu python -c "from sra_optimization.config.schema import load_config; c=load_config(r'configs\confirmatory.json'); c.validate(campaign=True); assert str(c.device) == 'cpu'; print('CPU confirmatory gate: valid', c.hash)"
```

Commit the exact frozen protocol so the publication source tree is clean:

```powershell
git add 'configs\confirmatory.json'
git commit -m "Freeze CPU confirmatory campaign protocol"
git status --short
```

The final status command must print nothing. Optionally tag this revision:

```powershell
git tag confirmatory-cpu-v1
```

## 11. Decide whether the full CPU campaign is practical

The default confirmatory workload includes 10 training replicates, two model
types, six methods, 500 epochs, 2,048 training directions, 512 validation
directions, 44 DU-SPSA steps and 361 by 720 pattern samples. Offline training
alone is approximately 3.40 billion per-scenario objective evaluations.

There is no checkpoint/resume mechanism. Extrapolate conservatively from the
pilot. If the projected duration is unacceptable, do not quietly reduce the
frozen scientific configuration. Either run on an appropriate GPU or document
and freeze a revised study before opening the test split.

## 12. Launch all currently orchestrated CPU simulations

**Run this only after the protocol is frozen, committed, validated and judged
practical from the pilot timing.**

```powershell
uv run --extra cpu python -m sra_optimization.cli campaign --config 'configs\confirmatory.json' --output 'artifacts'
```

The final console JSON must report `"status": "passed"` and
`"training_replicates": 10`. Then inspect the records:

```powershell
git status --short
Get-ChildItem -Path 'artifacts\confirmatory' -Recurse -Filter 'smoke_result.json'
Get-ChildItem -Path 'artifacts\confirmatory' -Recurse -Filter 'qa.json'
Get-ChildItem -Path 'artifacts\confirmatory' -Recurse -Filter 'manifest.json'
Get-ChildItem -Path 'artifacts\confirmatory' -Recurse -Filter '*.safetensors'
Get-ChildItem -Path 'artifacts\confirmatory' -Recurse -Filter '*.pdf'
```

If interrupted, preserve the partial output and rerun the affected deterministic
replicate in a new output root. Intermediate checkpoint resume is not supported.

## 13. Scope of “all simulations”

The campaign runs everything currently orchestrated by the rewrite: both
physical models, all six registered methods, 10 training seeds, nominal
evaluation, full patterns, statistics, figures, QA and archive checks.

It does not automatically execute every conditional scientific study. Sum-rate
(E11), landscape claims (E13), credible hardware/model mismatch (E14), and
other dedicated ablation/scaling grids need their own frozen configurations and
orchestration.

## 14. Switching back to the GPU profile

Because `.venv` contains one profile at a time, follow
[`WINDOWS_CUDA_RUNBOOK.md`](WINDOWS_CUDA_RUNBOOK.md), remove only `.venv`, and
run `uv sync --extra cu128 --frozen`.

## Official references

- Official `uv` Windows installation:
  <https://docs.astral.sh/uv/getting-started/installation/>
- Official `uv` PyTorch CPU/CUDA profiles and conflicting extras:
  <https://docs.astral.sh/uv/guides/integration/pytorch/>
- Official PyTorch 2.8.0 CPU wheel command:
  <https://pytorch.org/get-started/previous-versions/>
