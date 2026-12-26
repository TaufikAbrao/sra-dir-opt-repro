# sra-optimization: budget-controlled directivity optimization for 2SMM and SWMM soft-robot-inspired apertures

[![DOI](https://zenodo.org/badge/1511914010.svg)](https://doi.org/10.5281/zenodo.25643411)

Reference implementation of the numerical study reported in

> R. M. Martins, W. de Souza Jr., B. F. Costa, J. C. Marinello Filho, T. Abrão, R. Demo Souza, S. Yan, and H. Pervaiz,
> "Budget-Controlled Directivity Optimization for Continuous and Segment-Wise Soft-Robot-Inspired Apertures,"
> *Frontiers in Communications and Networks* (Research Topic on Fluid Antenna Systems), manuscript 2020490.

The package implements the two deformation models (two-sinusoidal multi-mode, 2SMM; segment-wise multi-mode, SWMM), the equal-phase array-factor directivity objective, the shared feasibility retraction, and six optimizers evaluated under a common online budget of objective evaluations: single-start projected SPSA, four-start (validation-selected) projected SPSA, the learned direction encoder, encoder plus five canonical polish transitions, deep-unfolded SPSA (DU-SPSA, 21 learned layers), and DU-SPSA plus the same polish (79 evaluations).

## Contents

| Path | Description |
| --- | --- |
| `src/sra_optimization/geometry/` | 2SMM and SWMM kinematic models, target-direction sampling |
| `src/sra_optimization/physics/` | array-factor directivity, pattern metrics and ambiguity flag |
| `src/sra_optimization/constraints/` | bounds and the feasibility retraction `R` |
| `src/sra_optimization/optim/` | canonical projected SPSA |
| `src/sra_optimization/models/` | direction encoder and DU-SPSA (straight-through acceptance) |
| `src/sra_optimization/training/` | offline training loop |
| `src/sra_optimization/campaigns/` | primary, array-size, performance and (unused in the Frontiers paper) SNR campaigns |
| `src/sra_optimization/statistics/` | pilot planning and hierarchical paired bootstrap |
| `configs/publication_1day_cuda.json` | **primary campaign** of the paper: 2SMM and SWMM, 5 seeds, 256/128/512 directions, 100 epochs, 21 steps, eta 0.02, c 0.015, beta 0.7 |
| `configs/scalability_cuda.json` | **array-size campaign**: M = 5, N = 2..6, 128/64/128 directions, 60 epochs |
| `configs/confirmatory.json` | higher-precision alternative design (14 seeds, 2,048/512/2,496 directions); not the campaign reported |
| `tests/` | unit, integration, replay and smoke tests |
| `docs/` | model specification, multi-campaign protocol and the original step-by-step guides |

## Installation

Python 3.11 to 3.13 and PyTorch 2.8 are required.

```console
# CPU
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-cpu.txt
pip install -e .

# NVIDIA GPU (CUDA 12.8)
pip install -r requirements-gpu.txt
pip install -e .
```

Alternatively, with [uv](https://docs.astral.sh/uv/): `uv sync --extra cpu --frozen` or `uv sync --extra cu128 --frozen`.

## Verification

```console
python -m pytest -m "unit or smoke_cpu"          # fast; about 35 s on a laptop CPU
python -m sra_optimization.cli smoke --config configs/smoke.json --output artifacts
```

The smoke run is a tiny end-to-end pipeline and is not scientific evidence; its artifacts are marked non-publication.

## Reproducing the reported campaigns

The GPU commands below follow the paper. Runs are immutable and content-addressed: an existing run directory is reused only if its inputs are byte-identical.

```console
python scripts/check_confirmatory_memory.py --config configs/publication_1day_cuda.json
python -m sra_optimization.cli campaign --config configs/publication_1day_cuda.json --output artifacts

python scripts/check_confirmatory_memory.py --config configs/scalability_cuda.json
python -m sra_optimization.cli campaign --config configs/scalability_cuda.json --output artifacts
```

Wall-clock duration depends on the GPU; the primary campaign trains ten archives (five seeds x two models).

## Outputs

Each run directory contains:

| File | Content |
| --- | --- |
| `data/directions.csv` | training, validation and held-out target directions |
| `models/<model>/weights.safetensors` | trained archive (encoder and 21 unfolded layers) |
| `models/<model>/fixed_inference_perturbations.csv` | fixed Rademacher block reused at deployment |
| `models/<model>/training_history.csv`, `validation_predictions.csv` | training diagnostics |
| `raw/evaluation.csv` | per-observation target-direction directivity, evaluation counts |
| `raw/parameters.csv`, `raw/element_positions.csv` | optimized parameters and element positions |
| `raw/feasibility.csv` | complete constraint-violation vector of every reported solution |
| `raw/objective_traces.csv` | objective value at every online evaluation of every trajectory |
| `raw/radiation_patterns.csv`, `raw/pattern_metrics.csv` | sampled patterns; HPBW, sidelobe, ambiguity flag |
| `statistics/*.csv`, `figures/*.pdf` | summaries, contrasts and figures regenerated from the CSV files |

The paper reports only array-factor directivity for equal-phase isotropic point radiators.

## Data and code availability

The source code, configuration files and seeds in this repository regenerate every table and figure of the paper. The generated run directories (raw CSV files, trained archives and figures) are not versioned because of their size; they are written to `artifacts/`, which is ignored by Git, by the commands above.

## License

Released under the MIT License (see `LICENSE`).

## Contact

Taufik Abrão, Department of Electrical Engineering, Londrina State University (UEL) — taufik@uel.br
