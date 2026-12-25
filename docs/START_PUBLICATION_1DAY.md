# One-day publication campaign (RTX 4060)

This is the frozen resource-constrained publication protocol. It retains both
deformation models, all six methods, independent training seeds, float64 CUDA
execution, confirmatory test directions, radiation-pattern metrics, figures,
fresh-process archive checks, and cross-seed hierarchical inference.

Its precision claim is narrower than the original high-precision protocol:

- 5 independent training seeds;
- 512 confirmatory test directions;
- 95% confidence intervals;
- target half-width: 0.35 dB;
- pilot-expected worst half-width: 0.331 dB;
- claims limited to the pilot-scale three-tentacle modeled array.

## 1. Check that the repository is clean

```console
git status --short
```

The command must print nothing.

## 2. Run the GPU and runtime preflight

```console
.\.venv\Scripts\python scripts\check_confirmatory_memory.py --config configs\publication_1day_cuda.json
```

Continue only if both models report `"status": "passed"`.

## 3. Launch the campaign

```console
.\.venv\Scripts\python -m sra_optimization.cli campaign --config configs\publication_1day_cuda.json --output artifacts
```

Keep the terminal open and prevent Windows from sleeping. Do not edit or commit
the repository while the campaign is running.

If a previous run from revision `69eb353` completed both trained models and then
stopped at the radiation-pattern release gate, launching this command again
automatically reuses those two immutable archives. Their source revision and
weight checksums are recorded in `models/reuse_audit.json`; training for that
replicate is not repeated.

An ambiguous half-power beam width or sidelobe measurement no longer discards a
valid directivity observation. It is retained with `failed=true`, and its count
and rate are reported in `statistics/pattern_quality_gate.json`. The campaign
still stops if core directivity is non-finite or non-positive.

The final JSON must report `"status": "passed"`,
`"training_replicates": 5`, and an `"aggregate"` path. The aggregate contains
the paired hierarchical contrasts, bootstrap confidence intervals, precision
assessment, pattern-quality summary, run index, provenance, test-access audit,
and file manifest.

## Progress check

Open a second terminal in the project folder and run:

```console
.\.venv\Scripts\python -c "from pathlib import Path; p=Path('artifacts/publication_1day_cuda'); print('models:',len(list(p.rglob('model_manifest.json'))),'/10'); print('replicates:',len(list(p.rglob('smoke_result.json'))),'/5')"
```

For live GPU activity:

```console
nvidia-smi -l 5
```

Press `Ctrl+C` only in the monitoring terminal to stop monitoring.
