# Multi-campaign publication protocol

This protocol separates scientific claims that require retraining from cheap consumer analyses. The completed `publication_1day_cuda` campaign remains the primary confirmatory evidence and is never overwritten.

## Evidence program

| Stage | Evidence | Requires training | Main estimand | Publication role |
|---|---|---:|---|---|
| A | Existing confirmatory campaign | Complete | Paired method and model directivity contrasts | Primary result |
| B | Array scalability (E8/E9) | Yes | Directivity trend in dBi per antenna element | Scaling and irradiation evidence |
| C | Geometry-dependent SNR transfer (E11) | No | Paired MRT sum-rate versus SNR | System-level interpretation |
| D | Hardware performance (E10) | No | Warm latency, throughput, peak memory, objective evaluations | Computational cost |

## Stage B: array scalability and irradiation

- Fix five tentacles and sweep elements per tentacle `N = 2, 3, 4, 5, 6`, hence total antenna count `N_a = 10, 15, 20, 25, 30`.
- Retrain both 2SMM and SWMM at every size because the model parameterization changes with array size.
- Use five paired training seeds, 128 training directions, 64 validation directions, 128 held-out test directions, and 60 epochs.
- Retain all six optimization arms.
- Put the preregistered direction `(theta, phi) = (40.9, 183.9) degrees` at test index zero for comparable azimuth/elevation patterns at every size.
- Primary scaling estimand: training-seed distribution of the slope of held-out mean directivity (dBi per added element).
- Secondary estimands: common-direction directivity, half-power beamwidth, pointing error, beam efficiency, and flagged-pattern rate.
- Use training seed as the independent replication unit. Direction observations are paired repeated measures, not independent replicates.

This reduced design is intended to finish within one day on the target 8 GB GPU. It supports a resource-constrained scaling claim, not a new high-powered confirmatory claim.

## Stage C: system-level SNR transfer

- Consume immutable saved element positions from Stage B; do not train again.
- Use the common direction geometry (`direction_id = 0`) for the single-start, DU-SPSA, and DU-SPSA-plus-polish arms under both deformation models.
- Evaluate four equal-power MRT users under a geometry-dependent shared-path LOS channel.
- Generate 256 paired user scenarios with at least 15 degrees angular separation and reuse the exact scenarios for every method, model, seed, and array size.
- Sweep SNR from 0 to 20 dB in 2 dB increments.
- Primary contrast: DU-SPSA-plus-polish minus single-start sum rate at 20 dB.
- Secondary outputs: complete sum-rate curves, DU-SPSA comparisons, model contrasts, and rate scaling with `N_a`.
- Use a hierarchical paired bootstrap over training seeds and channel scenarios. Report the LOS scope explicitly; do not generalize to rich scattering without a separate sensitivity campaign.

The legacy i.i.d. per-element Rayleigh construction must not be used: independent circular fading can erase geometry through phase invariance.

## Stage D: computational performance

- Consume one frozen archive at every array size; do not retrain.
- Benchmark batch sizes 1, 8, and 32 with five warmups and twenty synchronized CUDA repetitions.
- Measure each method separately: encoder, DU-SPSA, DU-SPSA plus polish, single-start SPSA, and matched-budget multi-start SPSA.
- Report median and p95 latency, directions per second, peak CUDA allocated/reserved memory, and objective-evaluation count.
- Record GPU, driver-visible CUDA runtime, PyTorch, Python, dtype, and complete configuration in provenance.
- Keep end-to-end campaign duration separate from per-method timing because training, evaluation, plotting, file I/O, and archive validation are different costs.

## Release gates

Every publication artifact must have a clean Git source state, a frozen configuration, named seeds, dependency hash, parent manifest hashes, raw CSV data, derived statistics, and a finalized manifest. Failed or ambiguous pattern metrics remain in raw data with explicit flags; core directivity must be finite and positive.

Figures generated after the campaigns use exactly one graph per file, no title, large labels and ticks, unobstructed legends, generous spacing, and vector PDF/EPS output. Markdown tables are generated from aggregate CSV files, never copied by hand.

## Run order

After the implementation is committed and the GPU smoke test passes:

```text
.\.venv\Scripts\python -m sra_optimization.cli scalability --config configs\scalability_cuda.json --output artifacts
.\.venv\Scripts\python -m sra_optimization.cli snr-campaign --config configs\system_snr_cuda.json --parent <SCALABILITY_AGGREGATE_PATH> --output artifacts
.\.venv\Scripts\python -m sra_optimization.cli performance-campaign --config configs\performance_cuda.json --parent <SCALABILITY_AGGREGATE_PATH> --output artifacts
.\.venv\Scripts\python scripts\generate_multi_campaign_analysis.py --scaling <SCALABILITY_AGGREGATE_PATH> --snr <SNR_RUN_PATH> --performance <PERFORMANCE_RUN_PATH> --output multi_campaign_analysis
```

The SNR and performance consumers may be rerun independently with new frozen configurations while retaining explicit lineage to the same scaling aggregate.

Each command prints the path needed by the next command. Replace the angle-bracket placeholder with that printed path; do not type the angle brackets. If a scaling run stops after one or more finalized child runs, rerunning the same command reuses those finalized children and continues with the missing array-size/seed combinations.

During scalability execution, one JSON line is printed at each model and evaluation milestone. The `completed_jobs` field ranges from 1 to 25, and `estimated_remaining_seconds` is updated from completed fresh jobs. A finalized child is never recomputed when the identical command is resumed.
