# Manuscript commands

Run these commands from Windows Command Prompt. Begin in the repository root.

For explanations, editing examples, expected outputs, and troubleshooting, read `BEGINNER_GUIDE.md` first.

## Regenerate the primary confirmatory figures

```cmd
.\.venv\Scripts\python.exe scripts\generate_publication_analysis.py --aggregate "artifacts\publication_1day_cuda_aggregate\3a5b6973bfac4ea0\e95e10d1c241faa6\seed_161803" --output publication_analysis
copy /Y publication_analysis\figures\FIG_DIRECTIVITY_2SMM.pdf results-rafael\figures\directivity_2smm.pdf
copy /Y publication_analysis\figures\FIG_DIRECTIVITY_2SMM.eps results-rafael\figures\directivity_2smm.eps
copy /Y publication_analysis\figures\FIG_DIRECTIVITY_SWMM.pdf results-rafael\figures\directivity_swmm.pdf
copy /Y publication_analysis\figures\FIG_DIRECTIVITY_SWMM.eps results-rafael\figures\directivity_swmm.eps
```

## Regenerate all campaign-derived paper figures

```cmd
.\.venv\Scripts\python.exe scripts\generate_multi_campaign_analysis.py --scaling "artifacts\scalability_cuda_aggregate\29b34e759413636e\d93982172b74b5a8\seed_314159" --snr "artifacts\system_snr_cuda\4d909dd8c66ddc04\d93982172b74b5a8\seed_271828" --performance "artifacts\performance_cuda\cff94b39527e43ef\d93982172b74b5a8\seed_141421" --output multi_campaign_analysis --paper-figures results-rafael\figures
```

This command regenerates the scaling, SNR, timing, Cartesian irradiation-cut, and three-dimensional irradiation-surface figures. It exports the publication sources in PDF and EPS format and refreshes the reproducibility manifests.

## Re-extract the original conceptual panels

```cmd
.\.venv\Scripts\python.exe scripts\split_conceptual_geometry_panels.py
```

This command recreates the six independent vector panels used in Figures 1 and 2. The crop boxes and original source files are recorded in `results-rafael\figures\conceptual_panels\conceptual_panel_manifest.json`.

## Compile the manuscript

If Tectonic is available on the command path:

```cmd
cd results-rafael
tectonic main.tex --keep-logs --keep-intermediates
cd ..
```

The resulting manuscript is `results-rafael\main.pdf`. A regular LaTeX editor can compile `main.tex` directly with its IEEEtran workflow; no campaign must be rerun to compile the existing paper.

## Optional reconstructed geometry figures

These supporting figures are not used by the manuscript:

```cmd
.\.venv\Scripts\python.exe scripts\generate_conceptual_geometry_figures.py --output results-rafael\figures
```
