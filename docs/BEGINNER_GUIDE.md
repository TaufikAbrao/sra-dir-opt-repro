# Beginner guide: reproduce and edit the manuscript

This guide assumes no previous experience with this repository. Follow only the section that matches what you want to do.

The local folder `results-rafael` is the manuscript package. In Overleaf, this is the folder named `Rafael`.

## 1. Choose your task

| Goal | What you need to do |
|---|---|
| Edit text, equations, captions, or tables | Edit `results-rafael/main.tex` or `Rafael/main.tex` in Overleaf. Do not rerun simulations. |
| Compile the existing manuscript | Compile `main.tex`. All figures and results are already present. |
| Recreate the figures from completed results | Install the Python environment and run the analysis commands in Section 7. |
| Change the scientific experiment | Edit the appropriate JSON configuration, rerun the campaigns, regenerate the analyses, and then update the paper. This is the slow path in Section 8. |

Most manuscript edits require only the first two rows.

## 2. Important files and folders

| Path | Purpose |
|---|---|
| `results-rafael/main.tex` | Authoritative LaTeX manuscript. |
| `results-rafael/main.pdf` | Latest compiled 12-page paper. |
| `results-rafael/figures` | Figures used directly by `main.tex`. |
| `results-rafael/COMMANDS.md` | Short copy-and-paste command reference. |
| `results-rafael/irradiation_surface_manifest.json` | Provenance for the three-dimensional irradiation surfaces. |
| `configs` | Frozen JSON files controlling each simulation campaign. |
| `artifacts` | Immutable campaign outputs, model archives, raw observations, and manifests. |
| `publication_analysis` | Primary confirmatory tables and figures. |
| `multi_campaign_analysis` | Scaling, SNR, performance, and irradiation analyses. |
| `scripts` | Figure generation, analysis, environment checks, and conceptual-panel extraction. |
| `src/sra_optimization` | Scientific implementation. Do not change it for ordinary paper editing. |

Do not manually edit anything inside `artifacts`. Those directories are the scientific record used to reproduce the paper.

## 3. The easiest workflow: edit in Overleaf

1. Open the folder named `Rafael` in the Overleaf project.
2. Open `main.tex`.
3. In the Overleaf menu, set `main.tex` as the main document if it is not already selected.
4. Use the pdfLaTeX compiler.
5. Click **Recompile**.
6. Confirm that the output has 12 pages and that no figure is replaced by an empty box.

You do not need Python, CUDA, PyTorch, or the campaign artifacts to edit and compile the existing manuscript in Overleaf. The required figure PDFs are already inside `Rafael/figures`.

### Revision color

Revised text is marked with:

```tex
\rmm{This text was added or changed by Rafael.}
```

The command is defined near the top of `main.tex`:

```tex
\newcommand{\rmm}[1]{{\color{teal}#1}}
```

Keep this definition while the professor needs to see the changes. To prepare a final black version later, change only that line to:

```tex
\newcommand{\rmm}[1]{#1}
```

Do not remove every `\rmm{}` block manually. Changing the single command is safer and reversible.

## 4. How to edit the paper safely

### Change normal text

Edit the sentence directly. If the change must remain highlighted, keep it inside `\rmm{...}`.

Braces must remain balanced. Every opening `{` requires a closing `}`. If Overleaf reports an error after a text edit, first check the paragraph you just changed for a missing brace.

### Add a section or subsection

```tex
\section{New Section}
\label{sec:new-section}

\subsection{New Subsection}
```

Refer to the section with:

```tex
Section~\ref{sec:new-section}
```

### Add or edit an equation

```tex
\begin{equation}
y = ax+b.
\label{eq:example}
\end{equation}
```

Refer to it with:

```tex
Equation~\eqref{eq:example}
```

Every equation label must be unique.

### Add or replace a figure

1. Export the graph as vector PDF and EPS.
2. Put the files in `results-rafael/figures` locally and `Rafael/figures` in Overleaf.
3. Use the PDF in the LaTeX manuscript.

```tex
\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/example.pdf}
\caption{Clear explanation of the plotted quantity, conditions, and units.}
\label{fig:example}
\end{figure}
```

Refer to it using IEEE style:

```tex
Fig.~\ref{fig:example}
```

Use `Figs.` for multiple figures. Do not type a figure number manually because LaTeX renumbers figures automatically.

The graph source must have no internal title, large readable labels and ticks, an unobstructed legend, adequate spacing, and no clipped content. Each standalone figure file must contain exactly one graph. LaTeX may group those files with `\subfloat` when a scientific comparison requires panels.

### Add or edit a table

IEEE table captions go above the table.

```tex
\begin{table}[t]
\centering
\caption{Example results.}
\label{tab:example}
\begin{tabular}{lc}
\toprule
Method & Value (dB) \\
\midrule
Method A & 1.234 \\
Method B & 2.345 \\
\bottomrule
\end{tabular}
\end{table}
```

Refer to it with `Table~\ref{tab:example}`. Keep the table to point estimates and physical or computational quantities. The detailed bootstrap diagnostics remain in the machine-readable campaign archives.

### Add a citation

Use the reference key in the text:

```tex
The method follows the SPSA formulation in \cite{Spall1992}.
```

Add a matching `\bibitem{...}` inside the `thebibliography` environment at the end of `main.tex`. Never leave a citation key without a matching bibliography entry.

### Change a numerical result

Do not change a reported number merely to make the narrative look better. First find the number in the generated CSV, JSON, or Markdown table. If the scientific configuration or source code changed, rerun the affected campaign and analysis before editing the manuscript.

The primary manuscript numbers come from the confirmatory aggregate. Scaling, SNR, irradiation, and timing numbers come from the separate multi-campaign outputs. These evidence families must not be mixed.

## 5. Compile locally without rerunning simulations

Open Windows Command Prompt in the repository root. If Tectonic is already installed and available on the command path, run:

```cmd
cd results-rafael
tectonic main.tex --keep-logs --keep-intermediates
cd ..
```

The output is `results-rafael/main.pdf`.

Expected result:

- 12 letter-size pages;
- no missing figures;
- no `??` references;
- no text or graph clipped at a page boundary;
- Appendix A before the references.

The Fontconfig message printed by the bundled Tectonic executable on this computer does not change the PDF. Underfull-box warnings are acceptable when no text is clipped. Undefined references, missing files, LaTeX errors, and overfull boxes must be fixed.

## 6. Create the Python environment only when figures or simulations must be regenerated

Use Python 3.13. Do not use Python 3.14 with the locked PyTorch 2.8.0 Windows environment.

Open Windows Command Prompt in the repository root.

### NVIDIA GPU environment

```cmd
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.\.venv\Scripts\python.exe scripts\check_gpu.py
```

The GPU check must report `GPU ready: True` and CUDA 12.8.

Run the short GPU test:

```cmd
.\.venv\Scripts\python.exe -m pytest -m smoke_cuda -q
```

### CPU-only environment

```cmd
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe scripts\check_cpu.py
```

The last CPU-check line must report `CPU environment ready: True`.

If `.venv` already works, do not recreate it. To remove only a broken virtual environment from Windows Command Prompt, use:

```cmd
rmdir /s /q .venv
```

This command deletes the replaceable Python environment. It does not delete source code, figures, or simulation results.

## 7. Reproduce the paper from the completed campaign results

This is the normal reproducibility workflow. It does not train new models.

### Step 1: regenerate the primary confirmatory analysis

```cmd
.\.venv\Scripts\python.exe scripts\generate_publication_analysis.py --aggregate "artifacts\publication_1day_cuda_aggregate\3a5b6973bfac4ea0\e95e10d1c241faa6\seed_161803" --output publication_analysis
```

The manuscript uses the primary directivity figures under simple lowercase names. Refresh them with:

```cmd
copy /Y publication_analysis\figures\FIG_DIRECTIVITY_2SMM.pdf results-rafael\figures\directivity_2smm.pdf
copy /Y publication_analysis\figures\FIG_DIRECTIVITY_2SMM.eps results-rafael\figures\directivity_2smm.eps
copy /Y publication_analysis\figures\FIG_DIRECTIVITY_SWMM.pdf results-rafael\figures\directivity_swmm.pdf
copy /Y publication_analysis\figures\FIG_DIRECTIVITY_SWMM.eps results-rafael\figures\directivity_swmm.eps
```

### Step 2: regenerate scaling, SNR, timing, and irradiation figures

```cmd
.\.venv\Scripts\python.exe scripts\generate_multi_campaign_analysis.py --scaling "artifacts\scalability_cuda_aggregate\29b34e759413636e\d93982172b74b5a8\seed_314159" --snr "artifacts\system_snr_cuda\4d909dd8c66ddc04\d93982172b74b5a8\seed_271828" --performance "artifacts\performance_cuda\cff94b39527e43ef\d93982172b74b5a8\seed_141421" --output multi_campaign_analysis --paper-figures results-rafael\figures
```

The `--paper-figures` option automatically copies the manuscript-ready files into `results-rafael/figures`.

### Step 3: recreate the conceptual panels if necessary

```cmd
.\.venv\Scripts\python.exe scripts\split_conceptual_geometry_panels.py
```

This extracts the six original vector panels used by Figs. 1 and 2. Their source files and crop boxes are recorded in `results-rafael/figures/conceptual_panels/conceptual_panel_manifest.json`.

### Step 4: compile the manuscript

```cmd
cd results-rafael
tectonic main.tex --keep-logs --keep-intermediates
cd ..
```

### Step 5: compare the result

Open `results-rafael/main.pdf`. Check every page, especially the directivity plots, irradiation cuts, SNR curves, timing plots, and three-dimensional surfaces. Regeneration should not change the reported values when the same archives and scripts are used.

## 8. Rerun the complete scientific program only after changing the experiment

This section can take many hours. The existing paper does not require these campaigns to be rerun.

### Rules before launching a publication campaign

1. Commit the intended source and configuration changes.
2. Confirm that `git status --short` prints nothing.
3. Run the GPU smoke test.
4. Do not edit the repository while a publication campaign is running.
5. Keep Windows awake and keep the campaign terminal open.
6. Copy the final output path printed by every command. The next campaign uses that exact path.

### Primary one-day confirmatory campaign

```cmd
.\.venv\Scripts\python.exe scripts\check_confirmatory_memory.py --config configs\publication_1day_cuda.json
.\.venv\Scripts\python.exe -m sra_optimization.cli campaign --config configs\publication_1day_cuda.json --output artifacts
```

The final line must contain `"status": "passed"`, five training replicates, and an aggregate path.

### Scalability campaign

```cmd
.\.venv\Scripts\python.exe -m sra_optimization.cli scalability --config configs\scalability_cuda.json --output artifacts
```

Copy the aggregate path from the final JSON. The currently finalized path is:

```text
artifacts\scalability_cuda_aggregate\29b34e759413636e\d93982172b74b5a8\seed_314159
```

### Geometry-dependent SNR campaign

```cmd
.\.venv\Scripts\python.exe -m sra_optimization.cli snr-campaign --config configs\system_snr_cuda.json --parent "artifacts\scalability_cuda_aggregate\29b34e759413636e\d93982172b74b5a8\seed_314159" --output artifacts
```

### Performance campaign

```cmd
.\.venv\Scripts\python.exe -m sra_optimization.cli performance-campaign --config configs\performance_cuda.json --parent "artifacts\scalability_cuda_aggregate\29b34e759413636e\d93982172b74b5a8\seed_314159" --output artifacts
```

If a new scalability run produces a different path, replace the example `--parent` path in both commands. Do not type a placeholder such as `SCALABILITY_AGGREGATE_PATH`; it is not a real folder.

After all campaigns pass, regenerate the analyses using the new printed paths as explained in Section 7. Then update the manuscript only where the generated evidence changed.

### Monitor the GPU

Open a second Command Prompt window and run:

```cmd
nvidia-smi -l 5
```

Press `Ctrl+C` in the monitoring window to stop monitoring. Do not press it in the campaign window unless you intend to stop the campaign.

## 9. How to modify the plots

The publication plots are generated by:

- `scripts/generate_publication_analysis.py` for the primary confirmatory figures;
- `scripts/generate_multi_campaign_analysis.py` for scaling, SNR, timing, Cartesian cuts, and three-dimensional irradiation surfaces;
- `scripts/split_conceptual_geometry_panels.py` for the original conceptual panels.

Change plotting code rather than editing PDF or EPS files manually. After a plotting change:

1. Run the affected analysis script.
2. Confirm that PDF and EPS versions were produced.
3. Synchronize the outputs into `results-rafael/figures`.
4. Recompile `main.tex`.
5. Visually inspect every affected figure at IEEE column width.

Keep the following publication rules:

- no title inside a graph;
- one graph per standalone source file;
- large axis labels and tick labels;
- distinct, colorblind-friendly colors and distinguishable markers or line styles;
- legends must not cover important data;
- generous margins and no clipped ticks, markers, labels, or confidence intervals;
- vector PDF and EPS output;
- Cartesian axes for the two-dimensional irradiation cuts;
- left-side color bars and common camera/tick conventions for the three-dimensional surfaces.

## 10. Final manuscript checklist

Before sending the paper:

1. Compile `main.tex` from a clean copy of the `Rafael` folder.
2. Confirm that the PDF has 12 pages unless an intentional edit changed the length.
3. Search the PDF for `??`, `TODO`, `FIXME`, and placeholder path names.
4. Confirm that every citation, equation, table, section, and figure reference resolves.
5. Check that every variable is defined at first use or immediately afterward.
6. Check all table headings, units, decimal precision, and alignment.
7. Check every graph at normal reading size, not only while zoomed in.
8. Confirm that the appendix still explains the corrections and precedes the references.
9. Confirm that the abstract and conclusion make only claims supported by the archived campaigns.
10. Keep the `\rmm` color enabled until the professor approves the revision.

## 11. Common problems

### `ModuleNotFoundError: No module named 'torch'`

The active environment does not contain the requirements. Run the GPU or CPU installation commands in Section 6 using `.\.venv\Scripts\python.exe`.

### Windows blocks `.venv\Scripts\python.exe`

Install the signed Python 3.13 Windows installer from python.org, remove only `.venv`, and recreate it. Do not disable Windows security controls.

### CUDA is unavailable

Run:

```cmd
.\.venv\Scripts\python.exe scripts\check_gpu.py
```

If `GPU ready` is false, stop before running a CUDA campaign. Reinstall from `requirements-gpu.txt` in the same virtual environment.

### CUDA runs out of memory

Close other GPU applications, rerun the memory preflight, and use the frozen resource-constrained configurations. Do not silently change batch size, precision, sample count, or model dimensions in a publication campaign.

### A parent run has no finalized manifest

The `--parent` value is wrong. Use the exact aggregate path printed by the completed scalability command. Do not use the words `SCALABILITY_AGGREGATE_PATH` as a path.

### Overleaf cannot find a figure

Confirm that the file exists under `Rafael/figures`, that the spelling and capitalization match `\includegraphics`, and that `main.tex` is selected as the main document.

### A LaTeX edit breaks many later pages

The usual cause is a missing closing brace, `\end{...}`, or dollar sign. Undo the latest edit and reapply it in smaller pieces.

## 12. Safe rule for future work

Text-only change: edit `main.tex` and compile.

Plot-style change: edit the plotting script, regenerate figures, and compile.

Scientific-method or configuration change: rerun the affected campaigns, regenerate analyses, update the manuscript, and recheck every conclusion.

Never change a result in the paper without changing or verifying the evidence that produced it.
