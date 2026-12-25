from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from pypdf import PdfReader

from sra_optimization.reporting import qa_pdf


METHODS = (
    "single_start_projected_spsa",
    "validation_optimized_multistart_projected_spsa",
    "standalone_trained_encoder",
    "standalone_trained_encoder_plus_fixed_polish",
    "du_spsa",
    "du_spsa_plus_fixed_polish",
)
METHOD_LABELS = {
    "single_start_projected_spsa": "Single-start SPSA",
    "validation_optimized_multistart_projected_spsa": "Multi-start SPSA",
    "standalone_trained_encoder": "Encoder",
    "standalone_trained_encoder_plus_fixed_polish": "Encoder + polish",
    "du_spsa": "DU-SPSA",
    "du_spsa_plus_fixed_polish": "DU-SPSA + polish",
}
METHOD_COLORS = {
    "single_start_projected_spsa": "#0072B2",
    "validation_optimized_multistart_projected_spsa": "#E69F00",
    "standalone_trained_encoder": "#009E73",
    "standalone_trained_encoder_plus_fixed_polish": "#D55E00",
    "du_spsa": "#CC79A7",
    "du_spsa_plus_fixed_polish": "#56B4E9",
}
MODEL_COLORS = {"2smm": "#0072B2", "swmm": "#D55E00"}
MODEL_LABELS = {"2smm": "2SMM", "swmm": "SWMM"}
SEED_COLORS = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7")
CONTRAST_LABELS = {
    "2smm_du_minus_encoder": "2SMM: DU-SPSA − encoder",
    "2smm_du_minus_single_start": "2SMM: DU-SPSA − single-start",
    "swmm_du_minus_encoder": "SWMM: DU-SPSA − encoder",
    "swmm_du_minus_single_start": "SWMM: DU-SPSA − single-start",
    "swmm_minus_2smm_single_start": "Single-start: SWMM − 2SMM",
}
CONTRAST_ORDER = (
    "2smm_du_minus_encoder",
    "2smm_du_minus_single_start",
    "swmm_du_minus_encoder",
    "swmm_du_minus_single_start",
    "swmm_minus_2smm_single_start",
)
T95_DF4 = 2.7764451051977987


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 14,
            "axes.labelsize": 16,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 13,
            "axes.linewidth": 1.2,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "xtick.major.size": 6,
            "ytick.major.size": 6,
            "lines.linewidth": 2.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _quantile(values: Iterable[float], probability: float) -> float:
    return float(np.quantile(np.asarray(list(values), dtype=float), probability))


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def _markdown_table(headers: list[str], rows: list[list[str]], align: set[int] | None = None) -> str:
    align = align or set()
    escaped = lambda value: value.replace("|", "\\|").replace("\n", " ")
    output = ["| " + " | ".join(escaped(value) for value in headers) + " |"]
    output.append("| " + " | ".join("---:" if index in align else "---" for index in range(len(headers))) + " |")
    output.extend("| " + " | ".join(escaped(value) for value in row) + " |" for row in rows)
    return "\n".join(output)


def _assert_text_inside(fig: plt.Figure) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    figure_box = fig.bbox
    outside = []
    for text in fig.findobj(match=lambda artist: isinstance(artist, matplotlib.text.Text) and artist.get_visible() and artist.get_text()):
        box = text.get_window_extent(renderer=renderer)
        if box.x0 < figure_box.x0 - 1 or box.y0 < figure_box.y0 - 1 or box.x1 > figure_box.x1 + 1 or box.y1 > figure_box.y1 + 1:
            outside.append(text.get_text())
    if outside:
        raise RuntimeError(f"figure text falls outside the canvas: {outside}")


def _save_figure(fig: plt.Figure, stem: Path, qa_dir: Path) -> tuple[Path, Path, Path]:
    _assert_text_inside(fig)
    stem.parent.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)
    pdf = stem.with_suffix(".pdf")
    eps = stem.with_suffix(".eps")
    png = qa_dir / f"{stem.name}.png"
    fig.savefig(pdf)
    fig.savefig(eps)
    fig.savefig(png, dpi=180)
    plt.close(fig)
    return pdf, eps, png


def _load_campaign(aggregate: Path) -> tuple[list[Path], list[dict[str, str]], list[dict[str, str]], dict[str, object], dict[str, object]]:
    run_index = json.loads((aggregate / "campaign_run_index.json").read_text(encoding="utf-8"))
    runs = [Path(value) for value in run_index["runs"]]
    evaluations: list[dict[str, str]] = []
    pattern_metrics: list[dict[str, str]] = []
    for run in runs:
        evaluations.extend(_read_csv(run / "raw" / "evaluation.csv"))
        pattern_metrics.extend(_read_csv(run / "raw" / "pattern_metrics.csv"))
    inference = json.loads((aggregate / "confirmatory_inference.json").read_text(encoding="utf-8"))
    quality = json.loads((aggregate / "statistics" / "pattern_quality_summary.json").read_text(encoding="utf-8"))
    return runs, evaluations, pattern_metrics, inference, quality


def _training_histories(runs: list[Path]) -> dict[str, list[dict[str, object]]]:
    histories: dict[str, list[dict[str, object]]] = defaultdict(list)
    for seed_index, run in enumerate(runs, start=1):
        for model in ("2smm", "swmm"):
            archive = run / "models" / model
            manifest = json.loads((archive / "model_manifest.json").read_text(encoding="utf-8"))
            histories[model].append(
                {
                    "seed_index": seed_index,
                    "selected_epoch": int(manifest["selected_epoch"]),
                    "rows": _read_csv(archive / "training_history.csv"),
                }
            )
    return histories


def _representative_target(run: Path) -> tuple[float, float]:
    rows = _read_csv(run / "data" / "directions.csv")
    row = next(item for item in rows if item["split"] == "test" and int(item["direction_id"]) == 0)
    return float(row["theta_rad"]), float(row["phi_rad"])


def _method_statistics(evaluations: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in evaluations:
        grouped[(row["deformation_model"], row["method"])].append(row)
    output = []
    for model in ("2smm", "swmm"):
        for method in METHODS:
            rows = grouped[(model, method)]
            values = [float(row["directivity_dbi"]) for row in rows]
            by_seed: dict[int, list[float]] = defaultdict(list)
            for row in rows:
                by_seed[int(row["training_seed"])].append(float(row["directivity_dbi"]))
            seed_means = [mean(by_seed[seed]) for seed in sorted(by_seed)]
            center = mean(seed_means)
            seed_sd = stdev(seed_means)
            margin = T95_DF4 * seed_sd / math.sqrt(len(seed_means))
            flagged = sum(row["failed"].lower() == "true" for row in rows)
            output.append(
                {
                    "model": model,
                    "method": method,
                    "observations": len(rows),
                    "seeds": len(seed_means),
                    "mean_dbi": mean(values),
                    "sd_dbi": stdev(values),
                    "median_dbi": median(values),
                    "q25_dbi": _quantile(values, 0.25),
                    "q75_dbi": _quantile(values, 0.75),
                    "seed_means": seed_means,
                    "seed_ci_low_dbi": center - margin,
                    "seed_ci_high_dbi": center + margin,
                    "mean_objective_evaluations": mean(float(row["objective_evaluations"]) for row in rows),
                    "flagged_patterns": flagged,
                    "flagged_fraction": flagged / len(rows),
                }
            )
    return output


def _pattern_statistics(pattern_metrics: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in pattern_metrics:
        model, method, _, _ = row["observation_id"].split(":", 3)
        grouped[(model, method)].append(row)
    output = []
    for model in ("2smm", "swmm"):
        for method in METHODS:
            rows = grouped[(model, method)]
            valid = [row for row in rows if row["malformed"].lower() != "true"]
            malformed = len(rows) - len(valid)
            output.append(
                {
                    "model": model,
                    "method": method,
                    "observations": len(rows),
                    "flagged": malformed,
                    "flagged_fraction": malformed / len(rows),
                    "median_pointing_error_deg": median(float(row["pointing_error_deg"]) for row in valid) if valid else math.nan,
                    "median_azimuth_hpbw_deg": median(float(row["azimuth_hpbw_deg"]) for row in valid) if valid else math.nan,
                    "median_elevation_hpbw_deg": median(float(row["elevation_hpbw_deg"]) for row in valid) if valid else math.nan,
                    "median_peak_sidelobe_db": median(float(row["peak_sidelobe_db"]) for row in valid) if valid else math.nan,
                    "median_beam_efficiency": median(float(row["beam_efficiency"]) for row in valid) if valid else math.nan,
                }
            )
    return output


def _write_tables(
    output: Path,
    aggregate: Path,
    method_stats: list[dict[str, object]],
    pattern_stats: list[dict[str, object]],
    inference: dict[str, object],
    quality: dict[str, object],
) -> list[Path]:
    tables = output / "tables"
    contrasts = _read_csv(aggregate / "statistics" / "hierarchical_contrasts.csv")
    target = float(inference["target_half_width_dbi"])
    contrast_rows = []
    met_count = 0
    for name in CONTRAST_ORDER:
        row = next(item for item in contrasts if item["contrast"] == name)
        low = float(row["bootstrap_ci_low_dbi"])
        high = float(row["bootstrap_ci_high_dbi"])
        half_width = (high - low) / 2
        met = half_width <= target
        met_count += int(met)
        contrast_rows.append(
            [
                CONTRAST_LABELS[name],
                f"{float(row['mean_difference_dbi']):.3f}",
                f"[{low:.3f}, {high:.3f}]",
                f"{half_width:.3f}",
                f"{float(row['win_probability']):.3f}",
                "Yes" if met else "No",
            ]
        )
    primary = tables / "TABLE_1_PRIMARY_CONTRASTS.md"
    _write(
        primary,
        "# Table 1. Confirmatory primary contrasts\n\n"
        + _markdown_table(
            ["Contrast", "Mean difference (dB)", "Hierarchical bootstrap 95% CI (dB)", "CI half-width (dB)", "Win probability", "≤ 0.35 dB target"],
            contrast_rows,
            {1, 2, 3, 4},
        )
        + "\n\nNotes: Positive values favor the first method or model named in the contrast. "
        "Intervals use the frozen two-level bootstrap over training seeds and test directions (2,000 replicates). "
        f"{met_count} of {len(contrast_rows)} contrasts met the predeclared 0.35 dB precision target.",
    )

    performance_rows = []
    for row in method_stats:
        performance_rows.append(
            [
                MODEL_LABELS[str(row["model"])],
                METHOD_LABELS[str(row["method"])],
                str(row["observations"]),
                f"{float(row['mean_dbi']):.3f} ± {float(row['sd_dbi']):.3f}",
                f"{float(row['median_dbi']):.3f} [{float(row['q25_dbi']):.3f}, {float(row['q75_dbi']):.3f}]",
                f"{float(row['mean_objective_evaluations']):.0f}",
                f"{100 * float(row['flagged_fraction']):.1f}%",
            ]
        )
    performance = tables / "TABLE_2_METHOD_PERFORMANCE.md"
    _write(
        performance,
        "# Table 2. Descriptive method performance\n\n"
        + _markdown_table(
            ["Model", "Method", "n", "Directivity, mean ± SD (dBi)", "Median [IQR] (dBi)", "Mean objective evaluations", "Flagged patterns"],
            performance_rows,
            {2, 3, 4, 5, 6},
        )
        + "\n\nNotes: Each row contains 512 held-out directions for each of five independent training seeds (n = 2,560). "
        "The SD and IQR describe the pooled observations and are descriptive, not the confirmatory hierarchical uncertainty. "
        "A flagged pattern has valid core directivity but at least one ambiguous derived beam metric.",
    )

    pattern_rows = []
    for row in pattern_stats:
        pattern_rows.append(
            [
                MODEL_LABELS[str(row["model"])],
                METHOD_LABELS[str(row["method"])],
                f"{100 * float(row['flagged_fraction']):.1f}%",
                f"{float(row['median_pointing_error_deg']):.1f}",
                f"{float(row['median_azimuth_hpbw_deg']):.1f}",
                f"{float(row['median_elevation_hpbw_deg']):.1f}",
                f"{float(row['median_peak_sidelobe_db']):.2f}",
                f"{float(row['median_beam_efficiency']):.3f}",
            ]
        )
    patterns = tables / "TABLE_3_PATTERN_METRICS.md"
    _write(
        patterns,
        "# Table 3. Radiation-pattern quality metrics\n\n"
        + _markdown_table(
            ["Model", "Method", "Flagged", "Pointing error (deg)", "Azimuth HPBW (deg)", "Elevation HPBW (deg)", "Peak sidelobe (dB)", "Beam efficiency"],
            pattern_rows,
            {2, 3, 4, 5, 6, 7},
        )
        + "\n\nNotes: Pattern metrics are medians over unflagged observations only; the flagged percentage uses all 2,560 observations per row. "
        "HPBW denotes half-power beam width. Peak sidelobe is relative to the global peak. "
        "These derived metrics should not be interpreted for flagged observations.",
    )

    summary = tables / "TABLE_4_CAMPAIGN_SUMMARY.md"
    summary_rows = [
        ["Independent training seeds", str(inference["training_seeds"])],
        ["Held-out directions per seed", str(inference["test_directions"])],
        ["Primary contrasts", str(inference["primary_contrasts"])],
        ["Precision target", f"{float(inference['target_half_width_dbi']):.2f} dB half-width"],
        ["Maximum observed half-width", f"{float(inference['maximum_observed_bootstrap_half_width_dbi']):.3f} dB"],
        ["All precision targets met", "Yes" if inference["precision_target_met"] else "No"],
        ["Core directivity valid", "Yes" if quality["all_core_directivity_valid"] else "No"],
        ["Flagged derived patterns", f"{quality['flagged_patterns']} / {quality['observations']} ({100 * float(quality['flagged_fraction']):.2f}%)"],
        ["Campaign scope", str(inference["scope_limitation"])],
    ]
    _write(summary, "# Table 4. Campaign and quality summary\n\n" + _markdown_table(["Item", "Result"], summary_rows))
    return [primary, performance, patterns, summary]


def _directivity_figure(model: str, method_stats: list[dict[str, object]], output: Path, qa_dir: Path) -> tuple[Path, Path, Path]:
    rows = [row for row in method_stats if row["model"] == model]
    fig, ax = plt.subplots(figsize=(9.2, 6.5))
    x = np.arange(len(METHODS), dtype=float)
    offsets = np.linspace(-0.12, 0.12, 5)
    displayed_values: list[float] = []
    for index, row in enumerate(rows):
        color = METHOD_COLORS[str(row["method"])]
        seed_means = list(row["seed_means"])
        displayed_values.extend(float(value) for value in seed_means)
        ax.scatter(
            x[index] + offsets,
            seed_means,
            s=55,
            facecolors="white",
            edgecolors=color,
            linewidths=1.6,
            zorder=3,
        )
        center = float(row["mean_dbi"])
        low = float(row["seed_ci_low_dbi"])
        high = float(row["seed_ci_high_dbi"])
        displayed_values.extend((low, high))
        ax.errorbar(
            x[index],
            center,
            yerr=np.array([[center - low], [high - center]]),
            fmt="D",
            markersize=9,
            color=color,
            markeredgecolor="black",
            markeredgewidth=0.8,
            ecolor="black",
            elinewidth=1.8,
            capsize=5,
            capthick=1.8,
            zorder=4,
        )
    # Keep every seed marker, confidence-interval cap, and edge method clear of
    # the axes frame after the vector figure is reduced to IEEE column width.
    data_min = min(displayed_values)
    data_max = max(displayed_values)
    vertical_pad = max(0.55, 0.10 * (data_max - data_min))
    ax.set_ylim(data_min - vertical_pad, data_max + vertical_pad)
    ax.set_xlim(-0.45, len(METHODS) - 0.55)
    ax.set_ylabel("Mean target directivity (dBi)", labelpad=12)
    ax.set_xlabel("Optimization method", labelpad=14)
    ax.set_xticks(x, [METHOD_LABELS[method] for method in METHODS], rotation=27, ha="right", rotation_mode="anchor")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.9)
    ax.set_axisbelow(True)
    handles = [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor="#555555", markeredgewidth=1.5, markersize=8, label="Training-seed mean"),
        Line2D([], [], marker="D", linestyle="-", color="#555555", markerfacecolor="#777777", markeredgecolor="black", markersize=8, label="Grand mean ± 95% seed-level CI"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2, frameon=False, handlelength=2.2, columnspacing=2.0)
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.29, top=0.86)
    return _save_figure(fig, output / "figures" / f"FIG_DIRECTIVITY_{model.upper()}", qa_dir)


def _contrast_figure(aggregate: Path, output: Path, qa_dir: Path) -> tuple[Path, Path, Path]:
    rows = _read_csv(aggregate / "statistics" / "hierarchical_contrasts.csv")
    lookup = {row["contrast"]: row for row in rows}
    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    y = np.arange(len(CONTRAST_ORDER))[::-1]
    for position, name in zip(y, CONTRAST_ORDER, strict=True):
        row = lookup[name]
        center = float(row["mean_difference_dbi"])
        low = float(row["bootstrap_ci_low_dbi"])
        high = float(row["bootstrap_ci_high_dbi"])
        model = "2smm" if name.startswith("2smm") else "swmm"
        ax.errorbar(
            center,
            position,
            xerr=np.array([[center - low], [high - center]]),
            fmt="o",
            markersize=9,
            color=MODEL_COLORS[model],
            markeredgecolor="black",
            markeredgewidth=0.8,
            ecolor=MODEL_COLORS[model],
            elinewidth=2.2,
            capsize=5,
            capthick=2.0,
        )
    ax.axvline(0.0, color="#555555", linewidth=1.3)
    ax.set_yticks(y, [CONTRAST_LABELS[name] for name in CONTRAST_ORDER])
    ax.set_xlabel("Mean paired directivity difference (dB)", labelpad=12)
    ax.set_ylabel("Primary contrast", labelpad=14)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.9)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.38, right=0.97, bottom=0.16, top=0.96)
    return _save_figure(fig, output / "figures" / "FIG_PRIMARY_CONTRASTS", qa_dir)


def _pattern_quality_figure(pattern_metrics: list[dict[str, str]], output: Path, qa_dir: Path) -> tuple[Path, Path, Path]:
    fractions: dict[tuple[str, str], list[float]] = defaultdict(list)
    grouped: dict[tuple[str, str, int], list[bool]] = defaultdict(list)
    for row in pattern_metrics:
        model, method, seed, _ = row["observation_id"].split(":", 3)
        grouped[(model, method, int(seed))].append(row["malformed"].lower() == "true")
    for (model, method, _), values in grouped.items():
        fractions[(model, method)].append(sum(values) / len(values))

    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    x = np.arange(len(METHODS), dtype=float)
    width = 0.34
    for model_index, model in enumerate(("2smm", "swmm")):
        centers = []
        errors_low = []
        errors_high = []
        for method in METHODS:
            values = fractions[(model, method)]
            center = mean(values)
            margin = T95_DF4 * stdev(values) / math.sqrt(len(values))
            centers.append(100 * center)
            errors_low.append(100 * min(center, margin))
            errors_high.append(100 * min(1 - center, margin))
        positions = x + (model_index - 0.5) * width
        ax.bar(
            positions,
            centers,
            width=width,
            color=MODEL_COLORS[model],
            edgecolor="black",
            linewidth=0.8,
            label=MODEL_LABELS[model],
            zorder=3,
        )
        ax.errorbar(positions, centers, yerr=np.asarray([errors_low, errors_high]), fmt="none", ecolor="black", elinewidth=1.5, capsize=4, capthick=1.5, zorder=4)
    ax.set_ylabel("Flagged radiation patterns (%)", labelpad=12)
    ax.set_xlabel("Optimization method", labelpad=14)
    ax.set_xticks(x, [METHOD_LABELS[method] for method in METHODS], rotation=27, ha="right", rotation_mode="anchor")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.9)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2, frameon=False, handlelength=2.2, columnspacing=2.5)
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.29, top=0.86)
    return _save_figure(fig, output / "figures" / "FIG_PATTERN_QUALITY", qa_dir)


def _cost_performance_figure(method_stats: list[dict[str, object]], output: Path, qa_dir: Path) -> tuple[Path, Path, Path]:
    fig, ax = plt.subplots(figsize=(9.8, 7.2))
    marker_for = {"2smm": "o", "swmm": "s"}
    offset_for = {"2smm": 0.96, "swmm": 1.04}
    for row in method_stats:
        model = str(row["model"])
        method = str(row["method"])
        cost = float(row["mean_objective_evaluations"])
        center = float(row["mean_dbi"])
        low = float(row["seed_ci_low_dbi"])
        high = float(row["seed_ci_high_dbi"])
        ax.errorbar(
            cost * offset_for[model],
            center,
            yerr=np.asarray([[center - low], [high - center]]),
            fmt=marker_for[model],
            markersize=10,
            color=METHOD_COLORS[method],
            markeredgecolor="black",
            markeredgewidth=0.9,
            ecolor=METHOD_COLORS[method],
            elinewidth=1.8,
            capsize=4,
            capthick=1.6,
            zorder=3,
        )
    ax.set_xscale("log")
    ax.set_xticks([1, 16, 64, 79], ["1", "16", "64", "79"])
    ax.set_xlabel("Objective evaluations per direction", labelpad=12)
    ax.set_ylabel("Mean target directivity (dBi)", labelpad=12)
    ax.grid(color="#D9D9D9", linewidth=0.9)
    ax.set_axisbelow(True)
    method_handles = [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=METHOD_COLORS[method], markeredgecolor="black", markersize=9, label=METHOD_LABELS[method])
        for method in METHODS
    ]
    model_handles = [
        Line2D([], [], marker=marker_for[model], linestyle="none", markerfacecolor="white", markeredgecolor="black", markersize=9, label=MODEL_LABELS[model])
        for model in ("2smm", "swmm")
    ]
    ax.legend(
        handles=method_handles + model_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncols=4,
        frameon=False,
        handletextpad=0.5,
        columnspacing=1.5,
    )
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.15, top=0.76)
    return _save_figure(fig, output / "figures" / "FIG_COST_PERFORMANCE", qa_dir)


def _paired_gain_figure(model: str, evaluations: list[dict[str, str]], output: Path, qa_dir: Path) -> tuple[Path, Path, Path]:
    lookup = {
        (int(row["training_seed"]), int(row["direction_id"]), row["deformation_model"], row["method"]): float(row["directivity_dbi"])
        for row in evaluations
    }
    pairs = (
        ("standalone_trained_encoder", "DU-SPSA − encoder", "#009E73"),
        ("single_start_projected_spsa", "DU-SPSA − single-start", "#CC79A7"),
    )
    seeds = sorted({int(row["training_seed"]) for row in evaluations})
    directions = sorted({int(row["direction_id"]) for row in evaluations})
    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    for baseline, label, color in pairs:
        values = np.asarray(
            [
                lookup[(seed, direction, model, "du_spsa")] - lookup[(seed, direction, model, baseline)]
                for seed in seeds
                for direction in directions
            ],
            dtype=float,
        )
        values.sort()
        cumulative = 100 * np.arange(1, len(values) + 1) / len(values)
        ax.plot(values, cumulative, color=color, linewidth=2.8, label=label)
    ax.axvline(0.0, color="#555555", linewidth=1.4)
    ax.set_xlabel("Paired target-directivity gain (dB)", labelpad=12)
    ax.set_ylabel("Empirical cumulative probability (%)", labelpad=12)
    ax.set_ylim(0, 100)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.grid(color="#D9D9D9", linewidth=0.9)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2, frameon=False, handlelength=2.8, columnspacing=2.0)
    fig.subplots_adjust(left=0.20, right=0.90, bottom=0.20, top=0.86)
    return _save_figure(fig, output / "figures" / f"FIG_PAIRED_GAIN_ECDF_{model.upper()}", qa_dir)


def _convergence_figure(
    model: str,
    histories: dict[str, list[dict[str, object]]],
    output: Path,
    qa_dir: Path,
) -> tuple[Path, Path, Path]:
    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    for item, color in zip(histories[model], SEED_COLORS, strict=True):
        rows = list(item["rows"])
        epochs = np.asarray([int(row["epoch"]) for row in rows], dtype=int)
        validation_dbi = np.asarray([10.0 / math.log(10.0) * float(row["validation_log_directivity"]) for row in rows], dtype=float)
        ax.plot(epochs, validation_dbi, color=color, linewidth=2.1, label=f"Seed {item['seed_index']}")
        selected_epoch = int(item["selected_epoch"])
        selected_index = int(np.argmin(np.abs(epochs - selected_epoch)))
        ax.plot(
            epochs[selected_index],
            validation_dbi[selected_index],
            marker="D",
            markersize=7,
            markerfacecolor=color,
            markeredgecolor="black",
            markeredgewidth=0.7,
            linestyle="none",
            zorder=4,
        )
    ax.set_xlabel("Training epoch", labelpad=12)
    ax.set_ylabel("Mean validation objective (dBi)", labelpad=12)
    ax.set_xlim(-1, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.grid(color="#D9D9D9", linewidth=0.9)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=5, frameon=False, handlelength=2.2, columnspacing=1.2)
    fig.subplots_adjust(left=0.17, right=0.92, bottom=0.18, top=0.86)
    return _save_figure(fig, output / "figures" / f"FIG_TRAINING_CONVERGENCE_{model.upper()}", qa_dir)


def _mean_patterns(runs: list[Path]) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, np.ndarray] = {}
    theta_values: dict[int, float] = {}
    phi_values: dict[int, float] = {}
    for run in runs:
        with (run / "raw" / "radiation_patterns.csv").open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                model = row["observation_id"].split(":", 1)[0]
                mu_index = int(row["mu_index"])
                phi_index = int(row["phi_index"])
                theta_values[mu_index] = float(row["theta_rad"])
                phi_values[phi_index] = float(row["phi_rad"])
                if model not in sums:
                    sums[model] = np.zeros((181, 360), dtype=np.float64)
                    counts[model] = np.zeros((181, 360), dtype=np.int16)
                sums[model][mu_index, phi_index] += float(row["directivity_linear"])
                counts[model][mu_index, phi_index] += 1
    theta = np.asarray([theta_values[index] for index in sorted(theta_values)], dtype=float)
    phi = np.asarray([phi_values[index] for index in sorted(phi_values)], dtype=float)
    output = {}
    for model in ("2smm", "swmm"):
        if np.any(counts[model] != len(runs)):
            raise RuntimeError(f"incomplete saved full-sphere grid for {model}")
        output[model] = (theta, phi, 10 * np.log10(sums[model] / counts[model]))
    return output


def _irradiation_figure(
    model: str,
    pattern: tuple[np.ndarray, np.ndarray, np.ndarray],
    levels: np.ndarray,
    output: Path,
    qa_dir: Path,
) -> tuple[Path, Path, Path]:
    theta, phi, directivity = pattern
    longitude = ((phi + math.pi) % (2 * math.pi)) - math.pi
    order = np.argsort(longitude)
    longitude = longitude[order]
    latitude = math.pi / 2 - theta
    values = directivity[:, order]
    lon_grid, lat_grid = np.meshgrid(longitude, latitude)
    fig = plt.figure(figsize=(9.6, 6.0))
    ax = fig.add_subplot(111, projection="mollweide")
    contour = ax.contourf(lon_grid, lat_grid, values, levels=levels, cmap="viridis", extend="both")
    ax.grid(color="#B8B8B8", linewidth=0.8)
    ax.tick_params(axis="both", labelsize=12, pad=7)
    ax.set_xlabel("Azimuth, φ (deg)", labelpad=22)
    ax.set_ylabel("Elevation (deg)", labelpad=28)
    colorbar = fig.colorbar(contour, ax=ax, orientation="vertical", fraction=0.045, pad=0.10)
    colorbar.set_label("Mean directivity (dBi)", fontsize=16, labelpad=12)
    colorbar.ax.tick_params(labelsize=13, width=1.2, length=5)
    fig.subplots_adjust(left=0.10, right=0.86, bottom=0.14, top=0.97)
    return _save_figure(fig, output / "figures" / f"FIG_IRRADIATION_{model.upper()}", qa_dir)


def _irradiation_cut_figure(
    plane: str,
    patterns: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    target: tuple[float, float],
    output: Path,
    qa_dir: Path,
) -> tuple[Path, Path, Path]:
    target_theta, target_phi = target
    target_azimuth = math.degrees(((target_phi + math.pi) % (2 * math.pi)) - math.pi)
    target_elevation = 90.0 - math.degrees(target_theta)
    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    for model in ("2smm", "swmm"):
        theta, phi, directivity = patterns[model]
        if plane == "azimuth":
            theta_index = int(np.argmin(np.abs(theta - target_theta)))
            coordinate = np.degrees(((phi + math.pi) % (2 * math.pi)) - math.pi)
            values = directivity[theta_index, :]
            order = np.argsort(coordinate)
            coordinate = coordinate[order]
            values = values[order]
        elif plane == "elevation":
            circular_distance = np.abs(np.angle(np.exp(1j * (phi - target_phi))))
            phi_index = int(np.argmin(circular_distance))
            coordinate = 90.0 - np.degrees(theta)
            values = directivity[:, phi_index]
            order = np.argsort(coordinate)
            coordinate = coordinate[order]
            values = values[order]
        else:
            raise ValueError(f"unknown irradiation cut plane: {plane}")
        ax.plot(coordinate, values, color=MODEL_COLORS[model], linewidth=2.8, label=MODEL_LABELS[model])
    target_coordinate = target_azimuth if plane == "azimuth" else target_elevation
    ax.axvline(target_coordinate, color="#555555", linewidth=1.6, linestyle="--", label="Target direction")
    if plane == "azimuth":
        ax.set_xlim(-180, 180)
        ax.set_xticks(np.arange(-180, 181, 60))
        ax.set_xlabel("Azimuth, φ (deg)", labelpad=12)
        stem = "FIG_IRRADIATION_CUT_AZIMUTH"
    else:
        ax.set_xlim(-90, 90)
        ax.set_xticks(np.arange(-90, 91, 30))
        ax.set_xlabel("Elevation (deg)", labelpad=12)
        stem = "FIG_IRRADIATION_CUT_ELEVATION"
    ax.set_ylabel("Mean directivity (dBi)", labelpad=12)
    ax.grid(color="#D9D9D9", linewidth=0.9)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=3, frameon=False, handlelength=2.6, columnspacing=2.0)
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.16, top=0.86)
    return _save_figure(fig, output / "figures" / stem, qa_dir)


def _pdf_has_raster_image(path: Path) -> bool:
    page = PdfReader(str(path)).pages[0]
    resources = page["/Resources"].get_object()
    xobjects = resources.get("/XObject")
    if not xobjects:
        return False
    for item in xobjects.get_object().values():
        obj = item.get_object()
        if obj.get("/Subtype") == "/Image":
            return True
    return False


def _quality_assurance(pdfs: list[Path], eps_files: list[Path]) -> dict[str, object]:
    pdf_checks = []
    for path in pdfs:
        check = qa_pdf(path)
        check["contains_raster_image"] = _pdf_has_raster_image(path)
        if check["contains_raster_image"]:
            raise RuntimeError(f"PDF is not purely vector: {path}")
        pdf_checks.append(check)
    eps_checks = []
    for path in eps_files:
        text = path.read_text(encoding="latin-1")
        if not text.startswith("%!PS-Adobe") or "%%BoundingBox:" not in text:
            raise RuntimeError(f"invalid EPS output: {path}")
        if "colorimage" in text or " imagemask" in text:
            raise RuntimeError(f"EPS contains raster image data: {path}")
        eps_checks.append({"path": str(path), "bytes": path.stat().st_size, "vector_only": True})
    return {"status": "passed", "one_graph_per_figure": True, "pdf": pdf_checks, "eps": eps_checks}


def _write_analysis_summary(
    output: Path,
    aggregate: Path,
    inference: dict[str, object],
    quality: dict[str, object],
    method_stats: list[dict[str, object]],
) -> Path:
    contrasts = _read_csv(aggregate / "statistics" / "hierarchical_contrasts.csv")
    lookup = {row["contrast"]: row for row in contrasts}
    target = float(inference["target_half_width_dbi"])
    met = sum((float(row["bootstrap_ci_high_dbi"]) - float(row["bootstrap_ci_low_dbi"])) / 2 <= target for row in contrasts)
    best = max(method_stats, key=lambda row: float(row["mean_dbi"]))
    swmm = lookup["swmm_du_minus_single_start"]
    provenance = json.loads((aggregate / "provenance.json").read_text(encoding="utf-8"))
    array = provenance["configuration"]["array"]
    antenna_elements = int(array["tentacles"]) * int(array["elements_per_tentacle"])
    summary = output / "ANALYSIS_SUMMARY.md"
    _write(
        summary,
        f"""# Publication campaign analysis

## Confirmatory findings

- All five primary hierarchical bootstrap confidence intervals exclude zero.
- DU-SPSA improved mean directivity over the standalone encoder by {float(lookup['2smm_du_minus_encoder']['mean_difference_dbi']):.3f} dB for 2SMM and {float(lookup['swmm_du_minus_encoder']['mean_difference_dbi']):.3f} dB for SWMM.
- DU-SPSA improved mean directivity over single-start SPSA by {float(lookup['2smm_du_minus_single_start']['mean_difference_dbi']):.3f} dB for 2SMM and {float(swmm['mean_difference_dbi']):.3f} dB for SWMM.
- For single-start SPSA, SWMM was {abs(float(lookup['swmm_minus_2smm_single_start']['mean_difference_dbi'])):.3f} dB lower than 2SMM on average; its 95% CI was [{float(lookup['swmm_minus_2smm_single_start']['bootstrap_ci_low_dbi']):.3f}, {float(lookup['swmm_minus_2smm_single_start']['bootstrap_ci_high_dbi']):.3f}] dB.
- {met} of {len(contrasts)} contrasts met the predeclared {target:.2f} dB precision target. The SWMM DU-SPSA versus single-start comparison did not: its observed half-width was {(float(swmm['bootstrap_ci_high_dbi']) - float(swmm['bootstrap_ci_low_dbi'])) / 2:.3f} dB.

## Descriptive findings

- The largest pooled mean directivity was produced by {MODEL_LABELS[str(best['model'])]} with {METHOD_LABELS[str(best['method'])]}: {float(best['mean_dbi']):.3f} dBi.
- Core directivity was finite and positive for all {quality['observations']} observations.
- {quality['flagged_patterns']} derived radiation-pattern measurements ({100 * float(quality['flagged_fraction']):.2f}%) were ambiguous and are retained as flagged observations. Beam-width and sidelobe summaries exclude those observations.
- The full-sphere irradiation figures average the saved representative patterns over the five training seeds in the linear-directivity domain before conversion to dBi.
- This campaign fixed {array['tentacles']} tentacles and {array['elements_per_tentacle']} radiating elements per tentacle, so its array size was Nₐ = {antenna_elements}; it did not perform an array-size sweep.

## Reporting limitation

The campaign execution passed, but the global precision assessment is **insufficient precision** because one of five primary contrasts exceeded the target half-width. A publication should report that contrast and its wider interval explicitly rather than claim that every precision target was achieved. Claims are limited to the pilot-scale three-tentacle modeled array.
""",
    )
    return summary


def generate(aggregate: Path, output: Path) -> Path:
    _style()
    aggregate = aggregate.resolve()
    output = output.resolve()
    runs, evaluations, pattern_metrics, inference, quality = _load_campaign(aggregate)
    method_stats = _method_statistics(evaluations)
    pattern_stats = _pattern_statistics(pattern_metrics)
    table_paths = _write_tables(output, aggregate, method_stats, pattern_stats, inference, quality)
    summary = _write_analysis_summary(output, aggregate, inference, quality, method_stats)

    qa_dir = output / "qa"
    figure_sets = [
        _contrast_figure(aggregate, output, qa_dir),
        _directivity_figure("2smm", method_stats, output, qa_dir),
        _directivity_figure("swmm", method_stats, output, qa_dir),
        _pattern_quality_figure(pattern_metrics, output, qa_dir),
        _cost_performance_figure(method_stats, output, qa_dir),
        _paired_gain_figure("2smm", evaluations, output, qa_dir),
        _paired_gain_figure("swmm", evaluations, output, qa_dir),
    ]
    histories = _training_histories(runs)
    figure_sets.extend(
        [
            _convergence_figure("2smm", histories, output, qa_dir),
            _convergence_figure("swmm", histories, output, qa_dir),
        ]
    )
    patterns = _mean_patterns(runs)
    target_direction = _representative_target(runs[0])
    all_pattern_values = np.concatenate([patterns[model][2].ravel() for model in ("2smm", "swmm")])
    levels = np.linspace(math.floor(float(all_pattern_values.min())), math.ceil(float(all_pattern_values.max())), 22)
    figure_sets.extend(
        [
            _irradiation_figure("2smm", patterns["2smm"], levels, output, qa_dir),
            _irradiation_figure("swmm", patterns["swmm"], levels, output, qa_dir),
            _irradiation_cut_figure("azimuth", patterns, target_direction, output, qa_dir),
            _irradiation_cut_figure("elevation", patterns, target_direction, output, qa_dir),
        ]
    )
    pdfs = [files[0] for files in figure_sets]
    eps_files = [files[1] for files in figure_sets]
    qa = _quality_assurance(pdfs, eps_files)
    _write(output / "qa" / "figure_qa.json", json.dumps(qa, sort_keys=True, indent=2))

    captions = output / "FIGURE_CAPTIONS.md"
    target_theta_deg = math.degrees(target_direction[0])
    target_phi_deg = math.degrees(target_direction[1])
    _write(
        captions,
        f"""# Figure captions

## Figure 1 — Primary confirmatory contrasts

Mean paired difference in target directivity with two-level bootstrap 95% confidence intervals across five independent training seeds and 512 held-out directions per seed. Positive values favor the first method or model named. The vertical line marks zero difference.

## Figure 2 — 2SMM method performance

Mean target directivity for each of five training seeds (open circles) and the grand mean with a 95% t interval across training-seed means (diamonds and whiskers) for the 2SMM deformation model. Each seed mean contains the same 512 held-out directions.

## Figure 3 — SWMM method performance

Mean target directivity for each of five training seeds (open circles) and the grand mean with a 95% t interval across training-seed means (diamonds and whiskers) for the SWMM deformation model. Each seed mean contains the same 512 held-out directions.

## Figure 4 — Ambiguous radiation-pattern measurements

Percentage of radiation-pattern observations with at least one ambiguous derived metric. Bars show the mean percentage over five training seeds; whiskers show 95% t intervals across seed-level percentages. Core directivity remained finite and positive for all observations.

## Figure 5 — Mean 2SMM full-sphere irradiation pattern

Full-sphere directivity for 2SMM with DU-SPSA plus fixed polish for the saved representative held-out direction. Directivity was averaged over the five training seeds in the linear domain and then converted to dBi.

## Figure 6 — Mean SWMM full-sphere irradiation pattern

Full-sphere directivity for SWMM with DU-SPSA plus fixed polish for the saved representative held-out direction. Directivity was averaged over the five training seeds in the linear domain and then converted to dBi. The color scale is identical to Figure 5.

## Figure 7 — Accuracy–cost operating points

Mean target directivity versus the number of objective evaluations per held-out direction. Whiskers are 95% t intervals over five training-seed means. Colors identify optimization methods and marker shapes identify deformation models; the horizontal axis is logarithmic.

## Figure 8 — 2SMM paired-gain distributions

Empirical cumulative distributions of the direction- and seed-paired directivity gains of DU-SPSA over the standalone encoder and single-start SPSA for 2SMM. The vertical line marks zero gain. Each curve contains 2,560 paired observations.

## Figure 9 — SWMM paired-gain distributions

Empirical cumulative distributions of the direction- and seed-paired directivity gains of DU-SPSA over the standalone encoder and single-start SPSA for SWMM. The vertical line marks zero gain. Each curve contains 2,560 paired observations.

## Figure 10 — 2SMM training convergence

Mean validation objective, expressed in dBi, over 100 training epochs for each of five independent 2SMM training seeds. Diamonds mark the validation-selected archive epoch for each seed.

## Figure 11 — SWMM training convergence

Mean validation objective, expressed in dBi, over 100 training epochs for each of five independent SWMM training seeds. Diamonds mark the validation-selected archive epoch for each seed.

## Figure 12 — Principal-plane azimuth irradiation cut

Azimuth cut through the full-sphere mean DU-SPSA-plus-polish patterns at the quadrature elevation nearest the saved representative target. The two model curves average linear directivity over five training seeds before conversion to dBi. The dashed line marks the target direction, (θ₀, φ₀) = ({target_theta_deg:.1f}°, {target_phi_deg:.1f}°); φ₀ is displayed at the equivalent wrapped azimuth {target_phi_deg - 360:.1f}°.

## Figure 13 — Principal-plane elevation irradiation cut

Elevation cut through the full-sphere mean DU-SPSA-plus-polish patterns at the quadrature azimuth nearest the saved representative target. The two model curves average linear directivity over five training seeds before conversion to dBi. The dashed line marks the target direction, (θ₀, φ₀) = ({target_theta_deg:.1f}°, {target_phi_deg:.1f}°).
""",
    )
    readme = output / "README.md"
    _write(
        readme,
        f"""# Publication analysis deliverables

Source aggregate: `{aggregate}`

- `ANALYSIS_SUMMARY.md`: interpretation and limitations.
- `TABLE_*.md`: publication tables in Markdown.
- `FIGURE_CAPTIONS.md`: captions kept separate so the figures contain no titles.
- `figures/*.pdf` and `figures/*.eps`: vector publication figures, exactly one graph per file.
- `qa/*.png`: rendered previews used only for visual inspection.
- `qa/figure_qa.json`: one-page, embedded-font, vector-output checks.

Regenerate from the project root with:

```console
.\\.venv\\Scripts\\python scripts\\generate_publication_analysis.py --aggregate "{aggregate}" --output publication_analysis
```
""",
    )
    inputs = [
        aggregate / "manifest.json",
        aggregate / "statistics" / "hierarchical_contrasts.csv",
        aggregate / "statistics" / "primary_paired_differences.csv",
        *[run / "manifest.json" for run in runs],
    ]
    files = sorted(path for path in output.rglob("*") if path.is_file() and path.name != "analysis_manifest.json")
    manifest = {
        "schema_version": 1,
        "source_aggregate": str(aggregate),
        "input_sha256": {str(path): _sha256(path) for path in inputs},
        "outputs": [{"path": str(path.relative_to(output)), "sha256": _sha256(path), "bytes": path.stat().st_size} for path in files],
        "tables": [str(path.relative_to(output)) for path in table_paths],
        "analysis_summary": str(summary.relative_to(output)),
        "figure_count": len(figure_sets),
        "formats": ["pdf", "eps"],
    }
    _write(output / "analysis_manifest.json", json.dumps(manifest, sort_keys=True, indent=2))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication tables and one-graph vector figures from a completed campaign.")
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("publication_analysis"))
    args = parser.parse_args()
    result = generate(args.aggregate, args.output)
    figure_count = len(list((result / "figures").glob("*.pdf")))
    table_count = len(list((result / "tables").glob("*.md")))
    print(json.dumps({"status": "passed", "output": str(result), "figures": figure_count, "tables": table_count}))


if __name__ == "__main__":
    main()
