from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors
from matplotlib.ticker import FormatStrFormatter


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
METHOD_STEMS = {
    "single_start_projected_spsa": "single_start_spsa",
    "validation_optimized_multistart_projected_spsa": "multi_start_spsa",
    "standalone_trained_encoder": "encoder",
    "standalone_trained_encoder_plus_fixed_polish": "encoder_polish",
    "du_spsa": "du_spsa",
    "du_spsa_plus_fixed_polish": "du_spsa_polish",
}
METHOD_ORDER = tuple(METHOD_LABELS)
MODEL_LABELS = {"2smm": "2SMM", "swmm": "SWMM"}
NA_COLORS = {10: "#0072B2", 15: "#E69F00", 20: "#009E73", 25: "#D55E00", 30: "#CC79A7"}
NA_MARKERS = {10: "o", 15: "s", 20: "^", 25: "D", 30: "P"}


def _style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 15, "axes.labelsize": 18,
        "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13,
        "axes.linewidth": 1.25, "lines.linewidth": 2.2, "lines.markersize": 7,
        "xtick.major.size": 6, "ytick.major.size": 6, "pdf.fonttype": 42,
        "ps.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.rstrip() + "\n", encoding="utf-8")


def _table(headers: list[str], rows: list[list[str]]) -> str:
    output = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    output.extend("| " + " | ".join(value.replace("|", "\\|") for value in row) + " |" for row in rows)
    return "\n".join(output)


def _save(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.08)
    fig.savefig(stem.with_suffix(".eps"), bbox_inches="tight", pad_inches=0.08)
    fig.savefig(stem.with_suffix(".png"), dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _new_figure() -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(11.5, 7.6))
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.14, top=0.80)
    ax.grid(True, color="0.87", linewidth=0.8)
    return fig, ax


def _scaling_figures(scaling: Path, figures: Path) -> None:
    rows = _read(scaling / "statistics" / "scaling_summary.csv")
    methods = ("single_start_projected_spsa", "validation_optimized_multistart_projected_spsa", "standalone_trained_encoder", "du_spsa", "du_spsa_plus_fixed_polish")
    markers = ("o", "s", "^", "D", "P")
    for model in ("2smm", "swmm"):
        fig, ax = _new_figure()
        for method, marker in zip(methods, markers, strict=True):
            selected = sorted((row for row in rows if row["deformation_model"] == model and row["method"] == method), key=lambda row: int(row["array_size"]))
            x = [int(row["array_size"]) for row in selected]
            y = [float(row["mean_directivity_dbi"]) for row in selected]
            low = [float(row["ci95_low_dbi"]) for row in selected]
            high = [float(row["ci95_high_dbi"]) for row in selected]
            ax.plot(x, y, marker=marker, color=METHOD_COLORS[method], label=METHOD_LABELS[method])
            ax.fill_between(x, low, high, color=METHOD_COLORS[method], alpha=0.10, linewidth=0)
        ax.set_xlabel(r"Number of antenna elements, $N_a$")
        ax.set_ylabel("Held-out directivity (dBi)")
        ax.set_xticks([10, 15, 20, 25, 30])
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=3, frameon=False, columnspacing=1.4, handlelength=2.2)
        _save(fig, figures / f"scaling_directivity_{model}")


def _pattern_accumulator(scaling: Path, array_sizes: set[int] | None = None) -> dict[tuple[int, str, int, int], list[float]]:
    index = json.loads((scaling / "campaign_run_index.json").read_text(encoding="utf-8"))
    accumulated: dict[tuple[int, str, int, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    for entry in index["runs"]:
        na = int(entry["array_size"])
        if array_sizes is not None and na not in array_sizes:
            continue
        for row in _read(Path(entry["run"]) / "raw" / "radiation_patterns.csv"):
            model, method, _, direction = row["observation_id"].split(":")
            if method != "du_spsa_plus_fixed_polish" or int(direction) != 0:
                continue
            key = (na, model, int(row["mu_index"]), int(row["phi_index"]))
            value = accumulated[key]
            value[0] += float(row["directivity_linear"])
            value[1] += 1
            value[2] = float(row["theta_rad"])
            value[3] = float(row["phi_rad"])
    return accumulated


def _irradiation_figures(scaling: Path, figures: Path) -> None:
    values = _pattern_accumulator(scaling)
    target_theta = math.radians(40.9); target_phi = math.radians(183.9)
    for model in ("2smm", "swmm"):
        model_keys = [key for key in values if key[1] == model]
        theta_indices = sorted({key[2] for key in model_keys})
        phi_indices = sorted({key[3] for key in model_keys})
        theta_index = min(theta_indices, key=lambda index: abs(values[next(key for key in model_keys if key[2] == index)][2] - target_theta))
        phi_index = min(phi_indices, key=lambda index: abs(values[next(key for key in model_keys if key[3] == index)][3] - target_phi))
        for cut, fixed_index in (("azimuth", theta_index), ("elevation", phi_index)):
            fig, ax = plt.subplots(figsize=(5.6, 4.25))
            fig.subplots_adjust(left=0.16, right=0.98, bottom=0.17, top=0.76)
            for na in (10, 15, 20, 25, 30):
                if cut == "azimuth":
                    selected = sorted(((key, value) for key, value in values.items() if key[0] == na and key[1] == model and key[2] == fixed_index), key=lambda item: item[0][3])
                    angle_deg = np.degrees([value[3] for _, value in selected])
                else:
                    selected = sorted(((key, value) for key, value in values.items() if key[0] == na and key[1] == model and key[3] == fixed_index), key=lambda item: item[0][2])
                    angle_deg = np.degrees([value[2] for _, value in selected])
                absolute_db = np.asarray([10 * math.log10(value[0] / value[1]) for _, value in selected])
                relative_db = np.maximum(absolute_db - np.max(absolute_db), -30.0)
                ax.plot(
                    angle_deg,
                    relative_db,
                    color=NA_COLORS[na],
                    marker=NA_MARKERS[na],
                    markevery=max(1, len(angle_deg) // 12),
                    linewidth=2.2,
                    markersize=5.5,
                    label=rf"$N_a={na}$",
                )
            if cut == "azimuth":
                ax.set_xlim(0.0, 360.0)
                ax.set_xticks(np.arange(0.0, 361.0, 60.0))
                ax.set_xlabel(r"Azimuth angle, $\phi$ (deg)", labelpad=8)
                ax.axvline(math.degrees(target_phi), color="0.30", linestyle=":", linewidth=1.5)
            else:
                ax.set_xlim(0.0, 180.0)
                ax.set_xticks(np.arange(0.0, 181.0, 30.0))
                ax.set_xlabel(r"Polar angle, $\theta$ (deg)", labelpad=8)
                ax.axvline(math.degrees(target_theta), color="0.30", linestyle=":", linewidth=1.5)
            ax.set_ylim(-30.0, 0.0)
            ax.set_yticks(np.arange(-30.0, 1.0, 5.0))
            ax.set_ylabel("Normalized directivity (dB)", labelpad=8)
            ax.tick_params(axis="both", labelsize=13)
            ax.grid(True, color="0.84", linewidth=0.8)
            ax.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1.02),
                ncols=5,
                frameon=False,
                columnspacing=0.8,
                handlelength=1.6,
                handletextpad=0.4,
                fontsize=11.5,
            )
            _save(fig, figures / f"irradiation_{cut}_{model}")


def _sphere_grid_from_archive(scaling: Path, array_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover the exact equal-solid-angle grid stored by the campaign."""
    index = json.loads((scaling / "campaign_run_index.json").read_text(encoding="utf-8"))
    entry = next(item for item in index["runs"] if int(item["array_size"]) == array_size)
    selected: dict[tuple[int, int], tuple[float, float]] = {}
    for row in _read(Path(entry["run"]) / "raw" / "radiation_patterns.csv"):
        model, method, _, direction = row["observation_id"].split(":")
        if model == "2smm" and method == "du_spsa_plus_fixed_polish" and int(direction) == 0:
            selected[(int(row["mu_index"]), int(row["phi_index"]))] = (
                float(row["theta_rad"]),
                float(row["phi_rad"]),
            )
    theta_indices = sorted({key[0] for key in selected})
    phi_indices = sorted({key[1] for key in selected})
    theta = np.asarray([selected[(index, phi_indices[0])][0] for index in theta_indices])
    phi = np.asarray([selected[(theta_indices[0], index)][1] for index in phi_indices])
    if len(selected) != len(theta) * len(phi):
        raise RuntimeError("archived full-sphere grid is incomplete")
    phi_grid, theta_grid = np.meshgrid(phi, theta)
    directions = np.column_stack((
        (np.sin(theta_grid) * np.cos(phi_grid)).ravel(),
        (np.sin(theta_grid) * np.sin(phi_grid)).ravel(),
        np.cos(theta_grid).ravel(),
    ))
    return theta, phi, directions


def _common_direction_positions(
    scaling: Path,
    array_size: int,
) -> tuple[dict[tuple[str, str, int], np.ndarray], list[int]]:
    """Load direction-zero saved positions for every model, method, and seed."""
    index = json.loads((scaling / "campaign_run_index.json").read_text(encoding="utf-8"))
    grouped: dict[tuple[str, str, int], list[tuple[int, float, float, float]]] = defaultdict(list)
    seeds: list[int] = []
    for entry in index["runs"]:
        if int(entry["array_size"]) != array_size:
            continue
        seed = int(entry["training_seed"])
        seeds.append(seed)
        for row in _read(Path(entry["run"]) / "raw" / "element_positions.csv"):
            model, method, archived_seed, direction = row["observation_id"].split(":")
            if int(direction) != 0:
                continue
            if int(archived_seed) != seed:
                raise RuntimeError("element-position seed does not match the campaign index")
            grouped[(model, method, seed)].append((
                int(row["element_index"]),
                float(row["x_lambda"]),
                float(row["y_lambda"]),
                float(row["z_lambda"]),
            ))
    expected = {(model, method, seed) for model in MODEL_LABELS for method in METHOD_ORDER for seed in seeds}
    if len(seeds) != 5 or set(grouped) != expected:
        raise RuntimeError("saved common-direction geometry does not cover two models, six methods, and five seeds")
    positions: dict[tuple[str, str, int], np.ndarray] = {}
    for key, rows in grouped.items():
        ordered = sorted(rows)
        if len(ordered) != array_size or [row[0] for row in ordered] != list(range(array_size)):
            raise RuntimeError(f"invalid archived element geometry for {key}")
        positions[key] = np.asarray([row[1:] for row in ordered], dtype=np.float64)
    return positions, seeds


def _directivity_from_positions(positions: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Reconstruct the same closed-form arbitrary-array directivity used by the campaign."""
    distances = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)
    denominator = float(np.sinc(2.0 * distances).sum())
    if not math.isfinite(denominator) or denominator <= 0:
        raise RuntimeError("nonpositive radiation denominator in archived geometry")
    phase = 2.0 * math.pi * directions @ positions.T
    array_factor = np.exp(1j * phase).sum(axis=1)
    directivity = np.abs(array_factor) ** 2 / denominator
    if not np.all(np.isfinite(directivity)) or np.any(directivity <= 0):
        raise RuntimeError("invalid reconstructed directivity surface")
    return directivity


def _remove_legacy_pattern_outputs(figures: Path) -> None:
    for stem in (
        "irradiation_full_sphere_map_2smm",
        "irradiation_full_sphere_map_swmm",
        "irradiation_sphere_2smm",
        "irradiation_sphere_swmm",
    ):
        for suffix in (".pdf", ".eps", ".png"):
            path = figures / f"{stem}{suffix}"
            if path.exists():
                path.unlink()


def _method_sphere_figures(scaling: Path, figures: Path, array_size: int = 30) -> dict[str, object]:
    """Reconstruct method-wise seed-averaged 3D surfaces from immutable saved positions."""
    _remove_legacy_pattern_outputs(figures)
    theta, phi, directions = _sphere_grid_from_archive(scaling, array_size)
    positions, seeds = _common_direction_positions(scaling, array_size)
    target_theta = math.radians(40.9)
    target_phi = math.radians(183.9)
    normalization = colors.Normalize(vmin=-30.0, vmax=0.0)
    colormap = plt.get_cmap("viridis")
    generated: list[str] = []

    for model in ("2smm", "swmm"):
        for method in METHOD_ORDER:
            power = np.mean(
                [_directivity_from_positions(positions[(model, method, seed)], directions) for seed in seeds],
                axis=0,
            ).reshape(len(theta), len(phi))
            theta_stride = slice(None, None, 2)
            phi_stride = slice(None, None, 3)
            theta_surface = theta[theta_stride]
            phi_surface = phi[phi_stride]
            power_surface = power[theta_stride, phi_stride]
            relative_surface_db = 10.0 * np.log10(power_surface / np.max(power))
            radius = np.sqrt(power_surface / np.max(power))
            phi_grid, theta_grid = np.meshgrid(phi_surface, theta_surface)
            x = radius * np.sin(theta_grid) * np.cos(phi_grid)
            y = radius * np.sin(theta_grid) * np.sin(phi_grid)
            z = radius * np.cos(theta_grid)

            fig = plt.figure(figsize=(6.4, 5.6))
            ax = fig.add_axes((0.18, 0.06, 0.74, 0.88), projection="3d")
            ax.plot_surface(
                x,
                y,
                z,
                facecolors=colormap(normalization(np.clip(relative_surface_db, -30.0, 0.0))),
                rstride=1,
                cstride=1,
                linewidth=0.0,
                antialiased=True,
                shade=False,
            )
            marker_radius = 1.08
            target_xyz = (
                marker_radius * math.sin(target_theta) * math.cos(target_phi),
                marker_radius * math.sin(target_theta) * math.sin(target_phi),
                marker_radius * math.cos(target_theta),
            )
            ax.scatter(
                *target_xyz,
                marker="*",
                s=190,
                color="white",
                edgecolor="black",
                linewidth=1.35,
                label="Target direction",
                depthshade=False,
            )
            ax.set_xlabel(r"$x/r_{\max}$", fontsize=22, labelpad=7)
            ax.set_ylabel(r"$y/r_{\max}$", fontsize=22, labelpad=7)
            ax.set_zlabel("")
            fig.text(0.985, 0.53, r"$z/r_{\max}$", fontsize=20, rotation=90, ha="right", va="center")
            ticks = np.linspace(-1.0, 1.0, 5)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_zticks(ticks)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_major_formatter(FormatStrFormatter("%.1f"))
                axis.pane.set_facecolor((0.98, 0.98, 0.98, 1.0))
                axis.pane.set_edgecolor((0.80, 0.80, 0.80, 1.0))
            ax.tick_params(axis="x", labelsize=18, pad=0)
            ax.tick_params(axis="y", labelsize=18, pad=0)
            ax.tick_params(axis="z", labelsize=18, pad=1)
            ax.set_xlim(-1.1, 1.1)
            ax.set_ylim(-1.1, 1.1)
            ax.set_zlim(-1.1, 1.1)
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=24, azim=-55)
            scalar_map = cm.ScalarMappable(norm=normalization, cmap=colormap)
            scalar_map.set_array([])
            colorbar_axis = fig.add_axes((0.035, 0.23, 0.028, 0.54))
            colorbar = fig.colorbar(scalar_map, cax=colorbar_axis, orientation="vertical")
            if colorbar.solids is not None:
                colorbar.solids.set_rasterized(False)
            colorbar.set_ticks(np.arange(-30, 1, 5))
            colorbar.set_label("Directivity (dB)", fontsize=19, labelpad=9)
            colorbar.ax.tick_params(labelsize=16, pad=3)
            colorbar.ax.yaxis.set_ticks_position("left")
            colorbar.ax.yaxis.set_label_position("left")
            stem = f"irradiation_sphere_{model}_{METHOD_STEMS[method]}"
            _save(fig, figures / stem)
            generated.append(stem)

    return {
        "source_aggregate": str(scaling.resolve()),
        "array_size": array_size,
        "direction_id": 0,
        "target_theta_deg": 40.9,
        "target_phi_deg": 183.9,
        "training_seeds": seeds,
        "models": list(MODEL_LABELS),
        "methods": list(METHOD_ORDER),
        "grid": {"theta_samples": len(theta), "phi_samples": len(phi)},
        "seed_aggregation": "arithmetic mean of linear directivity",
        "radial_quantity": "sqrt(D / max(D))",
        "color_quantity": "10*log10(D / max(D)), clipped to [-30, 0] dB",
        "colorbar_position": "left, vertical",
        "manuscript_composition": "six source figures per model grouped as LaTeX subfigures",
        "generated_stems": generated,
    }


def _snr_figures(snr: Path, figures: Path) -> None:
    rows = _read(snr / "statistics" / "sum_rate_curves.csv")
    for model in ("2smm", "swmm"):
        fig, ax = _new_figure()
        for method, linestyle in (("single_start_projected_spsa", "--"), ("du_spsa_plus_fixed_polish", "-")):
            for na in (10, 20, 30):
                selected = sorted((row for row in rows if row["deformation_model"] == model and row["method"] == method and int(row["array_size"]) == na), key=lambda row: float(row["snr_db"]))
                x = [float(row["snr_db"]) for row in selected]
                y = [float(row["mean_sum_rate_bits_per_s_hz"]) for row in selected]
                label = f"{METHOD_LABELS[method]}, $N_a={na}$"
                ax.plot(x, y, color=NA_COLORS[na], linestyle=linestyle, marker=NA_MARKERS[na], markevery=2, label=label)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel(r"Sum rate (bit s$^{-1}$ Hz$^{-1}$)")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=3, frameon=False, columnspacing=1.2, handlelength=2.3)
        _save(fig, figures / f"sum_rate_snr_{model}")


def _performance_figures(performance: Path, figures: Path) -> None:
    rows = _read(performance / "statistics" / "performance_summary.csv")
    for model in ("2smm", "swmm"):
        fig, ax = _new_figure()
        methods = ("standalone_trained_encoder", "du_spsa", "du_spsa_plus_fixed_polish", "single_start_projected_spsa", "validation_optimized_multistart_projected_spsa")
        for method, marker in zip(methods, ("o", "s", "^", "D", "P"), strict=True):
            selected = sorted((row for row in rows if row["deformation_model"] == model and row["method"] == method and int(row["batch_size"]) == 1), key=lambda row: int(row["array_size"]))
            ax.plot([int(row["array_size"]) for row in selected], [float(row["median_latency_ms"]) for row in selected], marker=marker, color=METHOD_COLORS[method], label=METHOD_LABELS[method])
        ax.set_xlabel(r"Number of antenna elements, $N_a$")
        ax.set_ylabel("Median latency per direction (ms)")
        ax.set_xticks([10, 15, 20, 25, 30])
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=3, frameon=False, columnspacing=1.3, handlelength=2.1)
        _save(fig, figures / f"latency_scaling_{model}")


def _tables(scaling: Path, snr: Path | None, performance: Path | None, output: Path) -> None:
    scaling_rows = _read(scaling / "statistics" / "common_direction_summary.csv")
    pattern_rows = _read(scaling / "statistics" / "scaling_pattern_summary.csv")
    patterns = {(int(row["array_size"]), row["deformation_model"], row["method"]): row for row in pattern_rows}
    selected = [row for row in scaling_rows if row["method"] == "du_spsa_plus_fixed_polish"]
    rows = []
    for row in selected:
        pattern = patterns[(int(row["array_size"]), row["deformation_model"], row["method"])]
        rows.append([row["array_size"], MODEL_LABELS[row["deformation_model"]], f"{float(row['mean_directivity_dbi']):.3f}", f"[{float(row['ci95_low_dbi']):.3f}, {float(row['ci95_high_dbi']):.3f}]", f"{float(pattern['mean_azimuth_hpbw_deg']):.2f}", f"{float(pattern['mean_elevation_hpbw_deg']):.2f}", f"{float(pattern['mean_beam_efficiency']):.3f}", f"{float(pattern['flagged_fraction']):.3f}", f"{float(row['mean_objective_evaluations']):.0f}"])
    _write(output / "TABLE_SCALABILITY.md", "# Array scalability at the common direction\n\n" + _table(["$N_a$", "Model", "Mean directivity (dBi)", "95% training-seed CI", "Az. HPBW (deg)", "El. HPBW (deg)", "Beam efficiency", "Flagged fraction", "Objective evaluations"], rows))
    runtime = _read(scaling / "statistics" / "runtime_summary.csv")
    runtime_rows = [[row["array_size"], MODEL_LABELS[row["deformation_model"]], f"{float(row['mean_preparation_training_archive_seconds']) / 60:.2f}", f"{float(row['mean_held_out_evaluation_seconds']) / 60:.2f}", f"{float(row['mean_total_model_seconds']) / 60:.2f}", row["training_seeds"]] for row in runtime]
    _write(output / "TABLE_SCALING_RUNTIME.md", "# Scaling campaign construction time\n\n" + _table(["$N_a$", "Model", "Preparation/training (min)", "Held-out evaluation (min)", "Total per model (min)", "Seeds"], runtime_rows))
    if snr is not None:
        contrast = _read(snr / "statistics" / "primary_snr_contrasts.csv")
        rows = [[row["array_size"], MODEL_LABELS[row["deformation_model"]], row["snr_db"], f"{float(row['mean_paired_gain_bits_per_s_hz']):.3f}", f"[{float(row['bootstrap_ci95_low']):.3f}, {float(row['bootstrap_ci95_high']):.3f}]", f"{float(row['probability_gain_positive']):.3f}"] for row in contrast]
        _write(output / "TABLE_SNR_TRANSFER.md", "# Paired geometry-dependent SNR transfer\n\n" + _table(["$N_a$", "Model", "SNR (dB)", "DU+polish gain", "Hierarchical 95% CI", "$P(gain>0)$"], rows))
    if performance is not None:
        perf = _read(performance / "statistics" / "performance_summary.csv")
        chosen = [row for row in perf if int(row["batch_size"]) == 1 and row["method"] in {"standalone_trained_encoder", "du_spsa", "du_spsa_plus_fixed_polish"}]
        rows = [[row["array_size"], MODEL_LABELS[row["deformation_model"]], METHOD_LABELS[row["method"]], f"{float(row['median_latency_ms']):.3f}", f"{float(row['p95_latency_ms']):.3f}", f"{int(row['peak_cuda_allocated_bytes']) / 2**20:.1f}", row["objective_evaluations_per_direction"]] for row in chosen]
        _write(output / "TABLE_PERFORMANCE.md", "# Hardware performance at batch size one\n\n" + _table(["$N_a$", "Model", "Method", "Median (ms)", "p95 (ms)", "Peak allocated (MiB)", "Objective evaluations"], rows))


def generate(scaling: Path, output: Path, snr: Path | None = None, performance: Path | None = None) -> Path:
    _style()
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    tables = output / "tables"
    _scaling_figures(scaling, figures)
    _irradiation_figures(scaling, figures)
    surface_manifest = _method_sphere_figures(scaling, figures)
    if snr is not None: _snr_figures(snr, figures)
    if performance is not None: _performance_figures(performance, figures)
    _tables(scaling, snr, performance, tables)
    _write(output / "irradiation_surface_manifest.json", json.dumps(surface_manifest, indent=2))
    _write(output / "README.md", "# Multi-campaign publication analysis\n\nEvery source figure contains exactly one graph, has no title, and is exported as vector PDF/EPS plus a PNG preview. The two-dimensional irradiation cuts use Cartesian angular axes. Each three-dimensional irradiation surface has a vertical color bar on the left so the source files remain compatible with compact LaTeX subfigure groups. Tables are generated directly from immutable aggregate CSV files. The twelve method-wise surfaces are deterministically reconstructed from the saved direction-zero element positions at $N_a=30$ and averaged over the same five training seeds in linear directivity. The exact sources, grid, seeds, normalization, and output stems are recorded in `irradiation_surface_manifest.json`.\n")
    return output


def _sync_paper_figures(analysis: Path, paper_figures: Path) -> None:
    paper_figures.mkdir(parents=True, exist_ok=True)
    _remove_legacy_pattern_outputs(paper_figures)
    for source in (analysis / "figures").iterdir():
        if source.suffix.lower() in {".pdf", ".eps", ".png"}:
            shutil.copy2(source, paper_figures / source.name)
    shutil.copy2(analysis / "irradiation_surface_manifest.json", paper_figures.parent / "irradiation_surface_manifest.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate one-graph publication figures and Markdown tables from the multi-campaign artifacts.")
    parser.add_argument("--scaling", type=Path, required=True)
    parser.add_argument("--snr", type=Path)
    parser.add_argument("--performance", type=Path)
    parser.add_argument("--output", type=Path, default=Path("multi_campaign_analysis"))
    parser.add_argument("--paper-figures", type=Path, help="Optional manuscript figure directory to synchronize after generation.")
    args = parser.parse_args()
    result = generate(args.scaling, args.output, args.snr, args.performance)
    if args.paper_figures is not None:
        _sync_paper_figures(result, args.paper_figures)
    print(json.dumps({"status": "passed", "output": str(result), "pdf_figures": len(list((result / 'figures').glob('*.pdf'))), "tables": len(list((result / 'tables').glob('*.md')))}))


if __name__ == "__main__":
    main()
