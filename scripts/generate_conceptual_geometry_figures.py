from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GRAY = "#777777"
SEGMENT_COLORS = (BLUE, ORANGE)


def _style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 15,
        "axes.labelsize": 18,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "axes.linewidth": 1.25,
        "lines.linewidth": 2.6,
        "lines.markersize": 8,
        "xtick.major.size": 6,
        "ytick.major.size": 6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def _save(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.08)
    fig.savefig(stem.with_suffix(".eps"), bbox_inches="tight", pad_inches=0.08)
    fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _segment_curve(
    origin: np.ndarray,
    heading: float,
    length: float,
    amplitude: float,
    frequency: float,
    phase: float,
    samples: int = 301,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate one inextensible SWMM segment with deterministic trapezoidal integration."""
    tau = np.linspace(0.0, length, samples)
    axial_slope = amplitude * frequency * np.cos(frequency * tau + phase)
    if np.max(np.abs(axial_slope)) >= 1.0:
        raise ValueError("illustrative segment violates the inextensible slope condition")
    planar_slope = np.sqrt(1.0 - axial_slope**2)
    increments = 0.5 * (planar_slope[1:] + planar_slope[:-1]) * np.diff(tau)
    planar = np.concatenate(([0.0], np.cumsum(increments)))
    axial = amplitude * (np.sin(frequency * tau + phase) - np.sin(phase))
    curve = np.column_stack((
        origin[0] + planar * math.cos(heading),
        origin[1] + planar * math.sin(heading),
        origin[2] + axial,
    ))
    return tau, curve


def _point_on_curve(tau: np.ndarray, curve: np.ndarray, local_material: float) -> np.ndarray:
    return np.asarray([np.interp(local_material, tau, curve[:, axis]) for axis in range(3)])


def _new_cartesian(figsize: tuple[float, float] = (10.2, 6.8)) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.15, top=0.80)
    ax.grid(True, color="0.86", linewidth=0.85)
    return fig, ax


def _segment_partition(output: Path) -> None:
    lengths = (0.52, 0.48)
    amplitudes = (0.12, -0.10)
    frequencies = (math.pi, 1.5 * math.pi)
    phases = (0.15, -0.35)
    origin = np.zeros(3)
    curves: list[tuple[np.ndarray, np.ndarray]] = []
    for segment in range(2):
        tau, curve = _segment_curve(origin, 0.0, lengths[segment], amplitudes[segment], frequencies[segment], phases[segment])
        curves.append((tau, curve))
        origin = curve[-1]

    fig, ax = _new_cartesian()
    for segment, (_, curve) in enumerate(curves):
        ax.plot(curve[:, 0], curve[:, 2], color=SEGMENT_COLORS[segment], label=rf"Segment $s={segment + 1}$")
    joint = curves[0][1][-1]
    ax.scatter([0.0], [0.0], marker="s", s=120, color="black", zorder=5, label="Base anchor")
    ax.scatter([joint[0]], [joint[2]], s=110, facecolor="white", edgecolor="black", linewidth=1.8, zorder=6, label=r"$C^0$ joint")
    material = np.arange(1, 7) / 7.0
    for value in material:
        if value < lengths[0]:
            point = _point_on_curve(*curves[0], value)
            color = SEGMENT_COLORS[0]
        else:
            point = _point_on_curve(*curves[1], value - lengths[0])
            color = SEGMENT_COLORS[1]
        ax.scatter(point[0], point[2], marker="o", s=78, color=color, edgecolor="black", linewidth=0.9, zorder=5)
    ax.annotate(r"Accumulated endpoint", xy=(joint[0], joint[2]), xytext=(joint[0] - 0.18, joint[2] - 0.13), arrowprops={"arrowstyle": "->", "color": "black", "linewidth": 1.2})
    ax.set_xlabel(r"Planar projection, $u/\lambda$")
    ax.set_ylabel(r"Axial displacement, $z/\lambda$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=4, frameon=False, columnspacing=1.3, handlelength=2.0)
    _save(fig, output / "swmm_segment_partition")


def _bending_mode(output: Path) -> None:
    fig, ax = _new_cartesian()
    material = np.linspace(0.0, 1.0, 501)
    phase = 0.25
    cases = (
        (0.06, math.pi, BLUE, "-", r"$A=0.06\lambda$, $v=\pi/\lambda$"),
        (0.14, math.pi, ORANGE, "--", r"$A=0.14\lambda$, $v=\pi/\lambda$"),
        (0.06, 2 * math.pi, GREEN, "-.", r"$A=0.06\lambda$, $v=2\pi/\lambda$"),
        (0.14, 2 * math.pi, PURPLE, ":", r"$A=0.14\lambda$, $v=2\pi/\lambda$"),
    )
    for amplitude, frequency, color, linestyle, label in cases:
        axial = amplitude * (np.sin(frequency * material + phase) - math.sin(phase))
        ax.plot(material, axial, color=color, linestyle=linestyle, label=label)
    ax.axhline(0.0, color="0.55", linewidth=1.0)
    ax.set_xlabel(r"Local material coordinate, $\tau/L_{m,s}$")
    ax.set_ylabel(r"Axial displacement, $z/\lambda$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=2, frameon=False, columnspacing=1.5, handlelength=2.4)
    _save(fig, output / "swmm_bending_mode")


def _elongation_mode(output: Path) -> None:
    fig, ax = _new_cartesian()
    for length, color, linestyle in ((0.35, BLUE, "--"), (0.50, GREEN, "-"), (0.65, ORANGE, "-.")):
        _, curve = _segment_curve(np.zeros(3), 0.0, length, 0.12, 1.5 * math.pi, 0.2)
        ax.plot(curve[:, 0], curve[:, 2], color=color, linestyle=linestyle, label=rf"$L_{{m,s}}={length:.2f}\lambda$")
        ax.scatter(curve[-1, 0], curve[-1, 2], s=80, color=color, edgecolor="black", linewidth=0.8, zorder=4)
    ax.set_xlabel(r"Planar projection, $u/\lambda$")
    ax.set_ylabel(r"Axial displacement, $z/\lambda$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=3, frameon=False, columnspacing=1.6, handlelength=2.3)
    _save(fig, output / "swmm_elongation_mode")


def _sweeping_mode(output: Path) -> None:
    fig, ax = _new_cartesian((8.5, 7.5))
    for degrees, color, linestyle in ((-20, BLUE, "--"), (0, GREEN, "-"), (20, ORANGE, "-.")):
        heading = math.radians(degrees)
        _, curve = _segment_curve(np.zeros(3), heading, 0.65, 0.10, math.pi, 0.2)
        ax.plot(curve[:, 0], curve[:, 1], color=color, linestyle=linestyle, label=rf"$\omega_{{m,s}}={degrees:+d}^\circ$")
        ax.scatter(curve[-1, 0], curve[-1, 1], s=80, color=color, edgecolor="black", linewidth=0.8, zorder=4)
    ax.scatter([0.0], [0.0], marker="s", s=120, color="black", zorder=5, label="Segment origin")
    ax.set_xlabel(r"$x/\lambda$")
    ax.set_ylabel(r"$y/\lambda$")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=2, frameon=False, columnspacing=1.5, handlelength=2.2)
    _save(fig, output / "swmm_sweeping_mode")


def _illustrative_array() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    tentacles = 5
    elements_per_tentacle = 6
    first_lengths = np.asarray([0.45, 0.55, 0.50, 0.60, 0.40])
    amplitudes = np.asarray([
        [0.10, -0.08], [0.08, 0.11], [-0.09, 0.07], [0.12, -0.06], [-0.07, 0.10],
    ])
    frequencies = np.asarray([
        [math.pi, 1.5 * math.pi], [1.25 * math.pi, math.pi], [1.5 * math.pi, 1.25 * math.pi],
        [math.pi, 1.75 * math.pi], [1.75 * math.pi, math.pi],
    ])
    phases = np.asarray([
        [0.10, -0.30], [0.35, -0.10], [-0.20, 0.25], [0.15, -0.40], [-0.35, 0.20],
    ])
    incremental_sweeps = np.radians(np.asarray([
        [8.0, 12.0], [-10.0, 6.0], [14.0, -8.0], [-12.0, 15.0], [5.0, -15.0],
    ]))
    curves: list[dict[str, object]] = []
    points: list[dict[str, object]] = []
    material = np.arange(1, elements_per_tentacle + 1) / (elements_per_tentacle + 1)
    for tentacle in range(tentacles):
        lengths = (first_lengths[tentacle], 1.0 - first_lengths[tentacle])
        base_heading = 2.0 * math.pi * tentacle / tentacles
        origin = np.zeros(3)
        segment_curves: list[tuple[np.ndarray, np.ndarray]] = []
        heading = base_heading
        for segment in range(2):
            heading += incremental_sweeps[tentacle, segment]
            tau, curve = _segment_curve(
                origin,
                heading,
                lengths[segment],
                amplitudes[tentacle, segment],
                frequencies[tentacle, segment],
                phases[tentacle, segment],
            )
            segment_curves.append((tau, curve))
            curves.append({"tentacle": tentacle, "segment": segment, "tau": tau, "curve": curve, "base_heading": base_heading, "heading": heading})
            origin = curve[-1]
        for element, coordinate in enumerate(material):
            segment = 0 if coordinate < lengths[0] else 1
            local = coordinate if segment == 0 else coordinate - lengths[0]
            position = _point_on_curve(*segment_curves[segment], local)
            points.append({"tentacle": tentacle, "element": element, "segment": segment, "position": position})
    return curves, points


def _array_3d(output: Path, curves: list[dict[str, object]], points: list[dict[str, object]]) -> None:
    fig = plt.figure(figsize=(10.2, 8.7))
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.08, top=0.83)
    for item in curves:
        curve = item["curve"]
        segment = int(item["segment"])
        ax.plot(curve[:, 0], curve[:, 1], curve[:, 2], color=SEGMENT_COLORS[segment], linewidth=2.4)
    for segment, color in enumerate(SEGMENT_COLORS):
        selected = np.asarray([item["position"] for item in points if int(item["segment"]) == segment])
        ax.scatter(selected[:, 0], selected[:, 1], selected[:, 2], s=72, color=color, edgecolor="black", linewidth=0.7, depthshade=False)
    ax.scatter([0.0], [0.0], [0.0], marker="s", s=130, color="black", depthshade=False)
    ax.set_xlabel(r"$x/\lambda$", fontsize=19, labelpad=10)
    ax.set_ylabel(r"$y/\lambda$", fontsize=19, labelpad=10)
    ax.set_zlabel(r"$z/\lambda$", fontsize=19, labelpad=8)
    ax.tick_params(axis="x", labelsize=15, pad=1)
    ax.tick_params(axis="y", labelsize=15, pad=1)
    ax.tick_params(axis="z", labelsize=15, pad=2)
    ax.set_box_aspect((1.0, 1.0, 0.52))
    ax.view_init(elev=26, azim=-58)
    legend = [
        Line2D([0], [0], color=BLUE, linewidth=3, label=r"Segment $s=1$"),
        Line2D([0], [0], color=ORANGE, linewidth=3, label=r"Segment $s=2$"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="black", markersize=8, label="Radiators"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="black", markeredgecolor="black", markersize=8, label="Common base"),
    ]
    ax.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 1.03), ncols=4, frameon=False, columnspacing=1.3, handlelength=2.0)
    _save(fig, output / "swmm_array_3d")


def _array_topdown(output: Path, curves: list[dict[str, object]], points: list[dict[str, object]]) -> None:
    fig, ax = _new_cartesian((9.2, 8.2))
    for tentacle in range(5):
        base_heading = 2.0 * math.pi * tentacle / 5
        ax.plot([0.0, 1.08 * math.cos(base_heading)], [0.0, 1.08 * math.sin(base_heading)], color="0.65", linestyle=":", linewidth=1.2)
    for item in curves:
        curve = item["curve"]
        segment = int(item["segment"])
        ax.plot(curve[:, 0], curve[:, 1], color=SEGMENT_COLORS[segment], linewidth=2.5)
    for segment, color in enumerate(SEGMENT_COLORS):
        selected = np.asarray([item["position"] for item in points if int(item["segment"]) == segment])
        ax.scatter(selected[:, 0], selected[:, 1], s=72, color=color, edgecolor="black", linewidth=0.7, zorder=4)
    ax.scatter([0.0], [0.0], marker="s", s=130, color="black", zorder=5)
    first_segment = next(item for item in curves if int(item["tentacle"]) == 0 and int(item["segment"]) == 0)
    first_curve = first_segment["curve"]
    middle = first_curve[len(first_curve) // 2]
    ax.annotate(r"$L_{1,1}$", xy=(middle[0], middle[1]), xytext=(middle[0] - 0.04, middle[1] + 0.12), color=BLUE, fontsize=16)
    ax.annotate(r"$\omega_{1,1}$", xy=(first_curve[-1, 0], first_curve[-1, 1]), xytext=(0.62, 0.20), color=ORANGE, fontsize=16, arrowprops={"arrowstyle": "->", "color": ORANGE, "linewidth": 1.3})
    ax.set_xlabel(r"$x/\lambda$")
    ax.set_ylabel(r"$y/\lambda$")
    ax.set_aspect("equal", adjustable="box")
    legend = [
        Line2D([0], [0], color=BLUE, linewidth=3, label=r"Segment $s=1$"),
        Line2D([0], [0], color=ORANGE, linewidth=3, label=r"Segment $s=2$"),
        Line2D([0], [0], color="0.65", linestyle=":", linewidth=1.5, label="Nominal heading"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="black", markersize=8, label="Radiators"),
    ]
    ax.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=4, frameon=False, columnspacing=1.2, handlelength=2.0)
    _save(fig, output / "swmm_array_topdown")


def generate(output: Path) -> dict[str, object]:
    _style()
    output.mkdir(parents=True, exist_ok=True)
    _segment_partition(output)
    _bending_mode(output)
    _elongation_mode(output)
    _sweeping_mode(output)
    curves, points = _illustrative_array()
    _array_3d(output, curves, points)
    _array_topdown(output, curves, points)
    stems = [
        "swmm_segment_partition",
        "swmm_bending_mode",
        "swmm_elongation_mode",
        "swmm_sweeping_mode",
        "swmm_array_3d",
        "swmm_array_topdown",
    ]
    manifest = {
        "status": "passed",
        "output": str(output),
        "stems": stems,
        "formats": ["pdf", "eps", "png"],
        "tentacles": 5,
        "elements_per_tentacle": 6,
        "segments": 2,
        "material_attachment": "global fractions n/(N+1)",
        "titles_embedded": False,
        "graphs_per_figure": 1,
    }
    (output / "conceptual_geometry_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate standalone publication figures for the SWMM geometry schematics.")
    parser.add_argument("--output", type=Path, default=Path("results-rafael") / "figures")
    args = parser.parse_args()
    print(json.dumps(generate(args.output)))


if __name__ == "__main__":
    main()
