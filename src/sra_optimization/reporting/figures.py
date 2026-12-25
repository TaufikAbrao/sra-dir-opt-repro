from __future__ import annotations

import csv
import math
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pypdf import PdfReader


STYLE_VERSION = "publication-v1"
METHOD_LABELS = {
    "single_start_projected_spsa": "Single-start SPSA",
    "validation_optimized_multistart_projected_spsa": "Multi-start SPSA",
    "standalone_trained_encoder": "Encoder",
    "standalone_trained_encoder_plus_fixed_polish": "Encoder + polish",
    "du_spsa": "DU-SPSA",
    "du_spsa_plus_fixed_polish": "DU-SPSA + polish",
}
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]


def _style() -> None:
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.8})


def generate_nominal_figure(summary_csv: Path, output_pdf: Path) -> Path:
    """Plot only saved CSV; this module imports no physics/model package."""
    with summary_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or any(not float(r["mean_dbi"]) == float(r["mean_dbi"]) for r in rows):
        raise ValueError("summary contains no finite values")
    _style(); fig, ax = plt.subplots(figsize=(7.0, 3.2), constrained_layout=True)
    models = ["2smm", "swmm"]
    methods = list(METHOD_LABELS)
    width = 0.36
    for j, model in enumerate(models):
        subset = {r["method"]: r for r in rows if r["deformation_model"] == model}
        x = [i + (j - 0.5) * width for i in range(len(methods))]
        y = [float(subset[m]["mean_dbi"]) for m in methods]
        e = [1.96 * float(subset[m]["se_dbi"]) for m in methods]
        ax.bar(x, y, width, yerr=e, label=model.upper(), color="#4477AA" if j == 0 else "#EE6677", edgecolor="black", linewidth=0.5, capsize=2)
    ax.set_ylabel("Target directivity (dBi)")
    ax.set_xticks(range(len(methods)), [METHOD_LABELS[m] for m in methods], rotation=24, ha="right")
    ax.legend(ncols=2, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    png = output_pdf.with_suffix(".png")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.savefig(output_pdf, bbox_inches="tight")
        fig.savefig(png, dpi=200, bbox_inches="tight")
        if any("layout" in str(w.message).lower() for w in caught):
            raise RuntimeError("layout warning during figure generation")
    plt.close(fig)
    return output_pdf


def generate_full_sphere_figure(pattern_csv: Path, output_pdf: Path) -> Path:
    """Full-sphere comparison reconstructed exclusively from saved pattern CSV."""
    with pattern_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    selected = []
    for model in ("2smm", "swmm"):
        prefix = f"{model}:du_spsa_plus_fixed_polish:"
        ids = sorted({r["observation_id"] for r in rows if r["observation_id"].startswith(prefix)})
        if not ids: raise ValueError(f"missing saved full-sphere pattern for {model}")
        selected.append(ids[0])
    _style(); fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), subplot_kw={"projection": "mollweide"}, constrained_layout=True)
    for ax, obs, label in zip(axes, selected, ("2SMM", "SWMM"), strict=True):
        subset = [r for r in rows if r["observation_id"] == obs]
        lon = [((float(r["phi_rad"]) + math.pi) % (2 * math.pi)) - math.pi for r in subset]
        lat = [math.pi / 2 - float(r["theta_rad"]) for r in subset]
        values = [float(r["directivity_dbi"]) for r in subset]
        if not all(math.isfinite(v) for v in values): raise ValueError("nonfinite saved pattern")
        plot = ax.scatter(lon, lat, c=values, s=13, cmap="viridis", linewidths=0)
        ax.set_title(label); ax.grid(alpha=0.25)
    cbar = fig.colorbar(plot, ax=axes, orientation="horizontal", fraction=0.08, pad=0.12)
    cbar.set_label("Directivity (dBi)")
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always"); fig.savefig(output_pdf, bbox_inches="tight"); fig.savefig(output_pdf.with_suffix(".png"), dpi=200, bbox_inches="tight")
        if any("layout" in str(w.message).lower() for w in caught): raise RuntimeError("layout warning during pattern figure generation")
    plt.close(fig)
    return output_pdf


def _font_embedded(font: object) -> bool:
    obj = font.get_object()
    descriptor = obj.get("/FontDescriptor")
    if descriptor is None and obj.get("/DescendantFonts"):
        descendant = obj["/DescendantFonts"][0].get_object()
        descriptor = descendant.get("/FontDescriptor")
    if descriptor is None:
        return False
    desc = descriptor.get_object()
    return any(key in desc for key in ("/FontFile", "/FontFile2", "/FontFile3"))


def qa_pdf(path: Path, expected_labels: tuple[str, ...] = ()) -> dict[str, object]:
    reader = PdfReader(str(path))
    if len(reader.pages) != 1:
        raise ValueError("figure PDF must be exactly one page")
    page = reader.pages[0]
    box = page.mediabox
    if float(box.width) <= 0 or float(box.height) <= 0:
        raise ValueError("invalid PDF page bounds")
    text = page.extract_text() or ""
    normalize = lambda value: "".join(ch.lower() for ch in value if ch.isalnum())
    normalized_text = normalize(text)
    missing = [label for label in expected_labels if normalize(label) not in normalized_text]
    if missing:
        raise ValueError(f"missing expected PDF labels: {missing}")
    fonts = page["/Resources"].get_object().get("/Font", {}).get_object()
    if not fonts or not all(_font_embedded(font) for font in fonts.values()):
        raise ValueError("PDF contains an unembedded font")
    return {"path": str(path), "pages": 1, "width_points": float(box.width), "height_points": float(box.height), "fonts_embedded": True, "labels_checked": list(expected_labels)}


def make_contact_sheet(png_paths: list[Path], output_pdf: Path) -> Path:
    _style(); fig, axes = plt.subplots(len(png_paths), 1, figsize=(7.2, max(3.5, 3.5 * len(png_paths))), constrained_layout=True)
    if len(png_paths) == 1: axes = [axes]
    for ax, path in zip(axes, png_paths, strict=True):
        ax.imshow(plt.imread(path)); ax.set_title(path.stem, loc="left"); ax.axis("off")
    fig.savefig(output_pdf, bbox_inches="tight"); plt.close(fig)
    return output_pdf
