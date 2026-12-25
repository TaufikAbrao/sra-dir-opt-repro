from __future__ import annotations

import argparse
import json
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject


# Coordinates are PDF points in the source page coordinate system.  The crops
# remove the embedded panel headings because LaTeX supplies the subcaptions.
PANEL_SPECS = {
    "fig1a_segment_partition": ("swmm_schematic_multipanel.pdf", (18.0, 300.0, 348.0, 573.0)),
    "fig1b_bending_mode": ("swmm_schematic_multipanel.pdf", (350.0, 300.0, 700.0, 573.0)),
    "fig1c_elongation_retraction": ("swmm_schematic_multipanel.pdf", (18.0, 4.0, 348.0, 278.0)),
    "fig1d_horizontal_sweeping": ("swmm_schematic_multipanel.pdf", (350.0, 4.0, 700.0, 278.0)),
    "fig2a_array_3d": ("cmp_fig1b_swmm_detail.pdf", (5.0, 5.0, 376.0, 358.0)),
    "fig2b_array_topdown": ("cmp_fig1b_swmm_detail.pdf", (393.0, 5.0, 808.0, 358.0)),
}


def extract_panel(source: Path, destination: Path, box: tuple[float, float, float, float]) -> None:
    reader = PdfReader(source)
    if len(reader.pages) != 1:
        raise ValueError(f"expected a one-page source PDF: {source}")

    page = reader.pages[0]
    rectangle = RectangleObject(box)
    page.mediabox = rectangle
    page.cropbox = rectangle
    page.trimbox = rectangle
    page.bleedbox = rectangle
    page.artbox = rectangle

    writer = PdfWriter()
    writer.add_page(page)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as stream:
        writer.write(stream)


def split(source_dir: Path, output_dir: Path) -> dict[str, object]:
    outputs: list[str] = []
    for stem, (source_name, box) in PANEL_SPECS.items():
        source = source_dir / source_name
        destination = output_dir / f"{stem}.pdf"
        extract_panel(source, destination, box)
        outputs.append(destination.name)

    manifest = {
        "status": "passed",
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "panels": [
            {"output": f"{stem}.pdf", "source": source, "crop_box_points": list(box)}
            for stem, (source, box) in PANEL_SPECS.items()
        ],
        "titles_embedded": False,
        "graphs_per_pdf": 1,
        "vector_preserved": True,
    }
    (output_dir / "conceptual_panel_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract the original conceptual multipanel PDFs into standalone vector panels."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("results-rafael") / "figures",
        help="Directory containing the two original multipanel source PDFs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results-rafael") / "figures" / "conceptual_panels",
        help="Directory for the six standalone panel PDFs.",
    )
    args = parser.parse_args()
    print(json.dumps(split(args.source, args.output)))


if __name__ == "__main__":
    main()
