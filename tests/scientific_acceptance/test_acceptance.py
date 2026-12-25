from __future__ import annotations

import math
from pathlib import Path
import pytest
import torch

from sra_optimization.constraints import retract, violations
from sra_optimization.geometry import element_material_coordinates, element_positions, sphere_grid
from sra_optimization.physics import directivity, sphere_quadrature_directivity
from sra_optimization.types import ModelKind, ModelLayout


@pytest.mark.scientific_acceptance
def test_randomized_e0_acceptance():
    g = torch.Generator().manual_seed(909)
    direction = torch.randn((20, 3), generator=g, dtype=torch.float64); direction /= direction.norm(dim=-1, keepdim=True)
    for kind in (ModelKind.TWO_SMM, ModelKind.SWMM):
        layout = ModelLayout(kind, 3, 2)
        raw = torch.randn((20, layout.parameter_count), generator=g, dtype=torch.float64) * 3
        p = retract(raw, layout)
        assert max(float(v.amax()) for v in violations(p, layout).values()) < 3e-12
        material = element_material_coordinates(4, device=torch.device("cpu"), dtype=torch.float64)
        pos = element_positions(p, layout, material, quadrature_points=128)
        d = directivity(pos, direction[:, None, :]).squeeze(-1)
        assert torch.isfinite(d).all() and (d > 0).all()


@pytest.mark.scientific_acceptance
def test_no_universal_array_bound_or_legacy_factor_in_source():
    root = Path(__file__).resolve().parents[2] / "src"
    source = "\n".join(p.read_text(encoding="utf-8") for p in root.rglob("*.py"))
    assert "universal upper bound" not in source.lower()
    assert "4 * math.pi" not in source and "4*math.pi" not in source

