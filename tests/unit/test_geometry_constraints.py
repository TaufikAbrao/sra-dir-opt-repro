import math
import pytest
import torch

from sra_optimization.constraints import energy_load, retract, violations
from sra_optimization.geometry import element_material_coordinates, element_positions, swmm_positions, two_smm_positions
from sra_optimization.physics import directivity
from sra_optimization.types import ModelKind, ModelLayout


pytestmark = pytest.mark.unit


def _undeformed(layout, dtype=torch.float64):
    if layout.kind is ModelKind.TWO_SMM:
        p = torch.zeros(layout.structured_shape, dtype=dtype)
        p[:, 2:4] = math.pi
    else:
        p = torch.zeros(layout.structured_shape, dtype=dtype)
        p[..., 1] = math.pi
        p[..., 3] = 1 / layout.segments
    return p.reshape(-1)


@pytest.mark.parametrize("kind", [ModelKind.TWO_SMM, ModelKind.SWMM])
def test_undeformed_common_material_placement(kind):
    layout = ModelLayout(kind, 3, 2)
    s = element_material_coordinates(5, device=torch.device("cpu"), dtype=torch.float64)
    pos = element_positions(_undeformed(layout), layout, s, quadrature_points=32).reshape(3, 5, 3)
    headings = torch.arange(3, dtype=torch.float64) * 2 * math.pi / 3
    expected = torch.stack((headings.cos()[:, None] * s, headings.sin()[:, None] * s, torch.zeros((3, 5), dtype=torch.float64)), dim=-1)
    torch.testing.assert_close(pos, expected, atol=1e-14, rtol=0)


def test_swmm_c0_joint_and_2smm_mode_permutation():
    sw = ModelLayout(ModelKind.SWMM, 1, 2)
    p = _undeformed(sw).reshape(1, 2, 5)
    p[0, 0, 0] = 0.04; p[0, 1, 0] = -0.03
    joint = torch.tensor([0.5], dtype=torch.float64)
    at_joint = swmm_positions(p, joint, quadrature_points=128)
    left = swmm_positions(p, torch.tensor([0.5 - 1e-9], dtype=torch.float64), quadrature_points=128)
    assert (at_joint - left).abs().amax() < 1e-8
    tw = ModelLayout(ModelKind.TWO_SMM, 1, 2)
    q = torch.tensor([[0.04, -0.02, 2.1, 4.2, 0.3, -0.8, 0.1]], dtype=torch.float64)
    swapped = q[:, [1, 0, 3, 2, 5, 4, 6]]
    s = torch.linspace(0.1, 0.9, 6, dtype=torch.float64)
    torch.testing.assert_close(two_smm_positions(q, s, quadrature_points=128), two_smm_positions(swapped, s, quadrature_points=128), atol=1e-14, rtol=0)


@pytest.mark.parametrize("kind", [ModelKind.TWO_SMM, ModelKind.SWMM])
def test_retraction_feasible_idempotent_and_finite_gradient(kind):
    layout = ModelLayout(kind, 2, 2)
    g = torch.Generator().manual_seed(7)
    raw = (100 * torch.randn((6, layout.parameter_count), generator=g, dtype=torch.float64)).requires_grad_()
    feasible = retract(raw, layout)
    twice = retract(feasible, layout)
    for value in violations(feasible, layout).values(): assert value.amax() < 2e-12
    torch.testing.assert_close(feasible, twice, atol=2e-12, rtol=0)
    assert (energy_load(feasible, layout) <= 0.16 + 2e-12).all()
    s = element_material_coordinates(3, device=torch.device("cpu"), dtype=torch.float64)
    pos = element_positions(feasible, layout, s, quadrature_points=32)
    target = torch.tensor([[[0.3, 0.4, math.sqrt(0.75)]]], dtype=torch.float64).expand(6, 1, 3)
    directivity(pos, target).sum().backward()
    assert torch.isfinite(raw.grad).all()


@pytest.mark.parametrize("kind", [ModelKind.TWO_SMM, ModelKind.SWMM])
def test_identity_on_feasible_input(kind):
    layout = ModelLayout(kind, 2, 2)
    p = _undeformed(layout).repeat(3, 1)
    out = retract(p, layout)
    assert torch.equal(out, p)

