import math
import pytest
import torch

from sra_optimization.geometry import angles_to_unit, sphere_grid
from sra_optimization.physics import directivity, directivity_dbi, sphere_quadrature_directivity


pytestmark = pytest.mark.unit


def test_direction_convention_and_unit_norm():
    theta = torch.tensor([0.0, math.pi / 2, math.pi / 2], dtype=torch.float64)
    phi = torch.tensor([1.2, 0.0, math.pi / 2], dtype=torch.float64)
    got = angles_to_unit(theta, phi)
    expected = torch.tensor([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=torch.float64)
    torch.testing.assert_close(got, expected, atol=1e-15, rtol=0)
    torch.testing.assert_close(got.norm(dim=-1), torch.ones(3, dtype=torch.float64))


def test_closed_form_directivity_references_and_translation():
    z = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    one = torch.zeros((1, 3), dtype=torch.float64)
    assert directivity(one, z).squeeze() == 1
    coincident = torch.zeros((4, 3), dtype=torch.float64)
    torch.testing.assert_close(directivity(coincident, z).squeeze(), torch.tensor(1.0, dtype=torch.float64))
    n = 6
    ula = torch.stack((torch.arange(n, dtype=torch.float64) / 2, torch.zeros(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64)), dim=-1)
    d = directivity(ula, z).squeeze()
    torch.testing.assert_close(d, torch.tensor(float(n), dtype=torch.float64), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(directivity_dbi(d), torch.tensor(10 * math.log10(n), dtype=torch.float64), atol=1e-12, rtol=0)
    shift = torch.tensor([2.7, -1.3, 0.8], dtype=torch.float64)
    torch.testing.assert_close(directivity(ula + shift, z), directivity(ula, z), atol=1e-12, rtol=1e-12)


def test_chunking_quadrature_and_collision_gradients():
    g = torch.Generator().manual_seed(4)
    positions = torch.randn((2, 5, 3), generator=g, dtype=torch.float64, requires_grad=True)
    directions = torch.randn((2, 3, 3), generator=g, dtype=torch.float64)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    full = directivity(positions, directions)
    chunked = directivity(positions, directions, chunk_size=2)
    torch.testing.assert_close(full, chunked, atol=1e-12, rtol=1e-12)
    full.sum().backward()
    assert torch.isfinite(positions.grad).all()
    colliding = torch.zeros((3, 3), dtype=torch.float64, requires_grad=True)
    directivity(colliding, directions[:1, :1]).sum().backward()
    assert torch.isfinite(colliding.grad).all()
    theta, phi, sphere, weights = sphere_grid(100, 200, device=torch.device("cpu"), dtype=torch.float64)
    target = directions[0, 0]
    closed = directivity(positions.detach()[0], target[None]).squeeze()
    oracle = sphere_quadrature_directivity(positions.detach()[0], target, sphere, weights)
    torch.testing.assert_close(closed, oracle, atol=3e-3, rtol=3e-3)

