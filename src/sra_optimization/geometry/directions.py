from __future__ import annotations

import math
import torch


def angles_to_unit(theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Return [...,3] unit vectors; theta is polar and phi azimuth in radians."""
    st = torch.sin(theta)
    return torch.stack((st * torch.cos(phi), st * torch.sin(phi), torch.cos(theta)), dim=-1)


def sample_directions(count: int, *, generator: torch.Generator, device: torch.device, dtype: torch.dtype, upper_hemisphere: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Uniform-solid-angle samples using an explicit generator."""
    if count < 0:
        raise ValueError("count must be nonnegative")
    u = torch.rand((count, 2), generator=generator, device=device, dtype=dtype)
    mu = u[:, 0] if upper_hemisphere else 2 * u[:, 0] - 1
    theta = torch.acos(mu)
    phi = 2 * math.pi * u[:, 1]
    return theta, phi, angles_to_unit(theta, phi)


def sphere_grid(n_mu: int, n_phi: int, *, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Equal-solid-angle midpoint grid and normalized weights."""
    mu = -1 + (torch.arange(n_mu, device=device, dtype=dtype) + 0.5) * (2 / n_mu)
    phi = (torch.arange(n_phi, device=device, dtype=dtype) + 0.5) * (2 * math.pi / n_phi)
    mm, pp = torch.meshgrid(mu, phi, indexing="ij")
    theta = torch.acos(mm)
    directions = angles_to_unit(theta, pp)
    weights = torch.full((n_mu, n_phi), 1.0 / (n_mu * n_phi), device=device, dtype=dtype)
    return theta, pp, directions, weights

