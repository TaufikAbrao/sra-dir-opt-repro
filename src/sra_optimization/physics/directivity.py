from __future__ import annotations

import math
import torch


def array_factor(positions: torch.Tensor, directions: torch.Tensor, *, k0: float = 2 * math.pi) -> torch.Tensor:
    """Equal-phase array factor for positions [...,N,3], directions [...,Q,3]."""
    phase = k0 * torch.einsum("...nc,...qc->...qn", positions, directions)
    return torch.polar(torch.ones_like(phase), phase).sum(dim=-1)


def _sinc_k_distance_squared(d2: torch.Tensor, k0: float) -> torch.Tensor:
    """Stable sinc(k sqrt(d2)), analytic at collisions and safe for gradients."""
    threshold = 64 * torch.finfo(d2.dtype).eps
    x2 = (k0 * k0) * d2
    series = 1 - x2 / 6 + x2.square() / 120
    safe_d2 = torch.where(d2 > threshold, d2, torch.full_like(d2, threshold))
    x = k0 * torch.sqrt(safe_d2)
    regular = torch.sin(x) / x
    return torch.where(d2 <= threshold, series, regular)


def radiation_denominator(positions: torch.Tensor, *, k0: float = 2 * math.pi, chunk_size: int | None = None) -> torch.Tensor:
    """Pairwise normalized radiated-power denominator with deterministic chunks."""
    n = positions.shape[-2]
    chunk = n if chunk_size is None else max(1, min(chunk_size, n))
    total = torch.zeros(positions.shape[:-2], device=positions.device, dtype=positions.dtype)
    all_idx = torch.arange(n, device=positions.device)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        block = positions[..., start:stop, None, :] - positions[..., None, :, :]
        d2 = block.square().sum(dim=-1)
        diag = all_idx[start:stop, None] == all_idx[None, :]
        terms = _sinc_k_distance_squared(torch.where(diag, torch.ones_like(d2), d2), k0)
        terms = torch.where(diag, torch.ones_like(terms), terms)
        total = total + terms.sum(dim=(-2, -1))
    return total


def directivity(positions: torch.Tensor, directions: torch.Tensor, *, k0: float = 2 * math.pi, chunk_size: int | None = None) -> torch.Tensor:
    """Normalized linear directivity, broadcasting leading batch axes."""
    af = array_factor(positions, directions, k0=k0)
    denominator = radiation_denominator(positions, k0=k0, chunk_size=chunk_size)
    return af.abs().square() / denominator[..., None]


def log_directivity(positions: torch.Tensor, directions: torch.Tensor, *, k0: float = 2 * math.pi, chunk_size: int | None = None) -> torch.Tensor:
    return torch.log(directivity(positions, directions, k0=k0, chunk_size=chunk_size))


def directivity_dbi(linear: torch.Tensor) -> torch.Tensor:
    return 10 * torch.log10(linear)


def sphere_quadrature_directivity(positions: torch.Tensor, target: torch.Tensor, sphere_directions: torch.Tensor, weights: torch.Tensor, *, k0: float = 2 * math.pi) -> torch.Tensor:
    """Independent numerical full-sphere normalization oracle."""
    flat_dirs = sphere_directions.reshape(-1, 3)
    flat_weights = weights.reshape(-1)
    target_af2 = array_factor(positions, target[..., None, :], k0=k0).abs().square().squeeze(-1)
    sphere_af2 = array_factor(positions, flat_dirs, k0=k0).abs().square()
    mean_power = (sphere_af2 * flat_weights).sum(dim=-1)
    return target_af2 / mean_power

