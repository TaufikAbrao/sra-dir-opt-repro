from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from sra_optimization.geometry import angles_to_unit, sphere_grid
from .directivity import directivity, directivity_dbi


@dataclass
class PatternResult:
    theta: torch.Tensor
    phi: torch.Tensor
    linear: torch.Tensor
    target_linear: torch.Tensor
    peak_linear: torch.Tensor
    pointing_error_deg: torch.Tensor
    azimuth_hpbw_deg: torch.Tensor
    elevation_hpbw_deg: torch.Tensor
    peak_sidelobe_db: torch.Tensor
    beam_efficiency: torch.Tensor
    malformed: torch.Tensor


def _circular_width(values: torch.Tensor, peak_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Grid-sample circular HPBW and ambiguity flag for one-dimensional batches."""
    n = values.shape[-1]
    threshold = values.amax(dim=-1, keepdim=True) / 2
    above = values >= threshold
    offsets = torch.arange(n, device=values.device)
    idx = (peak_index[..., None] + offsets) % n
    rotated = torch.gather(above, -1, idx)
    right = torch.cumprod(rotated.to(torch.int64), dim=-1).sum(dim=-1)
    idx_left = (peak_index[..., None] - offsets) % n
    rotated_left = torch.gather(above, -1, idx_left)
    left = torch.cumprod(rotated_left.to(torch.int64), dim=-1).sum(dim=-1)
    samples = (left + right - 1).clamp_max(n)
    malformed = samples >= n
    return samples.to(values.dtype) * (360.0 / n), malformed


def evaluate_pattern(positions: torch.Tensor, target: torch.Tensor, *, n_mu: int, n_phi: int, exclusion_degrees: float, chunk_size: int | None = None) -> PatternResult:
    """Dense equal-solid-angle full-sphere pattern and required metrics."""
    theta, phi, dirs, weights = sphere_grid(n_mu, n_phi, device=positions.device, dtype=positions.dtype)
    d = directivity(positions, dirs.reshape(-1, 3), chunk_size=chunk_size).reshape(*positions.shape[:-2], n_mu, n_phi)
    target_d = directivity(positions, target[..., None, :], chunk_size=chunk_size).squeeze(-1)
    flat = d.reshape(*d.shape[:-2], -1)
    peak, peak_idx = flat.max(dim=-1)
    peak_mu = peak_idx // n_phi
    peak_phi = peak_idx % n_phi
    peak_dir = dirs[peak_mu, peak_phi]
    dot = (peak_dir * target).sum(dim=-1).clamp(-1, 1)
    pointing = torch.rad2deg(torch.acos(dot))
    az_cut = torch.gather(d, -2, peak_mu[..., None, None].expand(*peak_mu.shape, 1, n_phi)).squeeze(-2)
    az_width, az_bad = _circular_width(az_cut, peak_phi)
    el_cut = torch.gather(d, -1, peak_phi[..., None, None].expand(*peak_phi.shape, n_mu, 1)).squeeze(-1)
    el_above = el_cut >= el_cut.amax(dim=-1, keepdim=True) / 2
    el_width = el_above.sum(dim=-1).to(d.dtype) * (180.0 / n_mu)
    el_bad = el_above.all(dim=-1)
    angular = torch.rad2deg(torch.acos(torch.einsum("...c,ijc->...ij", peak_dir, dirs).clamp(-1, 1)))
    outside = angular >= exclusion_degrees
    neg_inf = torch.full_like(d, -torch.inf)
    sidelobe = torch.where(outside, d, neg_inf).reshape(*flat.shape[:-1], -1).amax(dim=-1)
    psl = directivity_dbi(sidelobe / peak)
    beam_eff = (torch.where(~outside, d, torch.zeros_like(d)) * weights).sum(dim=(-2, -1)) / (d * weights).sum(dim=(-2, -1))
    malformed = az_bad | el_bad | (~torch.isfinite(psl)) | (outside.sum(dim=(-2, -1)) == 0)
    return PatternResult(theta, phi, d, target_d, peak, pointing, az_width, el_width, psl, beam_eff, malformed)
