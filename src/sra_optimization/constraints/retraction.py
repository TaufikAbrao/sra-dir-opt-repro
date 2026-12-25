from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from sra_optimization.types import ModelKind, ModelLayout


@dataclass(frozen=True)
class ModelConstraints:
    amplitude_max: float = 0.15
    frequency_min: float = math.pi / 2
    frequency_max: float = 2 * math.pi
    sweep_max: float = math.pi / 6
    slope_max: float = 0.8
    energy_max: float = 0.16
    length_min: float = 0.25
    length_max: float = 0.75
    total_length: float = 1.0
    energy_quadrature: int = 64


def bounds(layout: ModelLayout, *, device: torch.device, dtype: torch.dtype, constraints: ModelConstraints = ModelConstraints()) -> tuple[torch.Tensor, torch.Tensor]:
    if layout.kind is ModelKind.TWO_SMM:
        lo_one = torch.tensor([-constraints.amplitude_max] * 2 + [constraints.frequency_min] * 2 + [-math.pi] * 2 + [-constraints.sweep_max], device=device, dtype=dtype)
        hi_one = torch.tensor([constraints.amplitude_max] * 2 + [constraints.frequency_max] * 2 + [math.pi] * 2 + [constraints.sweep_max], device=device, dtype=dtype)
        return lo_one.repeat(layout.tentacles), hi_one.repeat(layout.tentacles)
    lo_seg = torch.tensor([-constraints.amplitude_max, constraints.frequency_min, -math.pi, constraints.length_min, -constraints.sweep_max], device=device, dtype=dtype)
    hi_seg = torch.tensor([constraints.amplitude_max, constraints.frequency_max, math.pi, constraints.length_max, constraints.sweep_max], device=device, dtype=dtype)
    return lo_seg.repeat(layout.tentacles * layout.segments), hi_seg.repeat(layout.tentacles * layout.segments)


def _bounded_simplex(x: torch.Tensor, low: float, high: float, total: float) -> torch.Tensor:
    """Vectorized Euclidean projection of final axis onto a bounded simplex."""
    feasible = ((x >= low) & (x <= high)).all(dim=-1) & ((x.sum(dim=-1) - total).abs() <= 8 * torch.finfo(x.dtype).eps)
    left = (x - high).amin(dim=-1)
    right = (x - low).amax(dim=-1)
    for _ in range(64):
        mid = (left + right) / 2
        s = torch.clamp(x - mid[..., None], low, high).sum(dim=-1)
        left = torch.where(s > total, mid, left)
        right = torch.where(s > total, right, mid)
    projected = torch.clamp(x - ((left + right) / 2)[..., None], low, high)
    # One residual correction is exact to floating precision and preserves bounds.
    residual = total - projected.sum(dim=-1, keepdim=True)
    room = torch.where(residual >= 0, high - projected, projected - low)
    weights = room / room.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(x.dtype).tiny)
    projected = projected + residual * weights
    return torch.where(feasible[..., None], x, projected)


def energy_load(flat_params: torch.Tensor, layout: ModelLayout, constraints: ModelConstraints = ModelConstraints()) -> torch.Tensor:
    """Material-average squared axial slope, shape [...,M]."""
    p = flat_params.reshape(*flat_params.shape[:-1], *layout.structured_shape)
    q = (torch.arange(constraints.energy_quadrature, device=p.device, dtype=p.dtype) + 0.5) / constraints.energy_quadrature
    if layout.kind is ModelKind.TWO_SMM:
        a, v, ph = p[..., :, 0:2], p[..., :, 2:4], p[..., :, 4:6]
        dz = (a[..., None, :] * v[..., None, :] * torch.cos(v[..., None, :] * q[:, None] * constraints.total_length + ph[..., None, :])).sum(dim=-1)
        return dz.square().mean(dim=-1)
    a, v, ph, lengths = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    tau = lengths[..., None] * q
    dz2 = (a[..., None] * v[..., None] * torch.cos(v[..., None] * tau + ph[..., None])).square().mean(dim=-1)
    return (dz2 * lengths).sum(dim=-1) / constraints.total_length


def retract(flat_params: torch.Tensor, layout: ModelLayout, constraints: ModelConstraints = ModelConstraints()) -> torch.Tensor:
    """Deterministic feasibility retraction preserving arbitrary leading axes."""
    lo, hi = bounds(layout, device=flat_params.device, dtype=flat_params.dtype, constraints=constraints)
    midpoint = (lo + hi) / 2
    p = torch.where(torch.isfinite(flat_params), flat_params, midpoint)
    p = torch.maximum(torch.minimum(p, hi), lo)
    s = p.reshape(*p.shape[:-1], *layout.structured_shape)
    if layout.kind is ModelKind.SWMM:
        lengths = _bounded_simplex(s[..., 3], constraints.length_min, constraints.length_max, constraints.total_length)
        s = torch.cat((s[..., :3], lengths[..., None], s[..., 4:]), dim=-1)
    if layout.kind is ModelKind.TWO_SMM:
        slope = (s[..., :, 0:2].abs() * s[..., :, 2:4]).sum(dim=-1)
        scale_slope = torch.where(slope > constraints.slope_max, constraints.slope_max / slope, torch.ones_like(slope))
        amps = s[..., :, 0:2] * scale_slope[..., None]
        s = torch.cat((amps, s[..., :, 2:]), dim=-1)
    else:
        slope = s[..., 0].abs() * s[..., 1]
        scale_slope = torch.where(slope > constraints.slope_max, constraints.slope_max / slope, torch.ones_like(slope))
        a = s[..., 0] * scale_slope
        s = torch.cat((a[..., None], s[..., 1:]), dim=-1)
    p = s.reshape(*flat_params.shape[:-1], -1)
    load = energy_load(p, layout, constraints)
    energy_scale = torch.where(load > constraints.energy_max, torch.sqrt(constraints.energy_max / load), torch.ones_like(load))
    s = p.reshape(*p.shape[:-1], *layout.structured_shape)
    if layout.kind is ModelKind.TWO_SMM:
        amps = s[..., :, 0:2] * energy_scale[..., :, None]
        s = torch.cat((amps, s[..., :, 2:]), dim=-1)
    else:
        a = s[..., 0] * energy_scale[..., :, None]
        s = torch.cat((a[..., None], s[..., 1:]), dim=-1)
    return s.reshape(*flat_params.shape[:-1], -1)


def violations(flat_params: torch.Tensor, layout: ModelLayout, constraints: ModelConstraints = ModelConstraints()) -> dict[str, torch.Tensor]:
    p = flat_params.reshape(*flat_params.shape[:-1], *layout.structured_shape)
    lo, hi = bounds(layout, device=flat_params.device, dtype=flat_params.dtype, constraints=constraints)
    box = torch.maximum((lo - flat_params).clamp_min(0), (flat_params - hi).clamp_min(0)).amax(dim=-1)
    if layout.kind is ModelKind.TWO_SMM:
        slope = (p[..., :, 0:2].abs() * p[..., :, 2:4]).sum(dim=-1)
        length = torch.zeros_like(slope)
    else:
        slope = p[..., 0].abs() * p[..., 1]
        length = (p[..., 3].sum(dim=-1) - constraints.total_length).abs()
    return {
        "box": box,
        "slope": (slope - constraints.slope_max).clamp_min(0).amax(dim=-1),
        "energy": (energy_load(flat_params, layout, constraints) - constraints.energy_max).clamp_min(0).amax(dim=-1),
        "length": length.amax(dim=-1),
        "nonfinite": (~torch.isfinite(flat_params)).any(dim=-1).to(flat_params.dtype),
    }

