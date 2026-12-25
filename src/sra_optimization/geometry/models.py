from __future__ import annotations

import math
import torch

from sra_optimization.types import ModelKind, ModelLayout


def element_material_coordinates(elements_per_tentacle: int, *, device: torch.device, dtype: torch.dtype, length: float = 1.0) -> torch.Tensor:
    """Interior global material coordinates [N] in wavelengths."""
    return length * (torch.arange(elements_per_tentacle, device=device, dtype=dtype) + 1) / (elements_per_tentacle + 1)


def _base_headings(tentacles: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.arange(tentacles, device=device, dtype=dtype) * (2 * math.pi / tentacles)


def two_smm_positions(params: torch.Tensor, material_s: torch.Tensor, *, quadrature_points: int) -> torch.Tensor:
    """Map [...,M,7] parameters and [N] material coordinates to [...,M,N,3]."""
    if params.shape[-1] != 7:
        raise ValueError("2SMM final parameter dimension must be 7")
    amp = params[..., :, 0:2]
    freq = params[..., :, 2:4]
    phase = params[..., :, 4:6]
    sweep = params[..., :, 6]
    s = material_s
    q = (torch.arange(quadrature_points, device=params.device, dtype=params.dtype) + 0.5) / quadrature_points
    tau = s[:, None] * q[None, :]
    arg = tau[..., None] * freq[..., :, None, None, :] + phase[..., :, None, None, :]
    dz = (amp[..., :, None, None, :] * freq[..., :, None, None, :] * torch.cos(arg)).sum(dim=-1)
    u = torch.sqrt(1 - dz.square()).mean(dim=-1) * s
    z = (amp[..., :, None, :] * (torch.sin(s[None, :, None] * freq[..., :, None, :] + phase[..., :, None, :]) - torch.sin(phase[..., :, None, :]))).sum(dim=-1)
    heading = _base_headings(params.shape[-2], device=params.device, dtype=params.dtype) + sweep
    x = u * torch.cos(heading)[..., :, None]
    y = u * torch.sin(heading)[..., :, None]
    return torch.stack((x, y, z), dim=-1)


def swmm_positions(params: torch.Tensor, material_s: torch.Tensor, *, quadrature_points: int) -> torch.Tensor:
    """Map articulated C0 SWMM [...,M,S,5] to [...,M,N,3] without element loops."""
    if params.shape[-1] != 5:
        raise ValueError("SWMM final parameter dimension must be 5")
    amp, freq, phase, lengths, sweep = (params[..., i] for i in range(5))
    cumulative = torch.cumsum(lengths, dim=-1)
    starts = cumulative - lengths
    s_view = material_s.view(*([1] * (params.ndim - 2)), 1, -1)
    seg_idx = (s_view >= cumulative[..., :, None]).sum(dim=-2).clamp_max(params.shape[-2] - 1)

    def gather_segment(x: torch.Tensor) -> torch.Tensor:
        return torch.gather(x, -1, seg_idx)

    a = gather_segment(amp)
    v = gather_segment(freq)
    ph = gather_segment(phase)
    local_s = s_view.squeeze(-2) - gather_segment(starts)
    q = (torch.arange(quadrature_points, device=params.device, dtype=params.dtype) + 0.5) / quadrature_points
    tau = local_s[..., None] * q
    dz = a[..., None] * v[..., None] * torch.cos(v[..., None] * tau + ph[..., None])
    local_u = torch.sqrt(1 - dz.square()).mean(dim=-1) * local_s
    local_z = a * (torch.sin(v * local_s + ph) - torch.sin(ph))

    headings = _base_headings(params.shape[-3], device=params.device, dtype=params.dtype)[..., None] + torch.cumsum(sweep, dim=-1)
    qfull = (torch.arange(quadrature_points, device=params.device, dtype=params.dtype) + 0.5) / quadrature_points
    tau_full = lengths[..., None] * qfull
    dz_full = amp[..., None] * freq[..., None] * torch.cos(freq[..., None] * tau_full + phase[..., None])
    full_u = torch.sqrt(1 - dz_full.square()).mean(dim=-1) * lengths
    full_z = amp * (torch.sin(freq * lengths + phase) - torch.sin(phase))
    dx = full_u * torch.cos(headings)
    dy = full_u * torch.sin(headings)
    endpoints = torch.stack((dx, dy, full_z), dim=-1)
    zero = torch.zeros_like(endpoints[..., :1, :])
    origins = torch.cat((zero, torch.cumsum(endpoints, dim=-2)[..., :-1, :]), dim=-2)
    origin_idx = seg_idx[..., None].expand(*seg_idx.shape, 3)
    origin = torch.gather(origins, -2, origin_idx)
    h = gather_segment(headings)
    local = torch.stack((local_u * torch.cos(h), local_u * torch.sin(h), local_z), dim=-1)
    return origin + local


def element_positions(flat_params: torch.Tensor, layout: ModelLayout, material_s: torch.Tensor, *, quadrature_points: int) -> torch.Tensor:
    structured = flat_params.reshape(*flat_params.shape[:-1], *layout.structured_shape)
    if layout.kind is ModelKind.TWO_SMM:
        pos = two_smm_positions(structured, material_s, quadrature_points=quadrature_points)
    else:
        pos = swmm_positions(structured, material_s, quadrature_points=quadrature_points)
    return pos.reshape(*pos.shape[:-3], -1, 3)
