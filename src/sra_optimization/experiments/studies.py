from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable
import torch

from sra_optimization.constraints import ModelConstraints, retract
from sra_optimization.geometry import element_positions
from sra_optimization.physics import directivity
from sra_optimization.types import ModelLayout


@dataclass(frozen=True)
class StudySchema:
    evidence_id: str
    factors: tuple[str, ...]
    raw_tables: tuple[str, ...]
    conditional: bool = False


STUDY_SCHEMAS = {
    "E0": StudySchema("E0", ("dtype", "device", "oracle_case"), ("validation.csv",)),
    "E1": StudySchema("E1", ("deformation_model", "method", "direction", "training_seed"), ("evaluation.csv", "parameters.csv", "element_positions.csv")),
    "E2": StudySchema("E2", ("objective_evaluations",), ("objective_traces.csv", "anytime_summary.csv")),
    "E3": StudySchema("E3", ("resource_matching", "motion_mode", "segment_count"), ("deformation_ablation.csv",)),
    "E4": StudySchema("E4", ("encoder", "unfolding", "polish", "gradient_policy"), ("learned_ablation.csv",)),
    "E5": StudySchema("E5", ("training_seed", "distribution", "geodesic_distance"), ("generalization.csv",)),
    "E6": StudySchema("E6", ("uncertainty_kind", "dose", "draw"), ("robustness.csv",)),
    "E7": StudySchema("E7", ("slope_limit", "effort_limit", "mechanical_cost"), ("pareto.csv",)),
    "E8": StudySchema("E8", ("array_size", "topology", "segment_count"), ("scaling_evaluation.csv", "scaling_pattern_metrics.csv")),
    "E9": StudySchema("E9", ("theta", "phi", "pattern_metric"), ("radiation_patterns.csv", "pattern_metrics.csv")),
    "E10": StudySchema("E10", ("device", "dtype", "batch_size", "cold_warm"), ("performance.csv", "archive_load.csv")),
    "E11": StudySchema("E11", ("scenario", "snr", "user"), ("channel_scenarios.csv", "sum_rate.csv"), True),
    "E12": StudySchema("E12", ("directions", "reference_budget", "capacity", "depth", "updates"), ("training_scaling.csv",)),
    "E13": StudySchema("E13", ("direction", "start", "cluster"), ("landscape.csv",), True),
    "E14": StudySchema("E14", ("element_pattern", "coupling_model", "coordinate_mismatch"), ("model_mismatch.csv",), True),
}


def validate_study_schemas() -> None:
    if set(STUDY_SCHEMAS) != {f"E{i}" for i in range(15)}:
        raise ValueError("study schemas must cover E0-E14")
    for key, schema in STUDY_SCHEMAS.items():
        if key != schema.evidence_id or not schema.factors or not schema.raw_tables:
            raise ValueError(f"incomplete study schema: {key}")


def position_uncertainty_curve(positions: torch.Tensor, directions: torch.Tensor, standard_noise: torch.Tensor, doses: torch.Tensor) -> torch.Tensor:
    """E6 calibrated-coordinate sensitivity, output [...,dose,draw]."""
    perturbed = positions[..., None, None, :, :] + doses[..., :, None, None, None] * standard_noise
    target = directions[..., None, None, None, :].expand(*perturbed.shape[:-2], 1, 3)
    return directivity(perturbed, target).squeeze(-1)


def actuation_uncertainty_curve(params: torch.Tensor, directions: torch.Tensor, standard_noise: torch.Tensor, doses: torch.Tensor, layout: ModelLayout, material_s: torch.Tensor, quadrature_points: int) -> torch.Tensor:
    """E6 actuator-space sensitivity followed by the physical retraction/map."""
    perturbed = retract(params[..., None, None, :] + doses[..., :, None, None] * standard_noise, layout)
    positions = element_positions(perturbed, layout, material_s, quadrature_points=quadrature_points)
    target = directions[..., None, None, None, :].expand(*positions.shape[:-2], 1, 3)
    return directivity(positions, target).squeeze(-1)


def geometry_dependent_los_channel(positions: torch.Tensor, user_directions: torch.Tensor, complex_path_gains: torch.Tensor) -> torch.Tensor:
    """E11 geometry-dependent shared-path channel; no i.i.d. phase invariance."""
    phase = 2 * torch.pi * torch.einsum("...nc,...uc->...un", positions, user_directions)
    steering = torch.polar(torch.ones_like(phase), phase)
    return complex_path_gains[..., :, None] * steering


def mrt_sum_rate(channel: torch.Tensor, snr_linear: torch.Tensor) -> torch.Tensor:
    """Paired equal-power MRT sum rate for channel [...,U,N]."""
    users = channel.shape[-2]
    weights = channel.conj().transpose(-2, -1)
    weights = weights / weights.norm(dim=-2, keepdim=True).clamp_min(torch.finfo(channel.real.dtype).tiny)
    effective = channel @ weights
    power = effective.abs().square() * snr_linear[..., None, None] / users
    desired = power.diagonal(dim1=-2, dim2=-1)
    interference = power.sum(dim=-1) - desired
    return torch.log2(1 + desired / (1 + interference)).sum(dim=-1)


def benchmark_callable(fn: Callable[[], object], *, repetitions: int, synchronize: Callable[[], None] | None = None) -> list[float]:
    """E10 raw warm-path latency repetitions; synchronization is explicit."""
    if repetitions < 1: raise ValueError("repetitions must be positive")
    timings = []
    for _ in range(repetitions):
        if synchronize: synchronize()
        start = time.perf_counter_ns(); fn()
        if synchronize: synchronize()
        timings.append((time.perf_counter_ns() - start) / 1e6)
    return timings
