from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import torch

from sra_optimization.constraints import retract, violations
from sra_optimization.geometry import element_positions
from sra_optimization.models import DUSPSA
from sra_optimization.optim import SPSAState, initialize_state, run_spsa
from sra_optimization.physics import PatternResult, directivity, evaluate_pattern
from sra_optimization.types import ModelLayout


METHODS = (
    "single_start_projected_spsa",
    "validation_optimized_multistart_projected_spsa",
    "standalone_trained_encoder",
    "standalone_trained_encoder_plus_fixed_polish",
    "du_spsa",
    "du_spsa_plus_fixed_polish",
)


@dataclass
class ArmResult:
    method: str
    state: SPSAState
    positions: torch.Tensor
    linear_directivity: torch.Tensor
    pattern: PatternResult | None
    objective_trace: list[torch.Tensor]


@dataclass
class EvaluationBundle:
    layout: ModelLayout
    directions: torch.Tensor
    arms: list[ArmResult]


def objective_factory(layout: ModelLayout, material_s: torch.Tensor, quadrature_points: int, directions: torch.Tensor, *, chunk_size: int | None = None) -> Callable[[torch.Tensor], torch.Tensor]:
    """Bind target directions while retaining arbitrary optimizer/start axes."""
    def objective(params: torch.Tensor) -> torch.Tensor:
        positions = element_positions(params, layout, material_s, quadrature_points=quadrature_points)
        extra = params.ndim - 2
        view = directions.reshape(directions.shape[0], *([1] * extra), 3)
        target = view.expand(*params.shape[:-1], 3)
        return torch.log(directivity(positions, target[..., None, :], chunk_size=chunk_size).squeeze(-1))
    return objective


def _select_best_start(state: SPSAState) -> SPSAState:
    idx = state.incumbent.argmax(dim=-1)
    pidx = idx[..., None, None].expand(*idx.shape, 1, state.params.shape[-1])
    midx = idx[..., None, None].expand(*idx.shape, 1, state.momentum.shape[-1])
    return SPSAState(
        params=torch.gather(state.params, -2, pidx).squeeze(-2),
        incumbent=torch.gather(state.incumbent, -1, idx[..., None]).squeeze(-1),
        iteration=state.iteration,
        momentum=torch.gather(state.momentum, -2, midx).squeeze(-2),
        evaluation_count=state.evaluation_count.sum(dim=-1),
        perturbation_position=state.perturbation_position,
        accepted=torch.gather(state.accepted, -1, idx[..., None]).squeeze(-1),
    )


def evaluate_six_methods(
    layout: ModelLayout,
    model: DUSPSA,
    directions: torch.Tensor,
    material_s: torch.Tensor,
    starts: torch.Tensor,
    single_perturbations: torch.Tensor,
    multi_perturbations: torch.Tensor,
    polish_perturbations: torch.Tensor,
    *,
    quadrature_points: int,
    steps: int,
    multi_starts: int,
    polish_steps: int,
    eta: float,
    c: float,
    beta: float,
    pattern_n_mu: int,
    pattern_n_phi: int,
    exclusion_degrees: float,
    evaluate_patterns: bool = True,
) -> EvaluationBundle:
    if starts.shape[:2] != (directions.shape[0], multi_starts):
        raise ValueError("starts must have shape [directions,multi_starts,P]")
    objective = objective_factory(layout, material_s, quadrature_points, directions)
    repair = lambda p: retract(p, layout)
    single = initialize_state(starts[:, 0], objective, repair)
    single_initial = single
    single, single_states = run_spsa(single, objective, repair, single_perturbations, steps=steps, eta0=eta, c0=c, beta=beta)

    budget = 1 + 3 * steps
    per_start = budget // multi_starts
    multi_steps = (per_start - 1) // 3
    multi = initialize_state(starts, objective, repair)
    multi_initial = multi
    multi, multi_states = run_spsa(multi, objective, repair, multi_perturbations, steps=multi_steps, eta0=eta, c0=c, beta=beta)
    multi = _select_best_start(multi)
    if not torch.all(multi.evaluation_count == budget):
        raise RuntimeError("multi-start allocation failed exact budget matching")

    encoder_params = repair(model.encoder(directions))
    encoder = initialize_state(encoder_params, objective, repair)
    encoder_polish, encoder_polish_states = run_spsa(encoder, objective, repair, polish_perturbations, steps=polish_steps, eta0=eta, c0=c, beta=beta)
    du, du_states = model.unfold(directions, objective, repair)
    combined = torch.cat((model.fixed_perturbations, polish_perturbations), dim=0)
    du_polish, du_polish_states = run_spsa(du, objective, repair, combined, steps=polish_steps, eta0=eta, c0=c, beta=beta)
    states = (single, multi, encoder, encoder_polish, du, du_polish)
    traces = (
        [single_initial.incumbent] + [s.incumbent for s in single_states],
        [multi_initial.incumbent.amax(dim=-1)] + [s.incumbent.amax(dim=-1) for s in multi_states],
        [encoder.incumbent],
        [encoder.incumbent] + [s.incumbent for s in encoder_polish_states],
        [s.incumbent for s in du_states],
        [s.incumbent for s in du_states] + [s.incumbent for s in du_polish_states],
    )
    arms: list[ArmResult] = []
    for method, state, trace in zip(METHODS, states, traces, strict=True):
        pos = element_positions(state.params, layout, material_s, quadrature_points=quadrature_points)
        lin = directivity(pos, directions[:, None, :]).squeeze(-1)
        pat = evaluate_pattern(pos, directions, n_mu=pattern_n_mu, n_phi=pattern_n_phi, exclusion_degrees=exclusion_degrees, chunk_size=max(1, pos.shape[-2] // 2)) if evaluate_patterns else None
        arms.append(ArmResult(method, state, pos, lin, pat, trace))
    return EvaluationBundle(layout, directions, arms)
