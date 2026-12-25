from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import torch


Objective = Callable[[torch.Tensor], torch.Tensor]
Retraction = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class SPSAState:
    params: torch.Tensor
    incumbent: torch.Tensor
    iteration: int
    momentum: torch.Tensor
    evaluation_count: torch.Tensor
    perturbation_position: int
    accepted: torch.Tensor


def initialize_state(params: torch.Tensor, objective: Objective, retraction: Retraction) -> SPSAState:
    feasible = retraction(params)
    incumbent = objective(feasible)
    counts = torch.ones_like(incumbent, dtype=torch.int64)
    return SPSAState(feasible, incumbent, 0, torch.zeros_like(feasible), counts, 0, torch.ones_like(incumbent, dtype=torch.bool))


def spsa_transition(
    state: SPSAState,
    objective: Objective,
    retraction: Retraction,
    delta: torch.Tensor,
    *,
    eta: torch.Tensor | float,
    c: torch.Tensor | float,
    beta: torch.Tensor | float,
    preconditioner: torch.Tensor | float = 1.0,
    straight_through_acceptance: bool = False,
    detach_measurement: bool = False,
    detach_state: bool = False,
) -> SPSAState:
    """One canonical candidate-only Projected SPSA transition."""
    if detach_state:
        params = state.params.detach()
        momentum0 = state.momentum.detach()
        incumbent0 = state.incumbent.detach()
    else:
        params, momentum0, incumbent0 = state.params, state.momentum, state.incumbent
    c_t = torch.as_tensor(c, device=params.device, dtype=params.dtype)
    eta_t = torch.as_tensor(eta, device=params.device, dtype=params.dtype)
    beta_t = torch.as_tensor(beta, device=params.device, dtype=params.dtype)
    plus = retraction(params + c_t * delta)
    minus = retraction(params - c_t * delta)
    f_plus = objective(plus)
    f_minus = objective(minus)
    measurement = (f_plus - f_minus) / (2 * c_t)
    if detach_measurement:
        measurement = measurement.detach()
    grad = measurement[..., None] * delta
    momentum = beta_t * momentum0 + (1 - beta_t) * grad
    candidate = retraction(params + eta_t * preconditioner * momentum)
    candidate_value = objective(candidate)
    accepted = candidate_value >= incumbent0
    hard_params = torch.where(accepted[..., None], candidate, params)
    hard_value = torch.where(accepted, candidate_value, incumbent0)
    if straight_through_acceptance:
        # Training surrogate: hard forward value, candidate-path derivative.
        new_params = candidate + (hard_params - candidate).detach()
        new_value = candidate_value + (hard_value - candidate_value).detach()
    else:
        new_params, new_value = hard_params, hard_value
    return SPSAState(
        params=new_params,
        incumbent=new_value,
        iteration=state.iteration + 1,
        momentum=momentum,
        evaluation_count=state.evaluation_count + 3,
        perturbation_position=state.perturbation_position + 1,
        accepted=accepted,
    )


def run_spsa(
    state: SPSAState,
    objective: Objective,
    retraction: Retraction,
    perturbations: torch.Tensor,
    *,
    steps: int,
    eta0: float,
    c0: float,
    beta: float,
    eta_decay: float = 0.602,
    c_decay: float = 0.101,
) -> tuple[SPSAState, list[SPSAState]]:
    """Continue a state without resetting schedules, momentum, or stream position."""
    trace: list[SPSAState] = []
    current = state
    for _ in range(steps):
        t = current.iteration
        pos = current.perturbation_position
        if pos >= perturbations.shape[0]:
            raise ValueError("explicit perturbation stream is exhausted")
        current = spsa_transition(
            current,
            objective,
            retraction,
            perturbations[pos],
            eta=eta0 / ((t + 1) ** eta_decay),
            c=c0 / ((t + 1) ** c_decay),
            beta=beta,
        )
        trace.append(current)
    return current, trace

