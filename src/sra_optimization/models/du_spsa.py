from __future__ import annotations

from typing import Callable
import math
import torch
from torch import nn

from sra_optimization.optim import SPSAState, initialize_state, spsa_transition
from .encoder import DirectionEncoder


class DUSPSA(nn.Module):
    """Encoder plus unfolded layers using the canonical SPSA transition."""

    architecture_id = "du-spsa-v1"

    def __init__(self, encoder: DirectionEncoder, parameter_count: int, depth: int, perturbations: torch.Tensor, *, eta: float, c: float, beta: float):
        super().__init__()
        if perturbations.shape != (depth, parameter_count):
            raise ValueError("fixed perturbations must have shape [depth,P]")
        self.encoder = encoder
        self.depth = depth
        self.raw_eta = nn.Parameter(torch.full((depth,), math.log(math.expm1(eta))))
        self.raw_c = nn.Parameter(torch.full((depth,), math.log(math.expm1(c))))
        beta_clip = min(max(beta, 1e-4), 1 - 1e-4)
        self.raw_beta = nn.Parameter(torch.full((depth,), math.log(beta_clip / (1 - beta_clip))))
        self.raw_preconditioner = nn.Parameter(torch.zeros(depth, parameter_count))
        self.register_buffer("fixed_perturbations", perturbations.clone())

    def forward(
        self,
        directions: torch.Tensor,
        objective: Callable[[torch.Tensor], torch.Tensor],
        retraction: Callable[[torch.Tensor], torch.Tensor],
        *,
        training_surrogate: bool = False,
        detach_measurement: bool = False,
        detach_between_layers: bool = False,
    ) -> SPSAState:
        state, _ = self.unfold(directions, objective, retraction, training_surrogate=training_surrogate, detach_measurement=detach_measurement, detach_between_layers=detach_between_layers)
        return state

    def unfold(
        self,
        directions: torch.Tensor,
        objective: Callable[[torch.Tensor], torch.Tensor],
        retraction: Callable[[torch.Tensor], torch.Tensor],
        *,
        training_surrogate: bool = False,
        detach_measurement: bool = False,
        detach_between_layers: bool = False,
    ) -> tuple[SPSAState, list[SPSAState]]:
        params = retraction(self.encoder(directions))
        state = initialize_state(params, objective, retraction)
        trace = [state]
        for i in range(self.depth):
            state = spsa_transition(
                state,
                objective,
                retraction,
                self.fixed_perturbations[i],
                eta=torch.nn.functional.softplus(self.raw_eta[i]),
                c=torch.nn.functional.softplus(self.raw_c[i]),
                beta=torch.sigmoid(self.raw_beta[i]),
                preconditioner=torch.nn.functional.softplus(self.raw_preconditioner[i]),
                straight_through_acceptance=training_surrogate,
                detach_measurement=detach_measurement,
                detach_state=detach_between_layers,
            )
            trace.append(state)
        return state, trace
