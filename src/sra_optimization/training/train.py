from __future__ import annotations

from dataclasses import dataclass
import copy
import torch

from sra_optimization.models import DUSPSA


@dataclass
class TrainingResult:
    model: DUSPSA
    selected_epoch: int
    history: list[dict[str, float | int]]
    validation_directions: torch.Tensor
    validation_params: torch.Tensor
    validation_objective: torch.Tensor


def train_atomic_replicate(
    model: DUSPSA,
    train_directions: torch.Tensor,
    validation_directions: torch.Tensor,
    objective_for: callable,
    retraction: callable,
    *,
    epochs: int,
    learning_rate: float,
    microbatch_size: int | None = None,
) -> TrainingResult:
    """Uninterrupted deterministic training; best state remains only in memory."""
    if microbatch_size is None:
        microbatch_size = max(train_directions.shape[0], validation_directions.shape[0])
    if microbatch_size < 1:
        raise ValueError("microbatch_size must be positive")

    def validation_pass() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        total = torch.zeros((), device=validation_directions.device, dtype=validation_directions.dtype)
        params: list[torch.Tensor] = []
        objectives: list[torch.Tensor] = []
        for start in range(0, validation_directions.shape[0], microbatch_size):
            directions = validation_directions[start : start + microbatch_size]
            state = model(directions, objective_for(directions), retraction)
            total = total + state.incumbent.sum()
            params.append(state.params)
            objectives.append(state.incumbent)
        return total / validation_directions.shape[0], torch.cat(params), torch.cat(objectives)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_metric = -torch.inf
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float | int]] = []
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = torch.zeros((), device=train_directions.device, dtype=train_directions.dtype)
        for start in range(0, train_directions.shape[0], microbatch_size):
            directions = train_directions[start : start + microbatch_size]
            train_state = model(directions, objective_for(directions), retraction, training_surrogate=True)
            microbatch_loss = -train_state.incumbent.sum() / train_directions.shape[0]
            microbatch_loss.backward()
            loss = loss + microbatch_loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            metric, _, _ = validation_pass()
        metric_number = float(metric.detach())
        history.append({"epoch": epoch, "train_loss": float(loss.detach()), "validation_log_directivity": metric_number})
        if metric > best_metric:
            best_metric = metric.detach().clone()
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("training completed without a selectable state")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, final_params, final_objective = validation_pass()
    return TrainingResult(model, best_epoch, history, validation_directions.detach(), final_params.detach(), final_objective.detach())
