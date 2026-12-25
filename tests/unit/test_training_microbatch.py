from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sra_optimization.training import train_atomic_replicate


class _LinearStateModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.25, dtype=torch.float64))

    def forward(self, directions, objective, retraction, **kwargs):
        del objective, retraction, kwargs
        incumbent = directions[:, 0] * self.weight
        return SimpleNamespace(incumbent=incumbent, params=directions * self.weight)


def test_microbatch_gradient_accumulation_matches_full_batch_update() -> None:
    directions = torch.tensor(
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    full = _LinearStateModel()
    micro = copy.deepcopy(full)
    kwargs = {
        "train_directions": directions,
        "validation_directions": directions,
        "objective_for": lambda batch: lambda params: params,
        "retraction": lambda params: params,
        "epochs": 1,
        "learning_rate": 1e-3,
    }

    full_result = train_atomic_replicate(full, microbatch_size=4, **kwargs)
    micro_result = train_atomic_replicate(micro, microbatch_size=2, **kwargs)

    torch.testing.assert_close(full_result.model.weight, micro_result.model.weight, atol=1e-15, rtol=0)
    torch.testing.assert_close(full_result.validation_params, micro_result.validation_params, atol=1e-15, rtol=0)
    torch.testing.assert_close(full_result.validation_objective, micro_result.validation_objective, atol=1e-15, rtol=0)
    assert full_result.history == micro_result.history


def test_microbatch_size_must_be_positive() -> None:
    directions = torch.ones((1, 3), dtype=torch.float64)
    with pytest.raises(ValueError, match="microbatch_size must be positive"):
        train_atomic_replicate(
            _LinearStateModel(),
            directions,
            directions,
            lambda batch: lambda params: params,
            lambda params: params,
            epochs=1,
            learning_rate=1e-3,
            microbatch_size=0,
        )
