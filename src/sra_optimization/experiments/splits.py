from __future__ import annotations

from dataclasses import dataclass
import torch

from sra_optimization.geometry import sample_directions


@dataclass
class DirectionSplits:
    train: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    validation: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    test: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def generate_splits(counts: dict[str, int], *, generators: dict[str, torch.Generator], device: torch.device, dtype: torch.dtype) -> DirectionSplits:
    needed = {"train", "validation", "test"}
    if set(generators) != needed:
        raise ValueError("named generators must be exactly train, validation, and test")
    parts = {name: sample_directions(counts[name], generator=generators[name], device=device, dtype=dtype) for name in needed}
    return DirectionSplits(parts["train"], parts["validation"], parts["test"])
