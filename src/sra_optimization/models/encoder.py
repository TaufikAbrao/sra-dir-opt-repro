from __future__ import annotations

import math
import torch
from torch import nn


class DirectionEncoder(nn.Module):
    """MLP from Cartesian target unit vector to an interior parameter box."""

    architecture_id = "cartesian-mlp-v1"

    def __init__(self, parameter_count: int, hidden: int, depth: int, lower: torch.Tensor, upper: torch.Tensor, *, generator: torch.Generator):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be positive")
        if lower.device != upper.device:
            raise ValueError("encoder bounds must be on the same device")
        if torch.device(generator.device).type != lower.device.type:
            raise ValueError("encoder generator and bounds must use the same device type")
        linear = lambda inputs, outputs: nn.Linear(inputs, outputs, device=lower.device)
        layers: list[nn.Module] = [linear(3, hidden), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [linear(hidden, hidden), nn.Tanh()]
        layers.append(linear(hidden, parameter_count))
        self.network = nn.Sequential(*layers)
        for module in self.network:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5), generator=generator)
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(module.weight)
                bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                nn.init.uniform_(module.bias, -bound, bound, generator=generator)
        self.register_buffer("lower", lower.clone())
        self.register_buffer("upper", upper.clone())

    def forward(self, directions: torch.Tensor) -> torch.Tensor:
        unit_error = (directions.square().sum(dim=-1) - 1).abs()
        if torch.any(unit_error > 1e-5):
            raise ValueError("encoder inputs must be Cartesian unit vectors")
        raw = torch.tanh(self.network(directions))
        margin = 0.98
        return (self.lower + self.upper) / 2 + margin * (self.upper - self.lower) * raw / 2
