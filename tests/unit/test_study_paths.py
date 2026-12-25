import pytest
import torch

from sra_optimization.experiments import STUDY_SCHEMAS, geometry_dependent_los_channel, mrt_sum_rate, position_uncertainty_curve, validate_study_schemas


pytestmark = pytest.mark.unit


def test_all_evidence_schemas_are_executable_contracts():
    validate_study_schemas()
    assert set(STUDY_SCHEMAS) == {f"E{i}" for i in range(15)}


def test_robustness_and_geometry_dependent_channel_kernels():
    pos = torch.tensor([[[0., 0., 0.], [0.5, 0., 0.]]], dtype=torch.float64)
    direction = torch.tensor([[0., 0., 1.]], dtype=torch.float64)
    noise = torch.zeros((1, 2, 2, 3), dtype=torch.float64); noise[:, 1, :, 0] = 1
    doses = torch.tensor([[0., 0.01]], dtype=torch.float64)
    curve = position_uncertainty_curve(pos, direction, noise, doses)
    assert curve.shape == (1, 2, 2) and torch.isfinite(curve).all()
    users = torch.tensor([[[0., 0., 1.], [1., 0., 0.]]], dtype=torch.float64)
    gains = torch.ones((1, 2), dtype=torch.complex128)
    channel = geometry_dependent_los_channel(pos, users, gains)
    rates = mrt_sum_rate(channel, torch.tensor([10.], dtype=torch.float64))
    shifted = pos.clone(); shifted[:, 1, 0] += 0.1
    changed = geometry_dependent_los_channel(shifted, users, gains)
    assert not torch.allclose(channel, changed)
    assert torch.isfinite(rates).all()
