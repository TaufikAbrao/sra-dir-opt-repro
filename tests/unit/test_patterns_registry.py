import pytest
import torch

from sra_optimization.experiments.registry import EVIDENCE_REGISTRY, validate_registry
from sra_optimization.physics import evaluate_pattern


pytestmark = pytest.mark.unit


def test_registry_complete_and_no_prohibited_methods():
    validate_registry()
    assert set(EVIDENCE_REGISTRY) == {f"E{i}" for i in range(15)}
    text = repr(EVIDENCE_REGISTRY).lower()
    assert "knn" not in text and "ground_truth_method" not in text


def test_pattern_metrics_finite_and_periodic_boundary():
    n = 6
    pos = torch.stack((torch.arange(n, dtype=torch.float64) / 2, torch.zeros(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64)), dim=-1)
    target = torch.tensor([[-0.01, 0.0, (1 - 0.0001) ** 0.5]], dtype=torch.float64)
    result = evaluate_pattern(pos, target, n_mu=40, n_phi=72, exclusion_degrees=25)
    assert torch.isfinite(result.linear).all()
    assert torch.isfinite(result.azimuth_hpbw_deg).all()
    assert result.azimuth_hpbw_deg.item() <= 360

