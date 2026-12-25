from __future__ import annotations

from pathlib import Path
import pytest

from sra_optimization.cli.__main__ import run_smoke
from sra_optimization.model_archive import load_model_archive
import torch


@pytest.mark.replay
def test_two_fresh_smokes_replay_and_lineage_rejection(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    one = run_smoke(root / "configs" / "smoke.json", tmp_path / "one")
    two = run_smoke(root / "configs" / "smoke.json", tmp_path / "two")
    comparable = [
        "data/directions.csv", "experiment_registry.json",
        "raw/evaluation.csv", "raw/parameters.csv", "raw/element_positions.csv",
        "raw/feasibility.csv", "raw/objective_traces.csv", "raw/radiation_patterns.csv",
        "raw/pattern_metrics.csv", "statistics/nominal_summary.csv",
        "models/2smm/weights.safetensors", "models/swmm/weights.safetensors",
        "models/2smm/training_history.csv", "models/swmm/training_history.csv",
    ]
    for relative in comparable:
        assert (one / relative).read_bytes() == (two / relative).read_bytes(), relative
    with pytest.raises(ValueError, match="lineage mismatch"):
        load_model_archive(one / "models" / "2smm", device=torch.device("cpu"), dtype=torch.float64, expected_config_hash="wrong")

