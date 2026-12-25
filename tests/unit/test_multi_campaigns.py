from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from sra_optimization.artifacts import ArtifactRun
from sra_optimization.campaigns.common import read_json
from sra_optimization.campaigns.performance import _percentile, _validate as validate_performance
from sra_optimization.campaigns.scalability import _derived_config, _seed_level_summary, _validate as validate_scalability
from sra_optimization.campaigns.snr import _directions, _validate as validate_snr
from sra_optimization.cli.__main__ import _with_fixed_test_direction
from sra_optimization.experiments import DirectionSplits


pytestmark = pytest.mark.unit


def test_frozen_multi_campaign_configs_validate():
    root = Path(__file__).resolve().parents[2]
    validate_scalability(read_json(root / "configs" / "scalability_cuda.json"))
    validate_snr(read_json(root / "configs" / "system_snr_cuda.json"))
    validate_performance(read_json(root / "configs" / "performance_cuda.json"))


def test_fixed_common_direction_replaces_only_test_index_zero():
    train = (torch.ones(2), torch.ones(2), torch.ones((2, 3)))
    validation = (torch.ones(2), torch.ones(2), torch.ones((2, 3)))
    test = (torch.ones(2), torch.ones(2), torch.ones((2, 3)))
    original = DirectionSplits(train, validation, test)
    changed = _with_fixed_test_direction(original, {"theta": 40.9, "phi": 183.9})
    assert changed.train is original.train and changed.validation is original.validation
    assert changed.test[0][1] == original.test[0][1]
    assert changed.test[1][1] == original.test[1][1]
    assert changed.test[0][0] == pytest.approx(math.radians(40.9))
    assert changed.test[1][0] == pytest.approx(math.radians(183.9))
    assert changed.test[2][0].norm() == pytest.approx(1.0)


def test_scalability_derivation_and_seed_level_replication():
    protocol = {
        "schema_version": 1,
        "campaign_kind": "array_scalability",
        "study": "scale",
        "publication_eligible": True,
        "protocol_frozen": True,
        "device": "cpu",
        "dtype": "float64",
        "root_seed": 1,
        "training_seeds": 3,
        "array_sweep": {"tentacles": 5, "elements_per_tentacle": [2, 3], "segments": 2, "quadrature_points": 8},
        "fixed_test_direction_degrees": {"theta": 40.9, "phi": 183.9},
        "splits": {"train": 2, "validation": 2, "test": 2},
        "optimizer": {},
        "training": {},
        "patterns": {},
    }
    validate_scalability(protocol)
    derived = _derived_config(protocol, 2)
    assert derived["study"] == "scale_na10"
    assert derived["array"]["elements_per_tentacle"] == 2
    rows = []
    for seed, values in ((1, [1.0, 3.0]), (2, [3.0, 5.0]), (3, [5.0, 7.0])):
        for direction_id, value in enumerate(values):
            rows.append({"array_size": 10, "deformation_model": "2smm", "method": "du", "training_seed": seed, "direction_id": direction_id, "directivity_dbi": value, "objective_evaluations": 64})
    summary = _seed_level_summary(rows, common_only=False)[0]
    assert summary["training_seeds"] == 3
    assert summary["mean_directivity_dbi"] == pytest.approx(4.0)


def test_snr_user_scenarios_are_paired_separated_unit_vectors():
    target = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    _, _, directions = _directions(8, 4, 15.0, target, generator=torch.Generator().manual_seed(3))
    assert torch.allclose(directions[:, 0], target.expand(8, -1))
    assert torch.allclose(directions.norm(dim=-1), torch.ones((8, 4), dtype=torch.float64))
    cosine_limit = math.cos(math.radians(15.0))
    gram = directions @ directions.transpose(-2, -1)
    mask = ~torch.eye(4, dtype=torch.bool).expand(8, -1, -1)
    assert torch.all(gram[mask] <= cosine_limit + 1e-12)


def test_performance_percentile_and_parent_artifact_lineage(tmp_path):
    assert _percentile([1.0, 2.0, 3.0, 4.0], 50) == pytest.approx(2.5)
    run = ArtifactRun(tmp_path, "study", "config", "source", 1)
    run.provenance(
        {},
        config_hash="config",
        source_hash="source",
        source_revision="revision",
        source_state="clean",
        dependency_lock_hash="lock",
        named_seeds={},
        publication_eligible=True,
        parent_artifact_hashes=["abc"],
    )
    provenance = json.loads((run.path / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["parent_artifact_hashes"] == ["abc"]
