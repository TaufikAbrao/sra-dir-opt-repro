from __future__ import annotations

import copy
import csv
import json
import math
from pathlib import Path

import pytest

from sra_optimization.config import ExperimentConfig, load_config
from sra_optimization.experiments.evaluation import METHODS
from sra_optimization.cli import __main__ as cli


def test_pattern_quality_gate_retains_ambiguous_derived_metrics() -> None:
    rows = [
        {
            "observation_id": "valid-but-ambiguous",
            "directivity_linear": 2.0,
            "directivity_dbi": 10.0 * math.log10(2.0),
            "objective_log_directivity": math.log(2.0),
            "failed": True,
        }
    ]
    report = cli._pattern_quality_report(rows)
    assert report["status"] == "passed_with_flagged_patterns"
    assert report["core_directivity_valid"] is True
    assert report["flagged_patterns"] == 1


def test_pattern_quality_gate_rejects_invalid_core_directivity() -> None:
    rows = [
        {
            "observation_id": "invalid-core",
            "directivity_linear": float("nan"),
            "directivity_dbi": float("nan"),
            "objective_log_directivity": float("nan"),
            "failed": False,
        }
    ]
    report = cli._pattern_quality_report(rows)
    assert report["status"] == "failed"
    assert report["core_directivity_valid"] is False
    assert report["invalid_observation_ids"] == ["invalid-core"]


def test_archive_reuse_discovery_is_limited_to_approved_incomplete_run(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_config(root / "configs" / "publication_1day_cuda.json")
    seed = 123
    run = tmp_path / config.raw["study"] / config.hash / "old-source" / f"seed_{seed}"
    (run / "models" / "2smm").mkdir(parents=True)
    (run / "models" / "swmm").mkdir(parents=True)
    (run / "provenance.json").write_text(
        json.dumps(
            {
                "configuration_hash": config.hash,
                "source_state": "clean",
                "publication_eligible": True,
                "source_revision": "69eb353da26a248d7c2c3eba8a4e7a53c63591a8",
            }
        ),
        encoding="utf-8",
    )
    for model in ("2smm", "swmm"):
        (run / "models" / model / "model_manifest.json").write_text("{}", encoding="utf-8")
        (run / "models" / model / "weights.safetensors").write_bytes(b"fixture")

    archives = cli._find_reusable_archives(tmp_path, config, seed)
    assert archives == {"2smm": run / "models" / "2smm", "swmm": run / "models" / "swmm"}

    (run / "smoke_result.json").write_text("{}", encoding="utf-8")
    assert cli._find_reusable_archives(tmp_path, config, seed) is None


def test_frozen_resource_constrained_publication_campaign_is_valid() -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_config(root / "configs" / "publication_1day_cuda.json")
    config.validate(campaign=True)
    assert config.raw["training_seeds"] == 5
    assert config.raw["splits"]["test"] == 512
    assert config.raw["protocol_evidence"]["worst_expected_half_width_dbi"] <= config.raw["protocol_evidence"]["target_half_width_dbi"]


def test_resource_constrained_campaign_rejects_fewer_than_five_seeds() -> None:
    root = Path(__file__).resolve().parents[2]
    raw = copy.deepcopy(load_config(root / "configs" / "publication_1day_cuda.json").raw)
    raw["training_seeds"] = 4
    raw["protocol_evidence"]["planned_training_seeds"] = 4
    with pytest.raises(RuntimeError, match="at least 5 seeds"):
        ExperimentConfig(raw).validate(campaign=True)


def test_campaign_builds_cross_seed_publication_aggregate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).resolve().parents[2]
    counter = 0

    def fake_run_smoke(config_path, output, *, training_seed_override=None, reuse_archives=None):
        nonlocal counter
        del config_path, output, reuse_archives
        run = tmp_path / f"replicate_{counter}"
        raw_dir = run / "raw"
        raw_dir.mkdir(parents=True)
        statistics_dir = run / "statistics"
        statistics_dir.mkdir()
        rows = []
        for direction in range(2):
            for model_index, model in enumerate(("2smm", "swmm")):
                for method_index, method in enumerate(METHODS):
                    rows.append(
                        {
                            "training_seed": training_seed_override,
                            "direction_id": direction,
                            "deformation_model": model,
                            "method": method,
                            "directivity_dbi": 5.0 + model_index * 0.2 + method_index * 0.1 + counter * 0.01 + direction * 0.001,
                        }
                    )
        with (raw_dir / "evaluation.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (statistics_dir / "pattern_quality_gate.json").write_text(
            json.dumps(
                {
                    "status": "passed_with_flagged_patterns",
                    "observations": len(rows),
                    "flagged_patterns": 1,
                    "flagged_fraction": 1 / len(rows),
                    "core_directivity_valid": True,
                }
            ),
            encoding="utf-8",
        )
        counter += 1
        return run

    monkeypatch.setattr(cli, "run_smoke", fake_run_smoke)
    monkeypatch.setattr(cli, "source_snapshot_hash", lambda source_root: "test-source")
    monkeypatch.setattr(cli, "_git_source_state", lambda source_root: ("test-revision", "clean"))
    runs, aggregate = cli.run_campaign(root / "configs" / "publication_1day_cuda.json", tmp_path / "artifacts")

    inference = json.loads((aggregate / "confirmatory_inference.json").read_text(encoding="utf-8"))
    assert len(runs) == 5
    assert inference["status"] == "passed"
    assert inference["training_seeds"] == 5
    assert inference["pattern_quality_status"] == "passed_with_flagged_patterns"
    quality = json.loads((aggregate / "statistics" / "pattern_quality_summary.json").read_text(encoding="utf-8"))
    assert quality["flagged_patterns"] == 5
    assert quality["all_core_directivity_valid"] is True
    assert (aggregate / "statistics" / "hierarchical_contrasts.csv").exists()
    assert (aggregate / "manifest.json").exists()
