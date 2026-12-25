from __future__ import annotations

import csv
import json
from pathlib import Path
import pytest

from sra_optimization.cli.__main__ import run_smoke


@pytest.mark.smoke_cpu
@pytest.mark.integration
def test_complete_cpu_smoke(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    run = run_smoke(root / "configs" / "smoke.json", tmp_path)
    result = json.loads((run / "smoke_result.json").read_text())
    assert result["status"] == "passed" and result["arms"] == 12
    with (run / "raw" / "evaluation.csv").open(newline="", encoding="utf-8") as f: rows = list(csv.DictReader(f))
    assert {(r["deformation_model"], r["method"]) for r in rows} and len({(r["deformation_model"], r["method"]) for r in rows}) == 12
    assert {int(r["direction_id"]) for r in rows} == {0, 1}
    assert len({r["observation_id"] for r in rows}) == 24
    assert all("knn" not in r["method"].lower() for r in rows)
    assert (run / "raw" / "radiation_patterns.csv").stat().st_size > 0
    assert (run / "figures" / "nominal_2x6.pdf").exists()
    assert (run / "figures" / "pattern_full_sphere.pdf").exists()
    assert (run / "figures" / "contact_sheet.pdf").exists()
    assert (run / "models" / "2smm" / "weights.safetensors").exists()
    assert not list(run.rglob("*checkpoint*"))


@pytest.mark.smoke_cpu
@pytest.mark.integration
def test_common_direction_only_pattern_scope(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "configs" / "smoke.json").read_text(encoding="utf-8"))
    config["study"] = "smoke_common_pattern"
    config["fixed_test_direction_degrees"] = {"theta": 40.9, "phi": 183.9}
    config["pattern_evaluation_scope"] = "common_direction_only"
    config_path = tmp_path / "smoke_common_pattern.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    progress = []
    run = run_smoke(config_path, tmp_path, progress_callback=progress.append)
    with (run / "raw" / "evaluation.csv").open(newline="", encoding="utf-8") as handle:
        evaluations = list(csv.DictReader(handle))
    with (run / "raw" / "pattern_metrics.csv").open(newline="", encoding="utf-8") as handle:
        patterns = list(csv.DictReader(handle))
    assert len(evaluations) == 24
    assert len(patterns) == 12
    assert {row["observation_id"].rsplit(":", 1)[1] for row in patterns} == {"0"}
    assert progress[0]["phase"] == "run_created"
    assert progress[-1]["phase"] == "run_complete"
    assert {event.get("model") for event in progress if event["phase"] == "model_complete"} == {"2smm", "swmm"}
    runtime = json.loads((run / "statistics" / "runtime_breakdown.json").read_text(encoding="utf-8"))
    assert {row["deformation_model"] for row in runtime["models"]} == {"2smm", "swmm"}
    assert all(row["preparation_training_archive_seconds"] > 0 and row["held_out_evaluation_seconds"] > 0 for row in runtime["models"])
