from __future__ import annotations

import pytest

from sra_optimization.experiments import METHODS
from sra_optimization.statistics import hierarchical_precision_plan, paired_primary_differences, precision_sensitivity


pytestmark = pytest.mark.unit


def _evaluation_rows(offset: float = 0.0):
    rows = []
    for seed_index, seed in enumerate((101, 202, 303, 404, 505)):
        for direction in range(8):
            for model_index, model in enumerate(("2smm", "swmm")):
                for method_index, method in enumerate(METHODS):
                    rows.append(
                        {
                            "training_seed": seed,
                            "direction_id": direction,
                            "deformation_model": model,
                            "method": method,
                            "directivity_dbi": 7.0 + model_index * 0.3 + method_index * 0.1 + seed_index * 0.01 + direction * 0.001 + offset,
                        }
                    )
    return rows


def test_paired_hierarchical_plan_is_balanced_and_deterministic():
    differences = paired_primary_differences(_evaluation_rows())
    assert len(differences) == 5 * 5 * 8
    summaries, plan = hierarchical_precision_plan(
        differences,
        confidence=0.95,
        target_half_width_dbi=0.2,
        planned_training_seeds=10,
        max_training_seeds=20,
        min_test_directions=16,
        max_test_directions=512,
        bootstrap_replicates=100,
        bootstrap_seed=99,
    )
    assert len(summaries) == 5
    assert plan["status"] == "planned"
    assert plan["pilot_seed_warning"] == "none"
    assert plan["required_test_directions"] >= 16
    assert plan["recommended_training_seeds"] >= 10


def test_precision_sensitivity_requires_paired_rows_and_reports_dtype():
    reference = _evaluation_rows()
    candidate = _evaluation_rows(offset=0.01)
    rows, summary = precision_sensitivity(reference, candidate, mean_abs_tolerance_dbi=0.05, max_abs_tolerance_dbi=0.2)
    assert len(rows) == 12
    assert summary["within_tolerance"] is True
    assert summary["decision_eligible"] is True
    assert summary["recommended_campaign_dtype"] == "float32"
    assert summary["mean_abs_difference_dbi"] == pytest.approx(0.01)
