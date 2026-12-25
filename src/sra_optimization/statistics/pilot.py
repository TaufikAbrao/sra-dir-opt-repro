from __future__ import annotations

from collections import defaultdict
import math
import random
from statistics import NormalDist
from typing import Any


PRIMARY_CONTRASTS = (
    {
        "contrast": "swmm_minus_2smm_single_start",
        "left_model": "swmm",
        "left_method": "single_start_projected_spsa",
        "right_model": "2smm",
        "right_method": "single_start_projected_spsa",
    },
    {
        "contrast": "2smm_du_minus_single_start",
        "left_model": "2smm",
        "left_method": "du_spsa",
        "right_model": "2smm",
        "right_method": "single_start_projected_spsa",
    },
    {
        "contrast": "swmm_du_minus_single_start",
        "left_model": "swmm",
        "left_method": "du_spsa",
        "right_model": "swmm",
        "right_method": "single_start_projected_spsa",
    },
    {
        "contrast": "2smm_du_minus_encoder",
        "left_model": "2smm",
        "left_method": "du_spsa",
        "right_model": "2smm",
        "right_method": "standalone_trained_encoder",
    },
    {
        "contrast": "swmm_du_minus_encoder",
        "left_model": "swmm",
        "left_method": "du_spsa",
        "right_model": "swmm",
        "right_method": "standalone_trained_encoder",
    },
)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _sample_variance(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    center = _mean(values)
    return sum((value - center) ** 2 for value in values) / (len(values) - 1)


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot take a quantile of an empty collection")
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def paired_primary_differences(evaluation_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = {
        (int(row["training_seed"]), int(row["direction_id"]), str(row["deformation_model"]), str(row["method"])): float(row["directivity_dbi"])
        for row in evaluation_rows
    }
    seeds = sorted({key[0] for key in lookup})
    directions = sorted({key[1] for key in lookup})
    differences: list[dict[str, Any]] = []
    for definition in PRIMARY_CONTRASTS:
        for seed in seeds:
            for direction in directions:
                left_key = (seed, direction, definition["left_model"], definition["left_method"])
                right_key = (seed, direction, definition["right_model"], definition["right_method"])
                if left_key not in lookup or right_key not in lookup:
                    raise ValueError(f"missing paired pilot observation for {definition['contrast']}")
                differences.append(
                    {
                        "contrast": definition["contrast"],
                        "training_seed": seed,
                        "direction_id": direction,
                        "difference_dbi": lookup[left_key] - lookup[right_key],
                    }
                )
    return differences


def hierarchical_precision_plan(
    difference_rows: list[dict[str, Any]],
    *,
    confidence: float,
    target_half_width_dbi: float,
    planned_training_seeds: int,
    max_training_seeds: int,
    min_test_directions: int,
    max_test_directions: int,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not 0 < confidence < 1 or target_half_width_dbi <= 0:
        raise ValueError("invalid confidence or target half-width")
    grouped: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in difference_rows:
        grouped[str(row["contrast"])][int(row["training_seed"])].append(float(row["difference_dbi"]))
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    alpha = 1 - confidence
    rng = random.Random(bootstrap_seed)
    summaries: list[dict[str, Any]] = []
    for contrast, by_seed in sorted(grouped.items()):
        seed_ids = sorted(by_seed)
        counts = {len(by_seed[seed]) for seed in seed_ids}
        if len(counts) != 1:
            raise ValueError("pilot contrasts must be balanced across training seeds")
        directions_per_seed = counts.pop()
        seed_means = [_mean(by_seed[seed]) for seed in seed_ids]
        within_variances = [_sample_variance(by_seed[seed]) for seed in seed_ids]
        within_variance = _mean(within_variances)
        observed_seed_mean_variance = _sample_variance(seed_means)
        between_seed_variance = max(0.0, observed_seed_mean_variance - within_variance / directions_per_seed)
        all_values = [value for seed in seed_ids for value in by_seed[seed]]
        bootstrap_means: list[float] = []
        for _ in range(bootstrap_replicates):
            sampled: list[float] = []
            for _ in seed_ids:
                chosen_seed = seed_ids[rng.randrange(len(seed_ids))]
                values = by_seed[chosen_seed]
                sampled.extend(values[rng.randrange(len(values))] for _ in values)
            bootstrap_means.append(_mean(sampled))
        required_directions: int | None = None
        recommended_seeds: int | None = None
        target_se_squared = (target_half_width_dbi / z) ** 2
        for candidate_seeds in range(planned_training_seeds, max_training_seeds + 1):
            remaining = target_se_squared - between_seed_variance / candidate_seeds
            if remaining <= 0:
                continue
            candidate_directions = max(min_test_directions, math.ceil(within_variance / (candidate_seeds * remaining)))
            if candidate_directions <= max_test_directions:
                recommended_seeds = candidate_seeds
                required_directions = candidate_directions
                break
        summaries.append(
            {
                "contrast": contrast,
                "pilot_training_seeds": len(seed_ids),
                "pilot_directions_per_seed": directions_per_seed,
                "mean_difference_dbi": _mean(all_values),
                "median_difference_dbi": _quantile(all_values, 0.5),
                "win_probability": sum(value > 0 for value in all_values) / len(all_values),
                "bootstrap_ci_low_dbi": _quantile(bootstrap_means, alpha / 2),
                "bootstrap_ci_high_dbi": _quantile(bootstrap_means, 1 - alpha / 2),
                "within_direction_variance_dbi2": within_variance,
                "between_training_seed_variance_dbi2": between_seed_variance,
                "recommended_training_seeds": recommended_seeds,
                "required_test_directions": required_directions,
                "target_half_width_dbi": target_half_width_dbi,
                "planning_status": "planned" if required_directions is not None else "target_unreachable_within_limits",
            }
        )
    if not summaries:
        raise ValueError("no pilot contrasts were available")
    planned = [row for row in summaries if row["planning_status"] == "planned"]
    overall = {
        "status": "planned" if len(planned) == len(summaries) else "insufficient_precision",
        "confidence": confidence,
        "target_half_width_dbi": target_half_width_dbi,
        "bootstrap_replicates": bootstrap_replicates,
        "recommended_training_seeds": max(int(row["recommended_training_seeds"]) for row in planned) if planned else None,
        "required_test_directions": max(int(row["required_test_directions"]) for row in planned) if len(planned) == len(summaries) else None,
        "pilot_training_seeds": min(int(row["pilot_training_seeds"]) for row in summaries),
        "pilot_seed_warning": "none" if min(int(row["pilot_training_seeds"]) for row in summaries) >= 5 else "fewer_than_five_pilot_training_seeds",
    }
    return summaries, overall


def precision_sensitivity(
    reference_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    *,
    mean_abs_tolerance_dbi: float,
    max_abs_tolerance_dbi: float,
    minimum_seeds_for_decision: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    def key(row: dict[str, Any]) -> tuple[int, int, str, str]:
        return int(row["training_seed"]), int(row["direction_id"]), str(row["deformation_model"]), str(row["method"])

    reference = {key(row): float(row["directivity_dbi"]) for row in reference_rows}
    candidate = {key(row): float(row["directivity_dbi"]) for row in candidate_rows}
    if set(reference) != set(candidate):
        raise ValueError("precision comparison requires identical paired observations")
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for observation, reference_value in reference.items():
        _, _, model, method = observation
        groups[(model, method)].append(abs(candidate[observation] - reference_value))
    rows: list[dict[str, Any]] = []
    for (model, method), values in sorted(groups.items()):
        rows.append(
            {
                "deformation_model": model,
                "method": method,
                "paired_observations": len(values),
                "mean_abs_difference_dbi": _mean(values),
                "p95_abs_difference_dbi": _quantile(values, 0.95),
                "max_abs_difference_dbi": max(values),
            }
        )
    seeds = len({key(row)[0] for row in reference_rows})
    mean_abs = _mean([abs(candidate[observation] - value) for observation, value in reference.items()])
    max_abs = max(abs(candidate[observation] - value) for observation, value in reference.items())
    within_tolerance = mean_abs <= mean_abs_tolerance_dbi and max_abs <= max_abs_tolerance_dbi
    decision_eligible = seeds >= minimum_seeds_for_decision
    summary = {
        "reference_dtype": "float64",
        "candidate_dtype": "float32",
        "training_seeds": seeds,
        "mean_abs_difference_dbi": mean_abs,
        "max_abs_difference_dbi": max_abs,
        "mean_abs_tolerance_dbi": mean_abs_tolerance_dbi,
        "max_abs_tolerance_dbi": max_abs_tolerance_dbi,
        "within_tolerance": within_tolerance,
        "decision_eligible": decision_eligible,
        "recommended_campaign_dtype": "float32" if within_tolerance and decision_eligible else "float64",
    }
    return rows, summary
