from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, stdev
import time
from typing import Callable

from sra_optimization.artifacts import ArtifactRun

from .common import canonical_hash, manifest_hash, named_seed, read_csv, read_json, require_keys, source_metadata


_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def _validate(config: dict[str, object]) -> None:
    require_keys(
        config,
        {
            "schema_version", "campaign_kind", "study", "publication_eligible", "protocol_frozen",
            "device", "dtype", "root_seed", "training_seeds", "array_sweep", "fixed_test_direction_degrees",
            "splits", "optimizer", "training", "patterns",
        },
        context="scalability campaign",
    )
    if config["schema_version"] != 1 or config["campaign_kind"] != "array_scalability":
        raise ValueError("unsupported scalability campaign schema")
    if not config["protocol_frozen"]:
        raise RuntimeError("scalability protocol must be frozen before execution")
    sweep = config["array_sweep"]
    if not isinstance(sweep, dict):
        raise ValueError("array_sweep must be an object")
    require_keys(sweep, {"tentacles", "elements_per_tentacle", "segments", "quadrature_points"}, context="array_sweep")
    levels = [int(value) for value in sweep["elements_per_tentacle"]]
    if sorted(set(levels)) != levels or len(levels) < 2 or min(levels) < 1:
        raise ValueError("elements_per_tentacle must be a sorted unique sweep with at least two levels")
    if int(config["training_seeds"]) < 3:
        raise ValueError("scalability campaign requires at least three independent training seeds")


def _derived_config(protocol: dict[str, object], elements_per_tentacle: int) -> dict[str, object]:
    sweep = protocol["array_sweep"]
    assert isinstance(sweep, dict)
    array_size = int(sweep["tentacles"]) * elements_per_tentacle
    return {
        "schema_version": 1,
        "study": f"{protocol['study']}_na{array_size}",
        "evidence_family": "E8_E9",
        "publication_eligible": bool(protocol["publication_eligible"]),
        "protocol_frozen": True,
        "device": protocol["device"],
        "dtype": protocol["dtype"],
        "root_seed": int(protocol["root_seed"]),
        "training_seeds": int(protocol["training_seeds"]),
        "fixed_test_direction_degrees": protocol["fixed_test_direction_degrees"],
        "pattern_evaluation_scope": "common_direction_only",
        "array": {
            "tentacles": int(sweep["tentacles"]),
            "elements_per_tentacle": elements_per_tentacle,
            "segments": int(sweep["segments"]),
            "quadrature_points": int(sweep["quadrature_points"]),
        },
        "splits": protocol["splits"],
        "optimizer": protocol["optimizer"],
        "training": protocol["training"],
        "patterns": protocol["patterns"],
        "protocol_evidence": protocol.get("protocol_evidence", {}),
    }


def _write_derived_config(output: Path, protocol_hash: str, config: dict[str, object]) -> Path:
    target = output / "_derived_configs" / protocol_hash / f"{config['study']}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(config, sort_keys=True, indent=2) + "\n"
    if target.exists() and target.read_text(encoding="utf-8") != payload:
        raise RuntimeError(f"derived configuration collision: {target}")
    if not target.exists():
        target.write_text(payload, encoding="utf-8")
    return target


def _completed_run(output: Path, config: dict[str, object], config_hash: str, source_hash: str, seed: int) -> Path | None:
    candidate = output / str(config["study"]) / config_hash / source_hash / f"seed_{seed}"
    return candidate.resolve() if (candidate / "manifest.json").is_file() else None


def _seed_level_summary(rows: list[dict[str, object]], *, common_only: bool) -> list[dict[str, object]]:
    grouped: dict[tuple[int, str, str, int], list[float]] = {}
    evaluation_counts: dict[tuple[int, str, str], list[float]] = {}
    for row in rows:
        if common_only and int(row["direction_id"]) != 0:
            continue
        key = (int(row["array_size"]), str(row["deformation_model"]), str(row["method"]), int(row["training_seed"]))
        grouped.setdefault(key, []).append(float(row["directivity_dbi"]))
        evaluation_counts.setdefault(key[:3], []).append(float(row["objective_evaluations"]))
    seed_means: dict[tuple[int, str, str], list[float]] = {}
    for (na, model, method, _seed), values in grouped.items():
        seed_means.setdefault((na, model, method), []).append(mean(values))
    output: list[dict[str, object]] = []
    for (na, model, method), values in sorted(seed_means.items()):
        n = len(values)
        center = mean(values)
        half = _T95.get(n - 1, 1.96) * stdev(values) / math.sqrt(n) if n > 1 else math.nan
        output.append({
            "array_size": na,
            "deformation_model": model,
            "method": method,
            "training_seeds": n,
            "mean_directivity_dbi": center,
            "between_seed_sd_dbi": stdev(values) if n > 1 else math.nan,
            "ci95_low_dbi": center - half,
            "ci95_high_dbi": center + half,
            "mean_objective_evaluations": mean(evaluation_counts[(na, model, method)]),
            "estimand": "preregistered common direction" if common_only else "mean over held-out directions, then training seeds",
        })
    return output


def _pattern_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[int, str, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (int(row["array_size"]), str(row["deformation_model"]), str(row["method"]))
        grouped.setdefault(key, []).append(row)
    output = []
    metrics = ("pointing_error_deg", "azimuth_hpbw_deg", "elevation_hpbw_deg", "peak_sidelobe_db", "beam_efficiency")
    for (na, model, method), observations in sorted(grouped.items()):
        valid = [row for row in observations if str(row["malformed"]).lower() != "true"]
        result: dict[str, object] = {
            "array_size": na,
            "deformation_model": model,
            "method": method,
            "training_seeds": len(observations),
            "valid_patterns": len(valid),
            "flagged_patterns": len(observations) - len(valid),
            "flagged_fraction": (len(observations) - len(valid)) / len(observations),
        }
        for metric in metrics:
            values = [float(row[metric]) for row in valid if math.isfinite(float(row[metric]))]
            result[f"mean_{metric}"] = mean(values) if values else math.nan
        output.append(result)
    return output


def _runtime_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[int, str], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault((int(row["array_size"]), str(row["deformation_model"])), []).append(row)
    output = []
    for (na, model), values in sorted(grouped.items()):
        output.append({
            "array_size": na,
            "deformation_model": model,
            "training_seeds": len(values),
            "mean_preparation_training_archive_seconds": mean(float(row["preparation_training_archive_seconds"]) for row in values),
            "mean_held_out_evaluation_seconds": mean(float(row["held_out_evaluation_seconds"]) for row in values),
            "mean_total_model_seconds": mean(float(row["preparation_training_archive_seconds"]) + float(row["held_out_evaluation_seconds"]) for row in values),
        })
    return output


def _slope_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    values: dict[tuple[str, str, int], list[tuple[int, float]]] = {}
    per_seed_level: dict[tuple[str, str, int, int], list[float]] = {}
    for row in rows:
        key = (str(row["deformation_model"]), str(row["method"]), int(row["training_seed"]), int(row["array_size"]))
        per_seed_level.setdefault(key, []).append(float(row["directivity_dbi"]))
    for (model, method, seed, na), observations in per_seed_level.items():
        values.setdefault((model, method, seed), []).append((na, mean(observations)))
    seed_slopes: dict[tuple[str, str], list[float]] = {}
    for (model, method, _seed), points in values.items():
        xs = [float(x) for x, _ in points]
        ys = [y for _, y in points]
        xbar, ybar = mean(xs), mean(ys)
        denominator = sum((x - xbar) ** 2 for x in xs)
        slope = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys, strict=True)) / denominator
        seed_slopes.setdefault((model, method), []).append(slope)
    output = []
    for (model, method), slopes in sorted(seed_slopes.items()):
        n = len(slopes); center = mean(slopes)
        half = _T95.get(n - 1, 1.96) * stdev(slopes) / math.sqrt(n) if n > 1 else math.nan
        output.append({"deformation_model": model, "method": method, "training_seeds": n, "slope_dbi_per_element": center, "ci95_low": center - half, "ci95_high": center + half})
    return output


def run_scalability_campaign(
    config_path: Path,
    output: Path,
    *,
    run_experiment: Callable[..., Path],
    progress: Callable[[dict[str, object]], None] | None = None,
) -> tuple[list[Path], Path]:
    protocol = read_json(config_path)
    _validate(protocol)
    root = Path(__file__).resolve().parents[3]
    metadata = source_metadata(root)
    if protocol["publication_eligible"] and metadata["source_state"] != "clean":
        raise RuntimeError("publication scalability campaign requires a clean versioned source tree")
    protocol_hash = canonical_hash(protocol)
    sweep = protocol["array_sweep"]
    assert isinstance(sweep, dict)
    runs: list[Path] = []
    run_index: list[dict[str, object]] = []
    all_evaluations: list[dict[str, object]] = []
    all_patterns: list[dict[str, object]] = []
    all_runtimes: list[dict[str, object]] = []
    total_jobs = len(sweep["elements_per_tentacle"]) * int(protocol["training_seeds"])
    campaign_started = time.perf_counter()
    completed_jobs = 0
    fresh_job_durations: list[float] = []
    for elements in [int(value) for value in sweep["elements_per_tentacle"]]:
        child = _derived_config(protocol, elements)
        child_hash = canonical_hash(child)
        child_path = _write_derived_config(output, protocol_hash, child)
        array_size = int(sweep["tentacles"]) * elements
        for index in range(int(protocol["training_seeds"])):
            seed = named_seed(int(protocol["root_seed"]), f"training_replicate_{index}")
            run = _completed_run(output, child, child_hash, metadata["source_hash"], seed)
            resumed = run is not None
            if run is None:
                job_started = time.perf_counter()
                if progress is not None:
                    progress({"status": "starting", "array_size": array_size, "training_seed": seed, "job": completed_jobs + 1, "total_jobs": total_jobs})
                def child_progress(event: dict[str, object]) -> None:
                    if progress is not None:
                        progress({"status": "running", "array_size": array_size, "training_seed": seed, "job": completed_jobs + 1, "total_jobs": total_jobs, **event})
                run = run_experiment(child_path, output, training_seed_override=seed, progress_callback=child_progress)
                fresh_job_durations.append(time.perf_counter() - job_started)
            elif progress is not None:
                progress({"status": "resumed", "array_size": array_size, "training_seed": seed, "job": completed_jobs + 1, "total_jobs": total_jobs, "run": str(run)})
            completed_jobs += 1
            elapsed = time.perf_counter() - campaign_started
            eta = mean(fresh_job_durations) * (total_jobs - completed_jobs) if fresh_job_durations else None
            if progress is not None:
                progress({"status": "completed", "array_size": array_size, "training_seed": seed, "completed_jobs": completed_jobs, "total_jobs": total_jobs, "elapsed_seconds": elapsed, "estimated_remaining_seconds": eta, "run": str(run)})
            runs.append(run)
            run_index.append({"array_size": array_size, "elements_per_tentacle": elements, "training_seed": seed, "run": str(run), "resumed": resumed, "manifest_sha256": manifest_hash(run)})
            for row in read_csv(run / "raw" / "evaluation.csv"):
                all_evaluations.append({"array_size": array_size, "elements_per_tentacle": elements, **row})
            for row in read_csv(run / "raw" / "pattern_metrics.csv"):
                observation = row["observation_id"].split(":")
                all_patterns.append({"array_size": array_size, "elements_per_tentacle": elements, "deformation_model": observation[0], "method": observation[1], "training_seed": observation[2], "direction_id": observation[3], **row})
            runtime = read_json(run / "statistics" / "runtime_breakdown.json")
            for row in runtime["models"]:
                all_runtimes.append({"array_size": array_size, "elements_per_tentacle": elements, "training_seed": seed, **row})

    aggregate_path = (output / f"{protocol['study']}_aggregate" / protocol_hash / metadata["source_hash"] / f"seed_{int(protocol['root_seed'])}").resolve()
    if (aggregate_path / "manifest.json").is_file():
        return runs, aggregate_path
    aggregate = ArtifactRun(output, f"{protocol['study']}_aggregate", protocol_hash, metadata["source_hash"], int(protocol["root_seed"]))
    parent_hashes = [str(row["manifest_sha256"]) for row in run_index]
    aggregate.provenance(
        protocol,
        config_hash=protocol_hash,
        source_hash=metadata["source_hash"],
        source_revision=metadata["source_revision"],
        source_state=metadata["source_state"],
        dependency_lock_hash=metadata["dependency_hash"],
        named_seeds={"root_seed": int(protocol["root_seed"])},
        publication_eligible=bool(protocol["publication_eligible"]),
        parent_artifact_hashes=parent_hashes,
    )
    aggregate.csv("raw/scaling_evaluation.csv", list(all_evaluations[0]), all_evaluations)
    aggregate.csv("raw/scaling_pattern_metrics.csv", list(all_patterns[0]), all_patterns)
    held_out = _seed_level_summary(all_evaluations, common_only=False)
    common = _seed_level_summary(all_evaluations, common_only=True)
    slopes = _slope_summary(all_evaluations)
    pattern_summary = _pattern_summary(all_patterns)
    runtime_summary = _runtime_summary(all_runtimes)
    aggregate.csv("statistics/scaling_summary.csv", list(held_out[0]), held_out)
    aggregate.csv("statistics/common_direction_summary.csv", list(common[0]), common)
    aggregate.csv("statistics/scaling_slopes.csv", list(slopes[0]), slopes)
    aggregate.csv("statistics/scaling_pattern_summary.csv", list(pattern_summary[0]), pattern_summary)
    aggregate.csv("raw/runtime_breakdown.csv", list(all_runtimes[0]), all_runtimes)
    aggregate.csv("statistics/runtime_summary.csv", list(runtime_summary[0]), runtime_summary)
    aggregate.json("experiment_registry.json", {"E8": {"status": "generated", "artifact": "raw/scaling_evaluation.csv", "estimand": "held-out directivity scaling by array size"}, "E9": {"status": "generated", "artifact": "raw/scaling_pattern_metrics.csv", "estimand": "common-direction irradiation metrics by array size"}})
    aggregate.json("campaign_run_index.json", {"array_levels": len(sweep["elements_per_tentacle"]), "training_replicates_per_level": int(protocol["training_seeds"]), "runs": run_index})
    aggregate.json("scalability_result.json", {"status": "passed", "array_sizes": [int(sweep["tentacles"]) * int(value) for value in sweep["elements_per_tentacle"]], "training_seeds": int(protocol["training_seeds"]), "test_directions_per_seed": int(protocol["splits"]["test"]), "common_direction_degrees": protocol["fixed_test_direction_degrees"], "inference_scope": "descriptive scaling trends with training-seed t intervals; not a replacement for the primary confirmatory campaign"})
    aggregate.finalize_manifest()
    return runs, aggregate.path
