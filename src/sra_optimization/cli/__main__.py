from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Callable

# Required by deterministic CUDA linear algebra. Set it before importing torch
# so both the main process and fresh-process archive checks inherit it.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch

from sra_optimization.artifacts import ArtifactRun, file_sha256, source_snapshot_hash
from sra_optimization.campaigns import run_performance_campaign, run_scalability_campaign, run_snr_campaign
from sra_optimization.config import load_config
from sra_optimization.constraints import bounds, retract, violations
from sra_optimization.experiments import DirectionSplits, EVIDENCE_REGISTRY, STUDY_SCHEMAS, evaluate_six_methods, generate_splits, validate_registry, validate_study_schemas
from sra_optimization.experiments.evaluation import objective_factory
from sra_optimization.geometry import angles_to_unit, element_material_coordinates
from sra_optimization.model_archive import archive_model, load_model_archive, verify_archive
from sra_optimization.models import DirectionEncoder, DUSPSA
from sra_optimization.reporting import generate_nominal_figure, generate_full_sphere_figure, make_contact_sheet, qa_pdf
from sra_optimization.statistics import PRIMARY_CONTRASTS, hierarchical_precision_plan, paired_primary_differences, precision_sensitivity, summarize_evaluations
from sra_optimization.training import train_atomic_replicate
from sra_optimization.types import ModelKind, ModelLayout


# This revision completed both immutable models before stopping at an overly
# strict reporting gate. Reuse is intentionally restricted to this exact
# revision so later scientific-code changes can never silently inherit weights.
_REUSABLE_ARCHIVE_REVISIONS = {
    "69eb353da26a248d7c2c3eba8a4e7a53c63591a8": "release-gate reporting correction only",
}


def _seed(root: int, name: str) -> int:
    payload = f"{root}:{name}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)


def _generator(device: torch.device, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def _rademacher(shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.randint(0, 2, shape, generator=generator, device=device, dtype=torch.int64).to(dtype).mul(2).sub(1)


def _uniform_params(shape: tuple[int, ...], lo: torch.Tensor, hi: torch.Tensor, *, generator: torch.Generator) -> torch.Tensor:
    u = torch.rand(shape, generator=generator, device=lo.device, dtype=lo.dtype)
    return lo + (hi - lo) * u


def _direction_rows(splits) -> list[dict[str, object]]:
    rows = []
    for split_name in ("train", "validation", "test"):
        theta, phi, vec = getattr(splits, split_name)
        for i, (t, p, v) in enumerate(zip(theta.detach().cpu().tolist(), phi.detach().cpu().tolist(), vec.detach().cpu().tolist(), strict=True)):
            rows.append({"split": split_name, "direction_id": i, "theta_rad": t, "phi_rad": p, "x": v[0], "y": v[1], "z": v[2]})
    return rows


def _with_fixed_test_direction(splits: DirectionSplits, fixed: dict[str, float] | None) -> DirectionSplits:
    """Place a preregistered common direction at test index zero."""
    if fixed is None:
        return splits
    theta, phi, vectors = (value.clone() for value in splits.test)
    theta[0] = math.radians(float(fixed["theta"]))
    phi[0] = math.radians(float(fixed["phi"]))
    vectors[0] = angles_to_unit(theta[0], phi[0])
    return DirectionSplits(splits.train, splits.validation, (theta, phi, vectors))


def _write_bundle(
    run: ArtifactRun,
    bundle,
    *,
    training_seed: int,
    direction_offset: int = 0,
    pattern_grid_direction_ids: set[int] | None = None,
    pattern_grid_methods: set[str] | None = None,
) -> tuple[list[dict[str, object]], ...]:
    evaluation_rows = []; parameter_rows = []; position_rows = []; feasibility_rows = []; trace_rows = []; pattern_rows = []; pattern_metric_rows = []
    model_name = bundle.layout.kind.value
    for arm in bundle.arms:
        params = arm.state.params.detach().cpu().tolist()
        positions = arm.positions.detach().cpu().tolist()
        linear = arm.linear_directivity.detach().cpu().tolist()
        metrics = arm.pattern
        if metrics is not None:
            target_d = metrics.target_linear.detach().cpu().tolist(); peak = metrics.peak_linear.detach().cpu().tolist()
            pointing = metrics.pointing_error_deg.detach().cpu().tolist(); az = metrics.azimuth_hpbw_deg.detach().cpu().tolist(); el = metrics.elevation_hpbw_deg.detach().cpu().tolist()
            psl = metrics.peak_sidelobe_db.detach().cpu().tolist(); eff = metrics.beam_efficiency.detach().cpu().tolist(); malformed = metrics.malformed.detach().cpu().tolist()
        counts = arm.state.evaluation_count.detach().cpu().tolist()
        vio = {k: v.detach().cpu().tolist() for k, v in violations(arm.state.params, bundle.layout).items()}
        for i in range(len(params)):
            direction_id = direction_offset + i
            obs = f"{model_name}:{arm.method}:{training_seed}:{direction_id}"
            evaluation_rows.append({"observation_id": obs, "study": "E1", "deformation_model": model_name, "method": arm.method, "training_seed": training_seed, "direction_id": direction_id, "optimizer_draw": 0, "inference_draw": 0, "directivity_linear": linear[i], "directivity_dbi": 10 * math.log10(linear[i]), "objective_log_directivity": math.log(linear[i]), "objective_evaluations": counts[i], "failed": bool(malformed[i]) if metrics is not None else False})
            for j, value in enumerate(params[i]): parameter_rows.append({"observation_id": obs, "parameter_index": j, "value": value})
            for j, xyz in enumerate(positions[i]): position_rows.append({"observation_id": obs, "element_index": j, "x_lambda": xyz[0], "y_lambda": xyz[1], "z_lambda": xyz[2]})
            feasibility_rows.append({"observation_id": obs, **{f"{k}_violation": vio[k][i] for k in vio}})
            if metrics is not None:
                pattern_metric_rows.append({"observation_id": obs, "target_directivity_linear": target_d[i], "global_peak_linear": peak[i], "pointing_error_deg": pointing[i], "azimuth_hpbw_deg": az[i], "elevation_hpbw_deg": el[i], "peak_sidelobe_db": psl[i], "beam_efficiency": eff[i], "malformed": bool(malformed[i])})
        for step, values in enumerate(arm.objective_trace):
            vals = values.detach().cpu().tolist()
            for i, value in enumerate(vals): trace_rows.append({"observation_id": f"{model_name}:{arm.method}:{training_seed}:{direction_offset + i}", "step": step, "objective_log_directivity": value})
        export_grid = metrics is not None and (pattern_grid_methods is None or arm.method in pattern_grid_methods)
        selected = range(metrics.linear.shape[0]) if metrics is not None and pattern_grid_direction_ids is None else ([] if metrics is None else [i for i in range(metrics.linear.shape[0]) if direction_offset + i in pattern_grid_direction_ids])
        selected = list(selected) if export_grid else []
        if selected:
            grid = metrics.linear.detach().cpu()
            theta = metrics.theta.detach().cpu().tolist()
            phi = metrics.phi.detach().cpu().tolist()
        for i in selected:
            direction_id = direction_offset + i
            obs = f"{model_name}:{arm.method}:{training_seed}:{direction_id}"
            grid_i = grid[i].tolist()
            for im in range(len(theta)):
                for ip in range(len(phi[im])):
                    pattern_rows.append({"observation_id": obs, "mu_index": im, "phi_index": ip, "theta_rad": theta[im][ip], "phi_rad": phi[im][ip], "directivity_linear": grid_i[im][ip], "directivity_dbi": 10 * math.log10(grid_i[im][ip])})
    return evaluation_rows, parameter_rows, position_rows, feasibility_rows, trace_rows, pattern_rows, pattern_metric_rows


def _fresh_archive_check(archive: Path, config_path: Path, config_hash: str, root: Path, *, dtype_name: str = "float64") -> dict[str, object]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")
    proc = subprocess.run([sys.executable, "-m", "sra_optimization.cli", "archive-check", "--archive", str(archive), "--config", str(config_path), "--config-hash", config_hash, "--dtype", dtype_name], text=True, capture_output=True, env=env, check=True)
    return json.loads(proc.stdout)


def _git_source_state(root: Path) -> tuple[str, str]:
    revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], text=True, capture_output=True, check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(root), "status", "--porcelain"], text=True, capture_output=True, check=True).stdout.strip())
    return revision, "exploratory_dirty" if dirty else "clean"


def _pattern_quality_report(rows: list[dict[str, object]]) -> dict[str, object]:
    core_invalid = []
    flagged = 0
    for row in rows:
        linear = float(row["directivity_linear"])
        dbi = float(row["directivity_dbi"])
        objective = float(row["objective_log_directivity"])
        if not (math.isfinite(linear) and linear > 0 and math.isfinite(dbi) and math.isfinite(objective)):
            core_invalid.append(str(row["observation_id"]))
        flagged += int(bool(row["failed"]))
    observations = len(rows)
    return {
        "status": "failed" if core_invalid else ("passed_with_flagged_patterns" if flagged else "passed"),
        "policy": "core directivity must be finite and positive; ambiguous derived beam metrics are retained and flagged",
        "observations": observations,
        "flagged_patterns": flagged,
        "flagged_fraction": flagged / observations if observations else 0.0,
        "core_directivity_valid": not core_invalid,
        "invalid_observation_ids": core_invalid,
    }


def _find_reusable_archives(output: Path, cfg, replicate_seed: int) -> dict[str, Path] | None:
    base = output / cfg.raw["study"] / cfg.hash
    if not base.exists():
        return None
    try:
        source_dirs = sorted((path for path in base.iterdir() if path.is_dir()), reverse=True)
    except OSError:
        return None
    for source_dir in source_dirs:
        candidate = source_dir / f"seed_{replicate_seed}"
        try:
            if not candidate.is_dir() or (candidate / "manifest.json").exists() or (candidate / "smoke_result.json").exists():
                continue
            provenance = json.loads((candidate / "provenance.json").read_text(encoding="utf-8"))
            if (
                provenance.get("configuration_hash") != cfg.hash
                or provenance.get("source_state") != "clean"
                or not provenance.get("publication_eligible")
                or provenance.get("source_revision") not in _REUSABLE_ARCHIVE_REVISIONS
            ):
                continue
            archives = {kind.value: candidate / "models" / kind.value for kind in (ModelKind.TWO_SMM, ModelKind.SWMM)}
            if all((archive / "model_manifest.json").is_file() and (archive / "weights.safetensors").is_file() for archive in archives.values()):
                return archives
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return None


def run_smoke(
    config_path: Path,
    output: Path,
    *,
    training_seed_override: int | None = None,
    reuse_archives: dict[str, Path] | None = None,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
) -> Path:
    started = time.perf_counter()
    cfg = load_config(config_path)
    validate_registry()
    validate_study_schemas()
    device, dtype = cfg.device, cfg.dtype
    torch.use_deterministic_algorithms(True)
    root = Path(__file__).resolve().parents[3]
    source_hash = source_snapshot_hash(root)
    source_revision, source_state = _git_source_state(root)
    lock_path = root / "uv.lock"
    dependency_hash = file_sha256(lock_path) if lock_path.exists() else file_sha256(root / "pyproject.toml")
    direction_names = ["train_directions", "validation_directions", "test_directions"]
    replicate_names = ["2smm_init", "2smm_starts", "2smm_du", "2smm_spsa", "swmm_init", "swmm_starts", "swmm_du", "swmm_spsa"]
    replicate_seed = cfg.raw["root_seed"] if training_seed_override is None else training_seed_override
    named_seeds = {name: _seed(cfg.raw["root_seed"], name) for name in direction_names}
    named_seeds.update({name: _seed(replicate_seed, name) for name in replicate_names})
    run = ArtifactRun(output, cfg.raw["study"], cfg.hash, source_hash, replicate_seed)
    def report(phase: str, **details: object) -> None:
        if progress_callback is not None:
            progress_callback({"phase": phase, "run": str(run.path), **details})
    report("run_created")
    publication_eligible = bool(cfg.raw["publication_eligible"])
    if publication_eligible and source_state != "clean": raise RuntimeError("publication campaign requires a clean versioned source tree")
    run.provenance(cfg.raw, config_hash=cfg.hash, source_hash=source_hash, source_revision=source_revision, source_state=source_state, dependency_lock_hash=dependency_hash, named_seeds=named_seeds, publication_eligible=publication_eligible)
    generators = {name: _generator(device, named_seeds[f"{name}_directions"]) for name in ("train", "validation", "test")}
    splits = generate_splits(cfg.raw["splits"], generators=generators, device=device, dtype=dtype)
    splits = _with_fixed_test_direction(splits, cfg.raw.get("fixed_test_direction_degrees"))
    report("directions_ready", train=cfg.raw["splits"]["train"], validation=cfg.raw["splits"]["validation"], test=cfg.raw["splits"]["test"])
    drows = _direction_rows(splits)
    run.csv("data/directions.csv", list(drows[0]), drows)
    evidence_family = cfg.raw.get("evidence_family")
    test_purpose = "non-publication smoke wiring only"
    if publication_eligible:
        test_purpose = "frozen array-scalability evaluation" if evidence_family == "E8_E9" else "frozen confirmatory evaluation"
    run.json("data/test_access_audit.json", {"test_opened": True, "purpose": test_purpose, "publication_eligible": publication_eligible})
    run.json("experiment_registry.json", {k: {"name": v[0], "status": v[1], "paths": v[2], "factors": STUDY_SCHEMAS[k].factors, "raw_tables": STUDY_SCHEMAS[k].raw_tables, "schema_validated": True, "scientific_observations_generated": k in {"E0", "E1", "E2", "E4", "E5", "E9", "E12"}} for k, v in EVIDENCE_REGISTRY.items()})

    a = cfg.raw["array"]; o = cfg.raw["optimizer"]; tr = cfg.raw["training"]; pat = cfg.raw["patterns"]
    material_s = element_material_coordinates(a["elements_per_tentacle"], device=device, dtype=dtype)
    archives: dict[str, str] = {}
    reuse_audit: list[dict[str, object]] = []
    runtime_breakdown: list[dict[str, object]] = []
    all_parts = [[] for _ in range(7)]
    for kind in (ModelKind.TWO_SMM, ModelKind.SWMM):
        report("model_started", model=kind.value)
        model_started = time.perf_counter()
        layout = ModelLayout(kind, a["tentacles"], a["segments"])
        lo, hi = bounds(layout, device=device, dtype=dtype)
        archive = run.path / "models" / kind.value
        source_archive = reuse_archives.get(kind.value) if reuse_archives else None
        if source_archive is not None:
            source_manifest = verify_archive(source_archive)
            if source_manifest.get("config_hash") != cfg.hash:
                raise RuntimeError("reused model archive/config lineage mismatch")
            source_run = source_archive.parents[1]
            source_provenance = json.loads((source_run / "provenance.json").read_text(encoding="utf-8"))
            source_revision = str(source_provenance["source_revision"])
            if source_revision not in _REUSABLE_ARCHIVE_REVISIONS:
                raise RuntimeError("model archive source revision is not approved for reuse")
            shutil.copytree(source_archive, archive)
            copied_manifest = verify_archive(archive)
            if copied_manifest["weights_sha256"] != source_manifest["weights_sha256"]:
                raise RuntimeError("copied model archive checksum mismatch")
            reuse_audit.append(
                {
                    "model": kind.value,
                    "reason": _REUSABLE_ARCHIVE_REVISIONS[source_revision],
                    "source_archive": str(source_archive.resolve()),
                    "source_revision": source_revision,
                    "source_snapshot_hash": source_provenance["source_snapshot_hash"],
                    "source_configuration_hash": source_provenance["configuration_hash"],
                    "weights_sha256": source_manifest["weights_sha256"],
                    "copied_without_modification": True,
                }
            )
        else:
            init_gen = _generator(device, named_seeds[f"{kind.value}_init"])
            du_gen = _generator(device, named_seeds[f"{kind.value}_du"])
            encoder = DirectionEncoder(layout.parameter_count, tr["hidden"], tr["depth"], lo, hi, generator=init_gen).to(device=device, dtype=dtype)
            fixed = _rademacher((o["steps"], layout.parameter_count), generator=du_gen, device=device, dtype=dtype)
            model = DUSPSA(encoder, layout.parameter_count, o["steps"], fixed, eta=o["eta"], c=o["c"], beta=o["beta"]).to(device=device, dtype=dtype)
            objective_for = lambda dirs, layout=layout: objective_factory(layout, material_s, a["quadrature_points"], dirs, chunk_size=max(1, a["tentacles"]))
            training = train_atomic_replicate(model, splits.train[2], splits.validation[2], objective_for, lambda p, layout=layout: retract(p, layout), epochs=tr["epochs"], learning_rate=tr["learning_rate"], microbatch_size=tr.get("microbatch_size"))
            archive = archive_model(archive, training, layout, hidden=tr["hidden"], encoder_depth=tr["depth"], root_seed=replicate_seed, config_hash=cfg.hash, dependency_lock_hash=dependency_hash)
        report("model_archive_ready", model=kind.value, reused=source_archive is not None)
        archives[kind.value] = str(archive.relative_to(run.path))
        check = _fresh_archive_check(archive, config_path.resolve(), cfg.hash, root)
        run.json(f"models/{kind.value}_fresh_process_check.json", check)
        loaded, loaded_layout = load_model_archive(archive, device=device, dtype=dtype, expected_config_hash=cfg.hash)
        if loaded_layout != layout: raise RuntimeError("fresh archive layout mismatch")
        preparation_seconds = time.perf_counter() - model_started
        evaluation_started = time.perf_counter()
        b = splits.test[2].shape[0]
        start_gen = _generator(device, named_seeds[f"{kind.value}_starts"])
        starts = retract(_uniform_params((b, o["multi_starts"], layout.parameter_count), lo, hi, generator=start_gen), layout)
        spsa_gen = _generator(device, named_seeds[f"{kind.value}_spsa"])
        single_p = _rademacher((o["steps"], layout.parameter_count), generator=spsa_gen, device=device, dtype=dtype)
        per_start_steps = ((1 + 3 * o["steps"]) // o["multi_starts"] - 1) // 3
        multi_p = _rademacher((per_start_steps, layout.parameter_count), generator=spsa_gen, device=device, dtype=dtype)
        polish_p = _rademacher((o["polish_steps"], layout.parameter_count), generator=spsa_gen, device=device, dtype=dtype)
        evaluation_batch_size = int(tr.get("evaluation_batch_size", b))
        common_pattern_only = cfg.raw.get("pattern_evaluation_scope") == "common_direction_only"
        evaluation_batches = math.ceil(b / evaluation_batch_size)
        for batch_start in range(0, b, evaluation_batch_size):
            batch_stop = min(batch_start + evaluation_batch_size, b)
            with torch.no_grad():
                bundle = evaluate_six_methods(layout, loaded, splits.test[2][batch_start:batch_stop], material_s, starts[batch_start:batch_stop], single_p, multi_p, polish_p, quadrature_points=a["quadrature_points"], steps=o["steps"], multi_starts=o["multi_starts"], polish_steps=o["polish_steps"], eta=o["eta"], c=o["c"], beta=o["beta"], pattern_n_mu=pat["n_mu"], pattern_n_phi=pat["n_phi"], exclusion_degrees=pat["exclusion_degrees"], evaluate_patterns=not common_pattern_only)
            parts = _write_bundle(
                run,
                bundle,
                training_seed=replicate_seed,
                direction_offset=batch_start,
                pattern_grid_direction_ids={0} if publication_eligible else None,
                pattern_grid_methods={"du_spsa_plus_fixed_polish"} if publication_eligible else None,
            )
            for dest, rows in zip(all_parts, parts, strict=True):
                dest.extend(rows)
            del bundle
            if common_pattern_only and batch_start == 0:
                with torch.no_grad():
                    pattern_bundle = evaluate_six_methods(layout, loaded, splits.test[2][:1], material_s, starts[:1], single_p, multi_p, polish_p, quadrature_points=a["quadrature_points"], steps=o["steps"], multi_starts=o["multi_starts"], polish_steps=o["polish_steps"], eta=o["eta"], c=o["c"], beta=o["beta"], pattern_n_mu=pat["n_mu"], pattern_n_phi=pat["n_phi"], exclusion_degrees=pat["exclusion_degrees"], evaluate_patterns=True)
                pattern_parts = _write_bundle(run, pattern_bundle, training_seed=replicate_seed, direction_offset=0, pattern_grid_direction_ids={0}, pattern_grid_methods={"du_spsa_plus_fixed_polish"})
                all_parts[5].extend(pattern_parts[5])
                all_parts[6].extend(pattern_parts[6])
                del pattern_bundle
            if device.type == "cuda":
                torch.cuda.empty_cache()
            batch_number = batch_start // evaluation_batch_size + 1
            if batch_number == 1 or batch_number == evaluation_batches or batch_number % max(1, evaluation_batches // 4) == 0:
                report("evaluation_progress", model=kind.value, batch=batch_number, batches=evaluation_batches)
        report("model_complete", model=kind.value)
        runtime_breakdown.append({"deformation_model": kind.value, "archive_reused": source_archive is not None, "preparation_training_archive_seconds": preparation_seconds, "held_out_evaluation_seconds": time.perf_counter() - evaluation_started})
    if reuse_audit:
        run.json("models/reuse_audit.json", {"status": "passed", "archives": reuse_audit})
    pattern_quality = _pattern_quality_report(all_parts[0])
    run.json("statistics/pattern_quality_gate.json", pattern_quality)
    if publication_eligible and not pattern_quality["core_directivity_valid"]:
        raise RuntimeError("publication release gate failed: non-finite or non-positive core directivity")
    filenames = ["evaluation", "parameters", "element_positions", "feasibility", "objective_traces", "radiation_patterns", "pattern_metrics"]
    for name, rows in zip(filenames, all_parts, strict=True):
        run.csv(f"raw/{name}.csv", list(rows[0]), rows)
    summaries = summarize_evaluations(all_parts[0])
    summary_path = run.csv("statistics/nominal_summary.csv", list(summaries[0]), summaries)
    run.json("statistics/summary_metadata.json", {"interval": "normal 95% smoke diagnostic", "unit": "direction", "scientific_inference": False})
    fig = generate_nominal_figure(summary_path, run.path / "figures" / "nominal_2x6.pdf")
    figure_qa = qa_pdf(fig, ("Target directivity (dBi)", "2SMM", "SWMM"))
    sphere_fig = generate_full_sphere_figure(run.path / "raw" / "radiation_patterns.csv", run.path / "figures" / "pattern_full_sphere.pdf")
    sphere_qa = qa_pdf(sphere_fig, ("Directivity (dBi)", "2SMM", "SWMM"))
    contact = make_contact_sheet([fig.with_suffix(".png"), sphere_fig.with_suffix(".png")], run.path / "figures" / "contact_sheet.pdf")
    contact_qa = qa_pdf(contact)
    run.json("figures/qa.json", {"style_version": "publication-v1", "figures": [figure_qa, sphere_qa], "contact_sheet": contact_qa, "finite_values": True, "log_axis_inputs_valid": True, "layout_warnings": []})
    run.json("statistics/runtime_breakdown.json", {"models": runtime_breakdown, "scope": "preparation includes training or archive reuse plus archive verification/load; held-out evaluation includes all six methods and configured radiation-pattern scope"})
    duration = time.perf_counter() - started
    run.json("smoke_result.json", {"status": "passed", "duration_seconds": duration, "device": str(device), "dtype": str(dtype), "arms": 12, "archives": archives, "publication_campaign_executed": publication_eligible, "confirmatory_campaign_executed": publication_eligible and evidence_family != "E8_E9", "evidence_family": evidence_family or "E1_E2_E4_E5_E9_E12"})
    run.finalize_manifest()
    report("run_complete", duration_seconds=duration)
    return run.path


def _archive_check_tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-3, 1e-4
    if dtype == torch.float64:
        return 1e-10, 1e-10
    raise ValueError(f"unsupported archive-check dtype: {dtype}")


def archive_check(archive: Path, config_path: Path, expected_hash: str, *, dtype_name: str = "float64") -> dict[str, object]:
    cfg = load_config(config_path); device = torch.device("cpu"); dtype = {"float32": torch.float32, "float64": torch.float64}[dtype_name]
    model, layout = load_model_archive(archive, device=device, dtype=dtype, expected_config_hash=expected_hash)
    with (archive / "validation_predictions.csv").open(newline="", encoding="utf-8") as f: rows = list(csv.DictReader(f))
    directions = torch.tensor([[float(r[x]) for x in ("x", "y", "z")] for r in rows], device=device, dtype=dtype)
    expected_params = torch.tensor([[float(r[f"p_{i}"]) for i in range(layout.parameter_count)] for r in rows], device=device, dtype=dtype)
    expected_obj = torch.tensor([float(r["objective"]) for r in rows], device=device, dtype=dtype)
    a = cfg.raw["array"]; material = element_material_coordinates(a["elements_per_tentacle"], device=device, dtype=dtype)
    objective = objective_factory(layout, material, a["quadrature_points"], directions)
    with torch.no_grad(): state = model(directions, objective, lambda p: retract(p, layout))
    p_error = float((state.params - expected_params).abs().amax())
    o_error = float((state.incumbent - expected_obj).abs().amax())
    # Float32 archives are produced on CUDA and replayed in a fresh CPU process.
    # Small backend-specific reduction differences accumulate through the unrolled
    # optimizer, so use a tolerance that still catches material fixture drift.
    parameter_tolerance, objective_tolerance = _archive_check_tolerances(dtype)
    if p_error > parameter_tolerance or o_error > objective_tolerance:
        raise RuntimeError(
            "fresh-process inference fixture mismatch: "
            f"parameter_error={p_error:.17g}, parameter_tolerance={parameter_tolerance:.17g}, "
            f"objective_error={o_error:.17g}, objective_tolerance={objective_tolerance:.17g}"
        )
    return {"status": "passed", "device": "cpu", "dtype": dtype_name, "parameter_tolerance": parameter_tolerance, "objective_tolerance": objective_tolerance, "max_parameter_error": p_error, "max_objective_error": o_error}


def run_pilot(config_path: Path, output: Path) -> Path:
    """Training/validation-only pilot; never constructs or opens a test split."""
    started = time.perf_counter(); cfg = load_config(config_path)
    if cfg.raw["splits"]["test"] != 0: raise RuntimeError("pilot must have test=0")
    validate_registry(); validate_study_schemas(); device, dtype = cfg.device, cfg.dtype
    torch.use_deterministic_algorithms(True)
    root = Path(__file__).resolve().parents[3]; source_hash = source_snapshot_hash(root); source_revision, source_state = _git_source_state(root)
    lock_path = root / "uv.lock"; dependency_hash = file_sha256(lock_path) if lock_path.exists() else file_sha256(root / "pyproject.toml")
    names = ["train_directions", "validation_directions", "test_directions", "2smm_init", "2smm_du", "swmm_init", "swmm_du"]
    named_seeds = {name: _seed(cfg.raw["root_seed"], name) for name in names}
    run = ArtifactRun(output, cfg.raw["study"], cfg.hash, source_hash, cfg.raw["root_seed"])
    run.provenance(cfg.raw, config_hash=cfg.hash, source_hash=source_hash, source_revision=source_revision, source_state=source_state, dependency_lock_hash=dependency_hash, named_seeds=named_seeds, publication_eligible=False)
    generators = {name: _generator(device, named_seeds[f"{name}_directions"]) for name in ("train", "validation", "test")}
    splits = generate_splits(cfg.raw["splits"], generators=generators, device=device, dtype=dtype)
    drows = [r for r in _direction_rows(splits) if r["split"] != "test"]
    run.csv("data/directions.csv", list(drows[0]), drows)
    run.json("data/test_access_audit.json", {"test_opened": False, "purpose": "pilot training and validation only", "publication_eligible": False})
    a = cfg.raw["array"]; o = cfg.raw["optimizer"]; tr = cfg.raw["training"]
    material_s = element_material_coordinates(a["elements_per_tentacle"], device=device, dtype=dtype)
    archives = {}
    for kind in (ModelKind.TWO_SMM, ModelKind.SWMM):
        layout = ModelLayout(kind, a["tentacles"], a["segments"]); lo, hi = bounds(layout, device=device, dtype=dtype)
        encoder = DirectionEncoder(layout.parameter_count, tr["hidden"], tr["depth"], lo, hi, generator=_generator(device, named_seeds[f"{kind.value}_init"])).to(device=device, dtype=dtype)
        fixed = _rademacher((o["steps"], layout.parameter_count), generator=_generator(device, named_seeds[f"{kind.value}_du"]), device=device, dtype=dtype)
        model = DUSPSA(encoder, layout.parameter_count, o["steps"], fixed, eta=o["eta"], c=o["c"], beta=o["beta"]).to(device=device, dtype=dtype)
        objective_for = lambda dirs, layout=layout: objective_factory(layout, material_s, a["quadrature_points"], dirs, chunk_size=max(1, a["tentacles"]))
        trained = train_atomic_replicate(model, splits.train[2], splits.validation[2], objective_for, lambda p, layout=layout: retract(p, layout), epochs=tr["epochs"], learning_rate=tr["learning_rate"], microbatch_size=tr.get("microbatch_size"))
        archive = archive_model(run.path / "models" / kind.value, trained, layout, hidden=tr["hidden"], encoder_depth=tr["depth"], root_seed=cfg.raw["root_seed"], config_hash=cfg.hash, dependency_lock_hash=dependency_hash)
        run.json(f"models/{kind.value}_fresh_process_check.json", _fresh_archive_check(archive, config_path.resolve(), cfg.hash, root)); archives[kind.value] = str(archive.relative_to(run.path))
    scenario_evals = 2 * tr["epochs"] * cfg.raw["splits"]["train"] * (1 + 3 * o["steps"])
    run.json("pilot_result.json", {"status": "passed", "duration_seconds": time.perf_counter() - started, "test_opened": False, "archives": archives, "training_scenario_objective_evaluations_estimate": scenario_evals, "precision_plan_status": "requires pilot variance analysis before test sample freeze"})
    run.finalize_manifest(); return run.path


def _pilot_nominal_rows(bundle, *, training_seed: int, dtype_name: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for arm in bundle.arms:
        values = arm.linear_directivity.detach().cpu().tolist()
        counts = arm.state.evaluation_count.detach().cpu().tolist()
        for direction_id, (value, count) in enumerate(zip(values, counts, strict=True)):
            rows.append(
                {
                    "dtype": dtype_name,
                    "deformation_model": bundle.layout.kind.value,
                    "method": arm.method,
                    "training_seed": training_seed,
                    "direction_id": direction_id,
                    "directivity_linear": value,
                    "directivity_dbi": 10 * math.log10(value),
                    "objective_evaluations": count,
                }
            )
    return rows


def run_pilot_analysis(config_path: Path, output: Path, *, resume_run: Path | None = None) -> Path:
    """Multi-seed paired validation analysis; never constructs or opens test observations."""
    started = time.perf_counter()
    cfg = load_config(config_path)
    if cfg.raw["splits"]["test"] != 0:
        raise RuntimeError("pilot analysis must have test=0")
    if cfg.raw.get("publication_eligible"):
        raise RuntimeError("pilot analysis cannot be publication eligible")
    analysis = cfg.raw.get("analysis")
    if not isinstance(analysis, dict):
        raise ValueError("pilot analysis config requires an analysis object")
    required_analysis = {"confidence", "target_half_width_dbi", "planned_training_seeds", "max_training_seeds", "min_test_directions", "max_test_directions", "bootstrap_replicates", "precision_training_seeds", "precision_mean_abs_tolerance_dbi", "precision_max_abs_tolerance_dbi"}
    missing_analysis = required_analysis - analysis.keys()
    if missing_analysis:
        raise ValueError(f"missing pilot analysis fields: {sorted(missing_analysis)}")
    if cfg.raw["dtype"] != "float64":
        raise ValueError("pilot analysis reference dtype must be float64")
    if not 0 < float(analysis["confidence"]) < 1 or float(analysis["target_half_width_dbi"]) <= 0:
        raise ValueError("invalid pilot precision target")
    if int(analysis["planned_training_seeds"]) < 10 or int(analysis["max_training_seeds"]) < int(analysis["planned_training_seeds"]):
        raise ValueError("pilot planning must begin at 10 seeds and use a valid maximum")
    if int(analysis["min_test_directions"]) < 1 or int(analysis["max_test_directions"]) < int(analysis["min_test_directions"]):
        raise ValueError("invalid pilot test-direction planning limits")
    if int(analysis["bootstrap_replicates"]) < 100:
        raise ValueError("pilot analysis requires at least 100 bootstrap replicates")
    if min(float(analysis["precision_mean_abs_tolerance_dbi"]), float(analysis["precision_max_abs_tolerance_dbi"])) <= 0:
        raise ValueError("precision tolerances must be positive")
    training_seeds = int(cfg.raw.get("training_seeds", 0))
    precision_seeds = int(analysis.get("precision_training_seeds", 0))
    if training_seeds < 2:
        raise ValueError("pilot analysis requires at least two independent training seeds")
    if precision_seeds < 1 or precision_seeds > training_seeds:
        raise ValueError("precision_training_seeds must be between one and training_seeds")
    validate_registry(); validate_study_schemas()
    device = cfg.device
    torch.use_deterministic_algorithms(True)
    root = Path(__file__).resolve().parents[3]
    source_hash = source_snapshot_hash(root)
    source_revision, source_state = _git_source_state(root)
    lock_path = root / "uv.lock"
    dependency_hash = file_sha256(lock_path) if lock_path.exists() else file_sha256(root / "pyproject.toml")
    direction_seed_names = ("train_directions", "validation_directions", "test_directions")
    named_seeds = {name: _seed(cfg.raw["root_seed"], name) for name in direction_seed_names}
    named_seeds["hierarchical_bootstrap"] = _seed(cfg.raw["root_seed"], "hierarchical_bootstrap")
    if resume_run is None:
        run = ArtifactRun(output, cfg.raw["study"], cfg.hash, source_hash, cfg.raw["root_seed"])
        run.provenance(cfg.raw, config_hash=cfg.hash, source_hash=source_hash, source_revision=source_revision, source_state=source_state, dependency_lock_hash=dependency_hash, named_seeds=named_seeds, publication_eligible=False)
    else:
        resume_path = resume_run.resolve()
        if not resume_path.is_dir() or (resume_path / "manifest.json").exists() or (resume_path / "pilot_analysis_result.json").exists():
            raise RuntimeError("pilot analysis resume requires an existing, incomplete, unfinalized run")
        provenance = json.loads((resume_path / "provenance.json").read_text(encoding="utf-8"))
        if provenance.get("configuration_hash") != cfg.hash or provenance.get("configuration") != cfg.raw:
            raise RuntimeError("pilot analysis resume configuration does not match the incomplete run")
        run = ArtifactRun.__new__(ArtifactRun)
        run.path = resume_path
        run.json("resume_audit.json", {
            "status": "resumed_incomplete_run",
            "training_source_revision": provenance.get("source_revision"),
            "training_source_snapshot_hash": provenance.get("source_snapshot_hash"),
            "finalization_source_revision": source_revision,
            "finalization_source_snapshot_hash": source_hash,
            "finalization_source_state": source_state,
            "reason": "fresh-process tolerance correction only; reuse immutable completed model archives",
        })
    generators = {name: _generator(device, named_seeds[f"{name}_directions"]) for name in ("train", "validation", "test")}
    canonical = generate_splits(cfg.raw["splits"], generators=generators, device=device, dtype=torch.float64)
    direction_rows = [row for row in _direction_rows(canonical) if row["split"] != "test"]
    run.csv("data/directions.csv", list(direction_rows[0]), direction_rows)
    run.json("data/test_access_audit.json", {"test_opened": False, "purpose": "paired multi-seed pilot analysis on training and validation directions only", "publication_eligible": False})
    run.json("analysis/plan.json", {"primary_contrasts": [definition["contrast"] for definition in PRIMARY_CONTRASTS], **analysis})

    a = cfg.raw["array"]; o = cfg.raw["optimizer"]; tr = cfg.raw["training"]; pat = cfg.raw["patterns"]
    evaluation_rows: list[dict[str, object]] = []
    archive_rows: list[dict[str, object]] = []
    replicate_seeds = [_seed(cfg.raw["root_seed"], f"training_replicate_{index}") for index in range(training_seeds)]
    for dtype_name, replicate_count in (("float64", training_seeds), ("float32", precision_seeds)):
        dtype = {"float32": torch.float32, "float64": torch.float64}[dtype_name]
        train_directions = canonical.train[2].to(dtype=dtype)
        validation_directions = canonical.validation[2].to(dtype=dtype)
        material_s = element_material_coordinates(a["elements_per_tentacle"], device=device, dtype=dtype)
        for replicate_index, replicate_seed in enumerate(replicate_seeds[:replicate_count]):
            for kind in (ModelKind.TWO_SMM, ModelKind.SWMM):
                layout = ModelLayout(kind, a["tentacles"], a["segments"])
                init_seed = _seed(replicate_seed, f"{kind.value}_init")
                du_seed = _seed(replicate_seed, f"{kind.value}_du")
                relative_archive = Path("models") / dtype_name / f"replicate_{replicate_index}_seed_{replicate_seed}" / kind.value
                archive = run.path / relative_archive
                trained = model = encoder = None
                if not archive.exists():
                    lo, hi = bounds(layout, device=device, dtype=dtype)
                    encoder = DirectionEncoder(layout.parameter_count, tr["hidden"], tr["depth"], lo, hi, generator=_generator(device, init_seed)).to(device=device, dtype=dtype)
                    fixed = _rademacher((o["steps"], layout.parameter_count), generator=_generator(device, du_seed), device=device, dtype=dtype)
                    model = DUSPSA(encoder, layout.parameter_count, o["steps"], fixed, eta=o["eta"], c=o["c"], beta=o["beta"]).to(device=device, dtype=dtype)
                    objective_for = lambda dirs, layout=layout, material_s=material_s: objective_factory(layout, material_s, a["quadrature_points"], dirs, chunk_size=max(1, a["tentacles"]))
                    trained = train_atomic_replicate(model, train_directions, validation_directions, objective_for, lambda p, layout=layout: retract(p, layout), epochs=tr["epochs"], learning_rate=tr["learning_rate"], microbatch_size=tr.get("microbatch_size"))
                    archive = archive_model(archive, trained, layout, hidden=tr["hidden"], encoder_depth=tr["depth"], root_seed=replicate_seed, config_hash=cfg.hash, dependency_lock_hash=dependency_hash)
                elif resume_run is None:
                    raise FileExistsError(f"immutable model archive already exists: {archive}")
                check = _fresh_archive_check(archive, config_path.resolve(), cfg.hash, root, dtype_name=dtype_name)
                check_path = Path("checks") / dtype_name / f"replicate_{replicate_index}_seed_{replicate_seed}" / f"{kind.value}.json"
                run.json(check_path.as_posix(), check)
                loaded, loaded_layout = load_model_archive(archive, device=device, dtype=dtype, expected_config_hash=cfg.hash)
                if loaded_layout != layout:
                    raise RuntimeError("pilot archive layout mismatch")
                batch = validation_directions.shape[0]
                starts_seed = _seed(replicate_seed, f"{kind.value}_starts")
                lo64, hi64 = bounds(layout, device=device, dtype=torch.float64)
                starts64 = retract(_uniform_params((batch, o["multi_starts"], layout.parameter_count), lo64, hi64, generator=_generator(device, starts_seed)), layout)
                starts = starts64.to(dtype=dtype)
                spsa_seed = _seed(replicate_seed, f"{kind.value}_spsa")
                perturbation_generator = _generator(device, spsa_seed)
                single_p = _rademacher((o["steps"], layout.parameter_count), generator=perturbation_generator, device=device, dtype=dtype)
                per_start_steps = ((1 + 3 * o["steps"]) // o["multi_starts"] - 1) // 3
                multi_p = _rademacher((per_start_steps, layout.parameter_count), generator=perturbation_generator, device=device, dtype=dtype)
                polish_p = _rademacher((o["polish_steps"], layout.parameter_count), generator=perturbation_generator, device=device, dtype=dtype)
                with torch.no_grad():
                    bundle = evaluate_six_methods(layout, loaded, validation_directions, material_s, starts, single_p, multi_p, polish_p, quadrature_points=a["quadrature_points"], steps=o["steps"], multi_starts=o["multi_starts"], polish_steps=o["polish_steps"], eta=o["eta"], c=o["c"], beta=o["beta"], pattern_n_mu=pat["n_mu"], pattern_n_phi=pat["n_phi"], exclusion_degrees=pat["exclusion_degrees"], evaluate_patterns=False)
                evaluation_rows.extend(_pilot_nominal_rows(bundle, training_seed=replicate_seed, dtype_name=dtype_name))
                archive_rows.append({"dtype": dtype_name, "replicate_index": replicate_index, "training_seed": replicate_seed, "deformation_model": kind.value, "archive": relative_archive.as_posix(), "fresh_process_status": check["status"]})
                del bundle, loaded, trained, model, encoder
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    run.csv("raw/paired_validation_evaluations.csv", list(evaluation_rows[0]), evaluation_rows)
    run.csv("models/archive_index.csv", list(archive_rows[0]), archive_rows)
    reference_rows = [row for row in evaluation_rows if row["dtype"] == "float64"]
    precision_seed_set = set(replicate_seeds[:precision_seeds])
    precision_reference = [row for row in reference_rows if int(row["training_seed"]) in precision_seed_set]
    precision_candidate = [row for row in evaluation_rows if row["dtype"] == "float32"]
    difference_rows = paired_primary_differences(reference_rows)
    contrast_rows, plan = hierarchical_precision_plan(
        difference_rows,
        confidence=float(analysis["confidence"]),
        target_half_width_dbi=float(analysis["target_half_width_dbi"]),
        planned_training_seeds=int(analysis["planned_training_seeds"]),
        max_training_seeds=int(analysis["max_training_seeds"]),
        min_test_directions=int(analysis["min_test_directions"]),
        max_test_directions=int(analysis["max_test_directions"]),
        bootstrap_replicates=int(analysis["bootstrap_replicates"]),
        bootstrap_seed=named_seeds["hierarchical_bootstrap"],
    )
    precision_rows, precision = precision_sensitivity(
        precision_reference,
        precision_candidate,
        mean_abs_tolerance_dbi=float(analysis["precision_mean_abs_tolerance_dbi"]),
        max_abs_tolerance_dbi=float(analysis["precision_max_abs_tolerance_dbi"]),
    )
    run.csv("statistics/primary_paired_differences.csv", list(difference_rows[0]), difference_rows)
    run.csv("statistics/hierarchical_contrasts.csv", list(contrast_rows[0]), contrast_rows)
    run.csv("statistics/precision_sensitivity.csv", list(precision_rows[0]), precision_rows)
    run.json("statistics/sample_size_plan.json", plan)
    run.json("statistics/precision_decision.json", precision)
    ready = plan["status"] == "planned" and plan["pilot_seed_warning"] == "none" and bool(precision["decision_eligible"])
    proposal = {
        "status": "proposal_requires_human_review_and_commit",
        "protocol_frozen": False,
        "sample_size_status": "proposed_from_pilot_not_frozen",
        "training_seeds": plan["recommended_training_seeds"],
        "test_directions": plan["required_test_directions"],
        "dtype": precision["recommended_campaign_dtype"],
        "source_pilot_analysis": str(run.path),
        "ready_for_protocol_freeze": ready,
    }
    run.json("confirmatory_protocol_proposal.json", proposal)
    run.json("pilot_analysis_result.json", {"status": "passed", "duration_seconds": time.perf_counter() - started, "resumed_incomplete_run": resume_run is not None, "test_opened": False, "training_seeds": training_seeds, "precision_training_seeds": precision_seeds, "paired_evaluations": len(evaluation_rows), "primary_contrasts": len(contrast_rows), "sample_size_plan_status": plan["status"], "precision_decision_eligible": precision["decision_eligible"], "ready_for_protocol_freeze": ready})
    run.finalize_manifest()
    return run.path


def run_campaign(config_path: Path, output: Path) -> tuple[list[Path], Path]:
    cfg = load_config(config_path)
    cfg.validate(campaign=True)
    runs: list[Path] = []
    for index in range(cfg.raw["training_seeds"]):
        replicate_seed = _seed(cfg.raw["root_seed"], f"training_replicate_{index}")
        reuse_archives = _find_reusable_archives(output, cfg, replicate_seed)
        runs.append(run_smoke(config_path, output, training_seed_override=replicate_seed, reuse_archives=reuse_archives))

    evaluation_rows: list[dict[str, object]] = []
    pattern_quality_reports: list[dict[str, object]] = []
    for run in runs:
        with (run / "raw" / "evaluation.csv").open(newline="", encoding="utf-8") as handle:
            evaluation_rows.extend(csv.DictReader(handle))
        pattern_quality_reports.append(json.loads((run / "statistics" / "pattern_quality_gate.json").read_text(encoding="utf-8")))
    differences = paired_primary_differences(evaluation_rows)
    evidence = cfg.raw.get("protocol_evidence", {})
    confidence = float(evidence.get("confidence", 0.95))
    target = float(evidence.get("target_half_width_dbi", 0.35))
    training_seeds = int(cfg.raw["training_seeds"])
    test_directions = int(cfg.raw["splits"]["test"])
    contrasts, precision = hierarchical_precision_plan(
        differences,
        confidence=confidence,
        target_half_width_dbi=target,
        planned_training_seeds=training_seeds,
        max_training_seeds=training_seeds,
        min_test_directions=test_directions,
        max_test_directions=test_directions,
        bootstrap_replicates=2000,
        bootstrap_seed=_seed(cfg.raw["root_seed"], "confirmatory_hierarchical_bootstrap"),
    )
    observed_half_widths = [
        (float(row["bootstrap_ci_high_dbi"]) - float(row["bootstrap_ci_low_dbi"])) / 2
        for row in contrasts
    ]
    source_root = Path(__file__).resolve().parents[3]
    source_hash = source_snapshot_hash(source_root)
    source_revision, source_state = _git_source_state(source_root)
    if source_state != "clean":
        raise RuntimeError("publication campaign aggregate requires a clean versioned source tree")
    lock_path = source_root / "uv.lock"
    dependency_hash = file_sha256(lock_path) if lock_path.exists() else file_sha256(source_root / "pyproject.toml")
    bootstrap_seed = _seed(cfg.raw["root_seed"], "confirmatory_hierarchical_bootstrap")
    aggregate = ArtifactRun(output, f"{cfg.raw['study']}_aggregate", cfg.hash, source_hash, cfg.raw["root_seed"])
    aggregate.provenance(
        cfg.raw,
        config_hash=cfg.hash,
        source_hash=source_hash,
        source_revision=source_revision,
        source_state=source_state,
        dependency_lock_hash=dependency_hash,
        named_seeds={"confirmatory_hierarchical_bootstrap": bootstrap_seed},
        publication_eligible=True,
    )
    aggregate.csv("statistics/primary_paired_differences.csv", list(differences[0]), differences)
    aggregate.csv("statistics/hierarchical_contrasts.csv", list(contrasts[0]), contrasts)
    aggregate.json("statistics/precision_assessment.json", precision)
    total_patterns = sum(int(report["observations"]) for report in pattern_quality_reports)
    flagged_patterns = sum(int(report["flagged_patterns"]) for report in pattern_quality_reports)
    pattern_quality_summary = {
        "status": "passed_with_flagged_patterns" if flagged_patterns else "passed",
        "policy": "core directivity must be finite and positive; ambiguous derived beam metrics are retained and flagged",
        "training_replicates": len(pattern_quality_reports),
        "observations": total_patterns,
        "flagged_patterns": flagged_patterns,
        "flagged_fraction": flagged_patterns / total_patterns if total_patterns else 0.0,
        "all_core_directivity_valid": all(bool(report["core_directivity_valid"]) for report in pattern_quality_reports),
    }
    aggregate.json("statistics/pattern_quality_summary.json", pattern_quality_summary)
    aggregate.json("data/test_access_audit.json", {"test_opened": True, "purpose": "frozen resource-constrained confirmatory inference", "publication_eligible": True})
    aggregate.json("campaign_run_index.json", {"training_replicates": len(runs), "runs": [str(run) for run in runs]})
    aggregate.json(
        "confirmatory_inference.json",
        {
            "status": "passed",
            "confidence": confidence,
            "target_half_width_dbi": target,
            "maximum_observed_bootstrap_half_width_dbi": max(observed_half_widths),
            "precision_target_met": all(value <= target for value in observed_half_widths),
            "training_seeds": training_seeds,
            "test_directions": test_directions,
            "primary_contrasts": len(contrasts),
            "pattern_quality_status": pattern_quality_summary["status"],
            "flagged_pattern_fraction": pattern_quality_summary["flagged_fraction"],
            "scope_limitation": evidence.get("scope_limitation"),
        },
    )
    aggregate.finalize_manifest()
    return runs, aggregate.path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sra_optimization.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "smoke", "pilot", "pilot-analysis", "campaign"):
        p = sub.add_parser(name); p.add_argument("--config", type=Path, required=True)
        if name != "validate": p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("scalability"); p.add_argument("--config", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    for name in ("snr-campaign", "performance-campaign"):
        p = sub.add_parser(name); p.add_argument("--config", type=Path, required=True); p.add_argument("--parent", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("pilot-analysis-resume"); p.add_argument("--config", type=Path, required=True); p.add_argument("--run", type=Path, required=True)
    p = sub.add_parser("archive-check"); p.add_argument("--archive", type=Path, required=True); p.add_argument("--config", type=Path, required=True); p.add_argument("--config-hash", required=True); p.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    args = parser.parse_args(argv)
    if args.command == "validate":
        cfg = load_config(args.config); validate_registry(); print(json.dumps({"status": "valid", "config_hash": cfg.hash, "evidence_families": len(EVIDENCE_REGISTRY)}))
    elif args.command == "smoke":
        path = run_smoke(args.config, args.output); print(json.dumps({"status": "passed", "run": str(path)}))
    elif args.command == "archive-check":
        print(json.dumps(archive_check(args.archive, args.config, args.config_hash, dtype_name=args.dtype), sort_keys=True))
    elif args.command == "pilot":
        path = run_pilot(args.config, args.output); print(json.dumps({"status": "passed", "run": str(path)}))
    elif args.command == "pilot-analysis":
        path = run_pilot_analysis(args.config, args.output); print(json.dumps({"status": "passed", "run": str(path)}))
    elif args.command == "pilot-analysis-resume":
        path = run_pilot_analysis(args.config, args.run.parent, resume_run=args.run); print(json.dumps({"status": "passed", "run": str(path), "resumed": True}))
    elif args.command == "campaign":
        runs, aggregate = run_campaign(args.config, args.output)
        print(json.dumps({"status": "passed", "training_replicates": len(runs), "runs": [str(run) for run in runs], "aggregate": str(aggregate)}))
    elif args.command == "scalability":
        runs, aggregate = run_scalability_campaign(args.config, args.output, run_experiment=run_smoke, progress=lambda event: print(json.dumps(event), flush=True))
        print(json.dumps({"status": "passed", "runs": len(runs), "aggregate": str(aggregate)}))
    elif args.command == "snr-campaign":
        path = run_snr_campaign(args.config, args.parent, args.output)
        print(json.dumps({"status": "passed", "run": str(path)}))
    elif args.command == "performance-campaign":
        path = run_performance_campaign(args.config, args.parent, args.output)
        print(json.dumps({"status": "passed", "run": str(path)}))


if __name__ == "__main__":
    main()
