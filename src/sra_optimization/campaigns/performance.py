from __future__ import annotations

import math
from pathlib import Path
import platform
import subprocess
import time

import torch

from sra_optimization.artifacts import ArtifactRun
from sra_optimization.constraints import bounds, retract
from sra_optimization.experiments.evaluation import objective_factory
from sra_optimization.geometry import element_material_coordinates
from sra_optimization.model_archive import load_model_archive
from sra_optimization.optim import SPSAState, initialize_state, run_spsa

from .common import canonical_hash, manifest_hash, named_seed, read_csv, read_json, require_keys, source_metadata


def _validate(config: dict[str, object]) -> None:
    require_keys(
        config,
        {
            "schema_version", "campaign_kind", "study", "publication_eligible", "protocol_frozen", "device",
            "dtype", "root_seed", "array_sizes", "batch_sizes", "warmup_repetitions", "timed_repetitions",
            "report_percentiles", "methods", "metrics",
        },
        context="performance campaign",
    )
    if config["schema_version"] != 1 or config["campaign_kind"] != "hardware_performance":
        raise ValueError("unsupported performance campaign schema")
    if not config["protocol_frozen"]:
        raise RuntimeError("performance protocol must be frozen before execution")
    if min(int(config["warmup_repetitions"]), int(config["timed_repetitions"])) < 1:
        raise ValueError("performance repetitions must be positive")


def _rademacher(shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.randint(0, 2, shape, generator=generator, device=device, dtype=torch.int64).to(dtype).mul(2).sub(1)


def _uniform(shape: tuple[int, ...], lo: torch.Tensor, hi: torch.Tensor, *, generator: torch.Generator) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(shape, generator=generator, device=lo.device, dtype=lo.dtype)


def _select_best_start(state: SPSAState) -> SPSAState:
    idx = state.incumbent.argmax(dim=-1)
    pidx = idx[..., None, None].expand(*idx.shape, 1, state.params.shape[-1])
    midx = idx[..., None, None].expand(*idx.shape, 1, state.momentum.shape[-1])
    return SPSAState(
        params=torch.gather(state.params, -2, pidx).squeeze(-2),
        incumbent=torch.gather(state.incumbent, -1, idx[..., None]).squeeze(-1),
        iteration=state.iteration,
        momentum=torch.gather(state.momentum, -2, midx).squeeze(-2),
        evaluation_count=state.evaluation_count.sum(dim=-1),
        perturbation_position=state.perturbation_position,
        accepted=torch.gather(state.accepted, -1, idx[..., None]).squeeze(-1),
    )


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100
    low = math.floor(position); high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - position) + ordered[high] * (position - low)


def _parent_runs(parent: Path, array_sizes: set[int]) -> list[tuple[int, Path]]:
    entries = read_json(parent / "campaign_run_index.json").get("runs")
    if not isinstance(entries, list):
        raise ValueError("performance parent has no run index")
    selected: dict[int, Path] = {}
    for entry in entries:
        if not isinstance(entry, dict) or "array_size" not in entry:
            raise ValueError("performance parent must be a scalability aggregate")
        na = int(entry["array_size"])
        if na in array_sizes and na not in selected:
            selected[na] = Path(str(entry["run"]))
    missing = array_sizes - selected.keys()
    if missing:
        raise ValueError(f"performance parent is missing array sizes: {sorted(missing)}")
    return sorted(selected.items())


def _nvidia_driver_version() -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip().splitlines()
        return result[0].strip() if result else None
    except (OSError, subprocess.CalledProcessError):
        return None


def run_performance_campaign(config_path: Path, parent: Path, output: Path) -> Path:
    config = read_json(config_path)
    _validate(config)
    parent = parent.resolve()
    parent_hash = manifest_hash(parent)
    root = Path(__file__).resolve().parents[3]
    metadata = source_metadata(root)
    if config["publication_eligible"] and metadata["source_state"] != "clean":
        raise RuntimeError("publication performance campaign requires a clean versioned source tree")
    execution_config = {**config, "parent_manifest_sha256": parent_hash}
    config_hash = canonical_hash(execution_config)
    existing = (output / str(config["study"]) / config_hash / metadata["source_hash"] / f"seed_{int(config['root_seed'])}").resolve()
    if (existing / "manifest.json").is_file():
        return existing
    device = torch.device(str(config["device"]))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    dtype = {"float32": torch.float32, "float64": torch.float64}[str(config["dtype"])]
    synchronize = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    methods = {str(value) for value in config["methods"]}
    allowed = {
        "standalone_trained_encoder", "du_spsa", "du_spsa_plus_fixed_polish",
        "single_start_projected_spsa", "validation_optimized_multistart_projected_spsa",
    }
    if not methods <= allowed:
        raise ValueError(f"unsupported performance methods: {sorted(methods - allowed)}")
    raw_rows: list[dict[str, object]] = []
    archive_rows: list[dict[str, object]] = []
    warmups = int(config["warmup_repetitions"])
    repetitions = int(config["timed_repetitions"])
    for array_size, parent_run in _parent_runs(parent, {int(value) for value in config["array_sizes"]}):
        provenance = read_json(parent_run / "provenance.json")
        experiment = provenance["configuration"]
        if not isinstance(experiment, dict):
            raise ValueError("parent experiment configuration is malformed")
        direction_rows = read_csv(parent_run / "data" / "directions.csv")
        test_vectors = torch.tensor(
            [[float(row[axis]) for axis in ("x", "y", "z")] for row in direction_rows if row["split"] == "test"],
            device=device,
            dtype=dtype,
        )
        a = experiment["array"]; o = experiment["optimizer"]
        material = element_material_coordinates(int(a["elements_per_tentacle"]), device=device, dtype=dtype)
        for model_name in ("2smm", "swmm"):
            archive = parent_run / "models" / model_name
            for repetition in range(warmups):
                synchronize(); start = time.perf_counter_ns()
                loaded_model, loaded_layout = load_model_archive(archive, device=device, dtype=dtype, expected_config_hash=str(provenance["configuration_hash"]))
                synchronize()
                archive_rows.append({"array_size": array_size, "deformation_model": model_name, "repetition": repetition, "load_latency_ms": (time.perf_counter_ns() - start) / 1e6})
                del loaded_model, loaded_layout
                if device.type == "cuda": torch.cuda.empty_cache()
            model, layout = load_model_archive(archive, device=device, dtype=dtype, expected_config_hash=str(provenance["configuration_hash"]))
            lo, hi = bounds(layout, device=device, dtype=dtype)
            repair = lambda value, layout=layout: retract(value, layout)
            for batch_size in [int(value) for value in config["batch_sizes"]]:
                if batch_size > test_vectors.shape[0]:
                    raise ValueError(f"batch size {batch_size} exceeds parent test directions")
                directions = test_vectors[:batch_size]
                objective = objective_factory(layout, material, int(a["quadrature_points"]), directions, chunk_size=max(1, int(a["tentacles"])))
                seed = named_seed(int(config["root_seed"]), f"na{array_size}:{model_name}:batch{batch_size}")
                generator = torch.Generator(device=device).manual_seed(seed)
                starts = repair(_uniform((batch_size, int(o["multi_starts"]), layout.parameter_count), lo, hi, generator=generator))
                single_p = _rademacher((int(o["steps"]), layout.parameter_count), generator=generator, device=device, dtype=dtype)
                multi_steps = ((1 + 3 * int(o["steps"])) // int(o["multi_starts"]) - 1) // 3
                multi_p = _rademacher((multi_steps, layout.parameter_count), generator=generator, device=device, dtype=dtype)
                polish_p = _rademacher((int(o["polish_steps"]), layout.parameter_count), generator=generator, device=device, dtype=dtype)

                def encoder_only():
                    return initialize_state(repair(model.encoder(directions)), objective, repair)

                def du_only():
                    return model.unfold(directions, objective, repair)[0]

                def du_polish():
                    state, _ = model.unfold(directions, objective, repair)
                    combined = torch.cat((model.fixed_perturbations, polish_p), dim=0)
                    return run_spsa(state, objective, repair, combined, steps=int(o["polish_steps"]), eta0=float(o["eta"]), c0=float(o["c"]), beta=float(o["beta"]))[0]

                def single_start():
                    state = initialize_state(starts[:, 0], objective, repair)
                    return run_spsa(state, objective, repair, single_p, steps=int(o["steps"]), eta0=float(o["eta"]), c0=float(o["c"]), beta=float(o["beta"]))[0]

                def multi_start():
                    state = initialize_state(starts, objective, repair)
                    state = run_spsa(state, objective, repair, multi_p, steps=multi_steps, eta0=float(o["eta"]), c0=float(o["c"]), beta=float(o["beta"]))[0]
                    return _select_best_start(state)

                closures = {
                    "standalone_trained_encoder": (encoder_only, 1),
                    "du_spsa": (du_only, 1 + 3 * int(o["steps"])),
                    "du_spsa_plus_fixed_polish": (du_polish, 1 + 3 * (int(o["steps"]) + int(o["polish_steps"]))),
                    "single_start_projected_spsa": (single_start, 1 + 3 * int(o["steps"])),
                    "validation_optimized_multistart_projected_spsa": (multi_start, 1 + 3 * int(o["steps"])),
                }
                for method in sorted(methods):
                    fn, objective_evaluations = closures[method]
                    with torch.no_grad():
                        for _ in range(warmups):
                            result = fn(); synchronize(); del result
                        for repetition in range(repetitions):
                            if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
                            synchronize(); start = time.perf_counter_ns()
                            result = fn(); synchronize()
                            latency = (time.perf_counter_ns() - start) / 1e6
                            allocated = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
                            reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
                            del result
                            raw_rows.append({
                                "array_size": array_size,
                                "deformation_model": model_name,
                                "method": method,
                                "batch_size": batch_size,
                                "cold_warm": "warm",
                                "repetition": repetition,
                                "latency_ms": latency,
                                "directions_per_second": 1000 * batch_size / latency,
                                "peak_cuda_allocated_bytes": allocated,
                                "peak_cuda_reserved_bytes": reserved,
                                "objective_evaluations_per_direction": objective_evaluations,
                            })
            del model
            if device.type == "cuda": torch.cuda.empty_cache()
    grouped: dict[tuple[int, str, str, int], list[dict[str, object]]] = {}
    for row in raw_rows:
        key = (int(row["array_size"]), str(row["deformation_model"]), str(row["method"]), int(row["batch_size"]))
        grouped.setdefault(key, []).append(row)
    summary_rows = []
    for (na, model, method, batch), values in sorted(grouped.items()):
        latencies = [float(row["latency_ms"]) for row in values]
        summary_rows.append({
            "array_size": na,
            "deformation_model": model,
            "method": method,
            "batch_size": batch,
            "repetitions": len(values),
            "median_latency_ms": _percentile(latencies, 50),
            "p95_latency_ms": _percentile(latencies, 95),
            "median_directions_per_second": 1000 * batch / _percentile(latencies, 50),
            "peak_cuda_allocated_bytes": max(int(row["peak_cuda_allocated_bytes"]) for row in values),
            "peak_cuda_reserved_bytes": max(int(row["peak_cuda_reserved_bytes"]) for row in values),
            "objective_evaluations_per_direction": int(values[0]["objective_evaluations_per_direction"]),
        })
    run = ArtifactRun(output, str(config["study"]), config_hash, metadata["source_hash"], int(config["root_seed"]))
    run.provenance(
        execution_config,
        config_hash=config_hash,
        source_hash=metadata["source_hash"],
        source_revision=metadata["source_revision"],
        source_state=metadata["source_state"],
        dependency_lock_hash=metadata["dependency_hash"],
        named_seeds={"benchmark_root": int(config["root_seed"])},
        publication_eligible=bool(config["publication_eligible"]),
        parent_artifact_hashes=[parent_hash],
    )
    run.csv("raw/performance.csv", list(raw_rows[0]), raw_rows)
    run.csv("raw/archive_load.csv", list(archive_rows[0]), archive_rows)
    run.csv("statistics/performance_summary.csv", list(summary_rows[0]), summary_rows)
    run.json("experiment_registry.json", {"E10": {"status": "generated", "artifacts": ["raw/performance.csv", "raw/archive_load.csv"], "timing_policy": "warm synchronized repetitions; archive load reported separately"}})
    run.json("parent_artifact.json", {"path": str(parent), "manifest_sha256": parent_hash})
    run.json("hardware_context.json", {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__, "cuda_version": torch.version.cuda, "nvidia_driver_version": _nvidia_driver_version(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "device": str(device), "dtype": str(dtype)})
    run.json("performance_result.json", {"status": "passed", "array_sizes": config["array_sizes"], "batch_sizes": config["batch_sizes"], "methods": sorted(methods), "timed_repetitions": repetitions, "scope_limitation": config.get("scope_limitation")})
    run.finalize_manifest()
    return run.path
