from __future__ import annotations

import math
from pathlib import Path
from statistics import mean, stdev

import torch

from sra_optimization.artifacts import ArtifactRun
from sra_optimization.experiments import geometry_dependent_los_channel, mrt_sum_rate
from sra_optimization.geometry import angles_to_unit

from .common import canonical_hash, manifest_hash, named_seed, read_csv, read_json, require_keys, source_metadata


_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def _validate(config: dict[str, object]) -> None:
    require_keys(
        config,
        {
            "schema_version", "campaign_kind", "study", "publication_eligible", "protocol_frozen", "device",
            "dtype", "root_seed", "users", "channel_scenarios", "snr_db", "minimum_user_separation_degrees",
            "methods", "direction_id", "confidence", "bootstrap_replicates", "channel_model",
        },
        context="SNR campaign",
    )
    if config["schema_version"] != 1 or config["campaign_kind"] != "geometry_dependent_snr":
        raise ValueError("unsupported SNR campaign schema")
    if not config["protocol_frozen"]:
        raise RuntimeError("SNR protocol must be frozen before execution")
    if int(config["users"]) < 2 or int(config["channel_scenarios"]) < 2:
        raise ValueError("SNR campaign requires at least two users and two scenarios")
    if int(config["bootstrap_replicates"]) < 100:
        raise ValueError("SNR campaign requires at least 100 bootstrap replicates")
    if float(config["confidence"]) != 0.95:
        raise ValueError("current SNR release implementation requires confidence=0.95")
    channel = config["channel_model"]
    if not isinstance(channel, dict) or channel.get("name") != "paired_geometry_dependent_los":
        raise ValueError("only the preregistered paired geometry-dependent LOS channel is supported")


def _directions(
    scenarios: int,
    users: int,
    minimum_degrees: float,
    target: torch.Tensor,
    *,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    directions = torch.empty((scenarios, users, 3), dtype=torch.float64)
    theta = torch.empty((scenarios, users), dtype=torch.float64)
    phi = torch.empty((scenarios, users), dtype=torch.float64)
    target = target.to(dtype=torch.float64, device="cpu")
    target_theta = torch.acos(target[2].clamp(-1, 1))
    target_phi = torch.remainder(torch.atan2(target[1], target[0]), 2 * torch.pi)
    cosine_limit = math.cos(math.radians(minimum_degrees))
    for scenario in range(scenarios):
        accepted = [target]
        theta[scenario, 0] = target_theta
        phi[scenario, 0] = target_phi
        directions[scenario, 0] = target
        for user in range(1, users):
            for _attempt in range(10000):
                draw = torch.rand((2,), generator=generator, dtype=torch.float64)
                candidate_theta = torch.acos(draw[0])
                candidate_phi = 2 * torch.pi * draw[1]
                candidate = angles_to_unit(candidate_theta, candidate_phi)
                if all(float(torch.dot(candidate, other)) <= cosine_limit for other in accepted):
                    accepted.append(candidate)
                    theta[scenario, user] = candidate_theta
                    phi[scenario, user] = candidate_phi
                    directions[scenario, user] = candidate
                    break
            else:
                raise RuntimeError("could not generate separated paired user directions")
    return theta, phi, directions


def _geometry_index(parent: Path, direction_id: int, methods: set[str]) -> list[dict[str, object]]:
    index = read_json(parent / "campaign_run_index.json")
    entries = index.get("runs")
    if not isinstance(entries, list) or not entries:
        raise ValueError("parent campaign index has no runs")
    geometries: list[dict[str, object]] = []
    for entry in entries:
        if not isinstance(entry, dict) or "array_size" not in entry:
            raise ValueError("SNR parent must be a scalability aggregate with array-size run metadata")
        run = Path(str(entry["run"]))
        position_rows = read_csv(run / "raw" / "element_positions.csv")
        selected: dict[str, list[dict[str, str]]] = {}
        for row in position_rows:
            parts = row["observation_id"].split(":")
            if len(parts) != 4:
                raise ValueError(f"malformed observation id: {row['observation_id']}")
            model, method, seed, observed_direction = parts
            if method in methods and int(observed_direction) == direction_id:
                selected.setdefault(row["observation_id"], []).append(row)
        for observation_id, rows in selected.items():
            rows.sort(key=lambda row: int(row["element_index"]))
            model, method, seed, _ = observation_id.split(":")
            geometries.append({
                "array_size": int(entry["array_size"]),
                "training_seed": int(seed),
                "deformation_model": model,
                "method": method,
                "observation_id": observation_id,
                "positions": torch.tensor([[float(row[axis]) for axis in ("x_lambda", "y_lambda", "z_lambda")] for row in rows], dtype=torch.float64),
            })
    if not geometries:
        raise RuntimeError("no matching parent geometries were found")
    return geometries


def _curve_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    per_seed: dict[tuple[int, str, str, float, int], list[float]] = {}
    for row in rows:
        key = (int(row["array_size"]), str(row["deformation_model"]), str(row["method"]), float(row["snr_db"]), int(row["training_seed"]))
        per_seed.setdefault(key, []).append(float(row["sum_rate_bits_per_s_hz"]))
    grouped: dict[tuple[int, str, str, float], list[float]] = {}
    for (na, model, method, snr, _seed), values in per_seed.items():
        grouped.setdefault((na, model, method, snr), []).append(mean(values))
    output: list[dict[str, object]] = []
    for (na, model, method, snr), values in sorted(grouped.items()):
        n = len(values); center = mean(values)
        half = _T95.get(n - 1, 1.96) * stdev(values) / math.sqrt(n) if n > 1 else math.nan
        output.append({"array_size": na, "deformation_model": model, "method": method, "snr_db": snr, "training_seeds": n, "mean_sum_rate_bits_per_s_hz": center, "ci95_low": center - half, "ci95_high": center + half})
    return output


def _primary_bootstrap(rows: list[dict[str, object]], *, replicates: int, seed: int) -> list[dict[str, object]]:
    reference = "single_start_projected_spsa"
    candidate = "du_spsa_plus_fixed_polish"
    paired: dict[tuple[int, str, int, int], dict[str, float]] = {}
    max_snr = max(float(row["snr_db"]) for row in rows)
    for row in rows:
        if float(row["snr_db"]) != max_snr or row["method"] not in {reference, candidate}:
            continue
        key = (int(row["array_size"]), str(row["deformation_model"]), int(row["training_seed"]), int(row["scenario_id"]))
        paired.setdefault(key, {})[str(row["method"])] = float(row["sum_rate_bits_per_s_hz"])
    groups: dict[tuple[int, str], dict[int, list[float]]] = {}
    for (na, model, training_seed, _scenario), values in paired.items():
        if set(values) == {reference, candidate}:
            groups.setdefault((na, model), {}).setdefault(training_seed, []).append(values[candidate] - values[reference])
    generator = torch.Generator(device="cpu").manual_seed(seed)
    output = []
    for (na, model), by_seed in sorted(groups.items()):
        seeds = sorted(by_seed)
        matrix = torch.tensor([by_seed[value] for value in seeds], dtype=torch.float64)
        if len({len(values) for values in by_seed.values()}) != 1:
            raise RuntimeError("incomplete paired SNR scenario matrix")
        boot = torch.empty((replicates,), dtype=torch.float64)
        for draw in range(replicates):
            seed_idx = torch.randint(len(seeds), (len(seeds),), generator=generator)
            sampled = matrix[seed_idx]
            scenario_idx = torch.randint(matrix.shape[1], (len(seeds), matrix.shape[1]), generator=generator)
            boot[draw] = sampled.gather(1, scenario_idx).mean()
        observed = float(matrix.mean())
        low, high = torch.quantile(boot, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
        output.append({
            "array_size": na,
            "deformation_model": model,
            "snr_db": max_snr,
            "candidate": candidate,
            "reference": reference,
            "training_seeds": len(seeds),
            "scenarios_per_seed": matrix.shape[1],
            "mean_paired_gain_bits_per_s_hz": observed,
            "bootstrap_ci95_low": low,
            "bootstrap_ci95_high": high,
            "probability_gain_positive": float((boot > 0).to(torch.float64).mean()),
        })
    return output


def run_snr_campaign(config_path: Path, parent: Path, output: Path) -> Path:
    config = read_json(config_path)
    _validate(config)
    parent = parent.resolve()
    parent_hash = manifest_hash(parent)
    root = Path(__file__).resolve().parents[3]
    metadata = source_metadata(root)
    if config["publication_eligible"] and metadata["source_state"] != "clean":
        raise RuntimeError("publication SNR campaign requires a clean versioned source tree")
    execution_config = {**config, "parent_manifest_sha256": parent_hash}
    config_hash = canonical_hash(execution_config)
    existing = (output / str(config["study"]) / config_hash / metadata["source_hash"] / f"seed_{int(config['root_seed'])}").resolve()
    if (existing / "manifest.json").is_file():
        return existing
    device = torch.device(str(config["device"]))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    dtype = {"float32": torch.float32, "float64": torch.float64}[str(config["dtype"])]
    methods = {str(value) for value in config["methods"]}
    geometries = _geometry_index(parent, int(config["direction_id"]), methods)

    first_run = Path(str(read_json(parent / "campaign_run_index.json")["runs"][0]["run"]))
    direction_rows = read_csv(first_run / "data" / "directions.csv")
    target_row = next(row for row in direction_rows if row["split"] == "test" and int(row["direction_id"]) == int(config["direction_id"]))
    target = torch.tensor([float(target_row[axis]) for axis in ("x", "y", "z")], dtype=torch.float64)
    scenario_seed = named_seed(int(config["root_seed"]), "paired_user_scenarios")
    theta, phi, user_directions = _directions(
        int(config["channel_scenarios"]),
        int(config["users"]),
        float(config["minimum_user_separation_degrees"]),
        target,
        generator=torch.Generator(device="cpu").manual_seed(scenario_seed),
    )
    phase_generator = torch.Generator(device="cpu").manual_seed(named_seed(int(config["root_seed"]), "path_gain_phases"))
    phases = 2 * torch.pi * torch.rand((int(config["channel_scenarios"]), int(config["users"])), generator=phase_generator, dtype=torch.float64)
    magnitude = float(config["channel_model"]["path_gain_magnitude"])
    gains = torch.polar(torch.full_like(phases, magnitude), phases)
    scenario_rows = []
    for scenario in range(theta.shape[0]):
        for user in range(theta.shape[1]):
            scenario_rows.append({"scenario_id": scenario, "user_id": user, "theta_rad": float(theta[scenario, user]), "phi_rad": float(phi[scenario, user]), "x": float(user_directions[scenario, user, 0]), "y": float(user_directions[scenario, user, 1]), "z": float(user_directions[scenario, user, 2]), "path_gain_phase_rad": float(phases[scenario, user]), "path_gain_magnitude": magnitude})

    raw_rows: list[dict[str, object]] = []
    user_directions_device = user_directions.to(device=device, dtype=dtype)
    gains_device = gains.to(device=device, dtype=torch.complex64 if dtype == torch.float32 else torch.complex128)
    for geometry in geometries:
        positions = geometry["positions"].to(device=device, dtype=dtype)
        expanded = positions.unsqueeze(0).expand(user_directions_device.shape[0], -1, -1)
        channel = geometry_dependent_los_channel(expanded, user_directions_device, gains_device)
        for snr_db in [float(value) for value in config["snr_db"]]:
            snr = torch.full((channel.shape[0],), 10 ** (snr_db / 10), device=device, dtype=dtype)
            rates = mrt_sum_rate(channel, snr).detach().cpu().tolist()
            for scenario_id, value in enumerate(rates):
                raw_rows.append({
                    "array_size": geometry["array_size"],
                    "training_seed": geometry["training_seed"],
                    "deformation_model": geometry["deformation_model"],
                    "method": geometry["method"],
                    "direction_id": int(config["direction_id"]),
                    "scenario_id": scenario_id,
                    "snr_db": snr_db,
                    "sum_rate_bits_per_s_hz": value,
                })
        del channel
    summary = _curve_summary(raw_rows)
    bootstrap_seed = named_seed(int(config["root_seed"]), "hierarchical_paired_bootstrap")
    contrasts = _primary_bootstrap(raw_rows, replicates=int(config["bootstrap_replicates"]), seed=bootstrap_seed)
    run = ArtifactRun(output, str(config["study"]), config_hash, metadata["source_hash"], int(config["root_seed"]))
    run.provenance(
        execution_config,
        config_hash=config_hash,
        source_hash=metadata["source_hash"],
        source_revision=metadata["source_revision"],
        source_state=metadata["source_state"],
        dependency_lock_hash=metadata["dependency_hash"],
        named_seeds={"paired_user_scenarios": scenario_seed, "hierarchical_paired_bootstrap": bootstrap_seed},
        publication_eligible=bool(config["publication_eligible"]),
        parent_artifact_hashes=[parent_hash],
    )
    run.csv("data/channel_scenarios.csv", list(scenario_rows[0]), scenario_rows)
    run.csv("raw/sum_rate.csv", list(raw_rows[0]), raw_rows)
    run.csv("statistics/sum_rate_curves.csv", list(summary[0]), summary)
    run.csv("statistics/primary_snr_contrasts.csv", list(contrasts[0]), contrasts)
    run.json("experiment_registry.json", {"E11": {"status": "generated", "channel_model": config["channel_model"]["name"], "artifacts": ["data/channel_scenarios.csv", "raw/sum_rate.csv"], "conditional_scope": config.get("scope_limitation")}})
    run.json("parent_artifact.json", {"path": str(parent), "manifest_sha256": parent_hash, "consumer_direction_id": int(config["direction_id"])})
    run.json("snr_result.json", {"status": "passed", "channel_model": config["channel_model"]["name"], "geometries": len(geometries), "scenarios": int(config["channel_scenarios"]), "snr_levels": len(config["snr_db"]), "raw_observations": len(raw_rows), "scope_limitation": config.get("scope_limitation")})
    run.finalize_manifest()
    return run.path
