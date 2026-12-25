from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from sra_optimization.constraints import bounds
from sra_optimization.models import DirectionEncoder, DUSPSA
from sra_optimization.training import TrainingResult
from sra_optimization.types import ModelKind, ModelLayout


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json_write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def archive_model(
    target: Path,
    result: TrainingResult,
    layout: ModelLayout,
    *,
    hidden: int,
    encoder_depth: int,
    root_seed: int,
    config_hash: str,
    dependency_lock_hash: str,
) -> Path:
    """Write exactly one immutable final inference archive using atomic rename."""
    target = target.resolve()
    if target.exists():
        raise FileExistsError(f"immutable model archive already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        weights = temp / "weights.safetensors"
        save_file({k: v.detach().contiguous().cpu() for k, v in result.model.state_dict().items()}, str(weights))
        checksum = _sha256(weights)
        architecture = {
            "id": result.model.architecture_id,
            "encoder_id": result.model.encoder.architecture_id,
            "kind": layout.kind.value,
            "tentacles": layout.tentacles,
            "segments": layout.segments,
            "parameter_count": layout.parameter_count,
            "hidden": hidden,
            "encoder_depth": encoder_depth,
            "du_depth": result.model.depth,
        }
        _json_write(temp / "architecture.json", architecture)
        _json_write(temp / "training_config.json", {"root_seed": root_seed, "selection_rule": "maximum mean validation log-directivity", "epochs_completed": len(result.history), "config_hash": config_hash})
        with (temp / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "validation_log_directivity"])
            writer.writeheader(); writer.writerows(result.history)
        with (temp / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as f:
            fields = ["fixture_id", "x", "y", "z", "objective"] + [f"p_{i}" for i in range(layout.parameter_count)]
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
            dirs = result.validation_directions.detach().cpu().tolist()
            pars = result.validation_params.detach().cpu().tolist()
            vals = result.validation_objective.detach().cpu().tolist()
            for i, (d, p, v) in enumerate(zip(dirs, pars, vals, strict=True)):
                row = {"fixture_id": i, "x": d[0], "y": d[1], "z": d[2], "objective": v}
                row.update({f"p_{j}": x for j, x in enumerate(p)})
                writer.writerow(row)
        with (temp / "fixed_inference_perturbations.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f); writer.writerow(["layer"] + [f"p_{i}" for i in range(layout.parameter_count)])
            for i, row in enumerate(result.model.fixed_perturbations.detach().cpu().tolist()): writer.writerow([i] + row)
        manifest = {
            "schema_version": 1,
            "archive_kind": "final_inference_model",
            "immutable": True,
            "resume_supported": False,
            "selected_epoch": result.selected_epoch,
            "weights_sha256": checksum,
            "config_hash": config_hash,
            "dependency_lock_hash": dependency_lock_hash,
            "tensor_schema": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in result.model.state_dict().items()},
            "forbidden_state": ["optimizer", "scheduler", "dataloader", "partial_epoch"],
        }
        _json_write(temp / "model_manifest.json", manifest)
        verify_archive(temp)
        os.replace(temp, target)
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return target


def verify_archive(path: Path) -> dict[str, Any]:
    manifest = json.loads((path / "model_manifest.json").read_text(encoding="utf-8"))
    if manifest["archive_kind"] != "final_inference_model" or manifest.get("resume_supported"):
        raise ValueError("not a valid final inference archive")
    actual = _sha256(path / "weights.safetensors")
    if actual != manifest["weights_sha256"]:
        raise ValueError("model checksum mismatch")
    names = set(load_file(str(path / "weights.safetensors"), device="cpu"))
    if names != set(manifest["tensor_schema"]):
        raise ValueError("tensor schema mismatch")
    return manifest


def load_model_archive(path: Path, *, device: torch.device, dtype: torch.dtype, expected_config_hash: str | None = None) -> tuple[DUSPSA, ModelLayout]:
    manifest = verify_archive(path)
    if expected_config_hash is not None and manifest["config_hash"] != expected_config_hash:
        raise ValueError("archive/config lineage mismatch")
    a = json.loads((path / "architecture.json").read_text(encoding="utf-8"))
    layout = ModelLayout(ModelKind(a["kind"]), a["tentacles"], a["segments"])
    lo, hi = bounds(layout, device=device, dtype=dtype)
    state = load_file(str(path / "weights.safetensors"), device=str(device))
    perturbations = state["fixed_perturbations"].to(dtype=dtype)
    init_generator = torch.Generator(device=device).manual_seed(0)
    encoder = DirectionEncoder(layout.parameter_count, a["hidden"], a["encoder_depth"], lo, hi, generator=init_generator).to(device=device, dtype=dtype)
    model = DUSPSA(encoder, layout.parameter_count, a["du_depth"], perturbations, eta=0.01, c=0.01, beta=0.5).to(device=device, dtype=dtype)
    model.load_state_dict({k: v.to(dtype=dtype) if v.is_floating_point() else v for k, v in state.items()})
    model.eval()
    return model, layout
