from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class ExperimentConfig:
    raw: dict[str, Any]

    @property
    def hash(self) -> str:
        canonical = json.dumps(self.raw, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    @property
    def device(self) -> torch.device:
        requested = self.raw["device"]
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        return torch.device(requested)

    @property
    def dtype(self) -> torch.dtype:
        return {"float32": torch.float32, "float64": torch.float64}[self.raw["dtype"]]

    def validate(self, *, campaign: bool = False) -> None:
        required = {"schema_version", "study", "publication_eligible", "device", "dtype", "root_seed", "array", "splits", "optimizer", "training", "patterns"}
        missing = required - self.raw.keys()
        if missing:
            raise ValueError(f"missing configuration fields: {sorted(missing)}")
        if self.raw["schema_version"] != 1:
            raise ValueError("unsupported configuration schema")
        if self.raw["dtype"] not in {"float32", "float64"}:
            raise ValueError("dtype must be float32 or float64")
        a = self.raw["array"]
        if min(a["tentacles"], a["elements_per_tentacle"], a["segments"], a["quadrature_points"]) < 1:
            raise ValueError("array dimensions must be positive")
        if a["segments"] < 2:
            raise ValueError("SWMM requires at least two segments")
        if self.raw["optimizer"]["multi_starts"] < 2:
            raise ValueError("multi-start arm requires at least two starts")
        budget = 1 + 3 * self.raw["optimizer"]["steps"]
        starts = self.raw["optimizer"]["multi_starts"]
        if budget % starts or ((budget // starts) - 1) % 3:
            raise ValueError("single/multi-start budgets do not admit an exact equal allocation")
        if not (0 <= self.raw["optimizer"]["beta"] < 1):
            raise ValueError("beta must be in [0,1)")
        microbatch_size = self.raw["training"].get("microbatch_size")
        if microbatch_size is not None and (not isinstance(microbatch_size, int) or microbatch_size < 1):
            raise ValueError("training microbatch_size must be a positive integer")
        evaluation_batch_size = self.raw["training"].get("evaluation_batch_size")
        if evaluation_batch_size is not None and (not isinstance(evaluation_batch_size, int) or evaluation_batch_size < 1):
            raise ValueError("training evaluation_batch_size must be a positive integer")
        fixed_direction = self.raw.get("fixed_test_direction_degrees")
        if fixed_direction is not None:
            if set(fixed_direction) != {"theta", "phi"}:
                raise ValueError("fixed_test_direction_degrees requires theta and phi")
            theta = float(fixed_direction["theta"])
            phi = float(fixed_direction["phi"])
            if not (0 <= theta <= 180 and 0 <= phi < 360):
                raise ValueError("fixed test direction must satisfy 0 <= theta <= 180 and 0 <= phi < 360")
            if self.raw["splits"]["test"] < 1:
                raise ValueError("fixed test direction requires at least one test observation")
        pattern_scope = self.raw.get("pattern_evaluation_scope", "all_test_directions")
        if pattern_scope not in {"all_test_directions", "common_direction_only"}:
            raise ValueError("pattern_evaluation_scope must be all_test_directions or common_direction_only")
        if pattern_scope == "common_direction_only" and fixed_direction is None:
            raise ValueError("common-direction-only pattern evaluation requires fixed_test_direction_degrees")
        if campaign:
            if not self.raw.get("protocol_frozen", False):
                raise RuntimeError("confirmatory protocol is not frozen")
            if self.raw.get("sample_size_status") != "frozen_from_pilot":
                raise RuntimeError("confirmatory sample size has not been frozen from pilot")
            if self.raw["splits"]["test"] <= 0:
                raise RuntimeError("confirmatory test sample size is unset")
            training_seeds = self.raw.get("training_seeds", 0)
            if training_seeds < 10:
                evidence = self.raw.get("protocol_evidence", {})
                constrained = evidence.get("design_status") == "resource_constrained_publication"
                planned_seeds = evidence.get("planned_training_seeds")
                planned_directions = evidence.get("planned_test_directions")
                target = evidence.get("target_half_width_dbi")
                expected = evidence.get("worst_expected_half_width_dbi")
                valid_plan = (
                    constrained
                    and isinstance(planned_seeds, int)
                    and planned_seeds >= 5
                    and training_seeds == planned_seeds
                    and self.raw["splits"]["test"] == planned_directions
                    and isinstance(target, (int, float))
                    and isinstance(expected, (int, float))
                    and 0 < expected <= target
                )
                if not valid_plan:
                    raise RuntimeError("fewer than 10 training seeds requires a valid frozen resource-constrained pilot-variance plan with at least 5 seeds")


def load_config(path: str | Path) -> ExperimentConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = ExperimentConfig(raw)
    cfg.validate()
    return cfg
