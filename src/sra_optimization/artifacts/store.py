from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from typing import Any, Iterable

import torch


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_snapshot_hash(root: Path) -> str:
    h = hashlib.sha256()
    root_excluded = {".git", "artifacts", "models", "old", "dist", ".venv", ".uv-cache", ".pytest_cache", ".pytest_tmp"}
    def included(path: Path) -> bool:
        relative = path.relative_to(root)
        return path.is_file() and relative.parts[0] not in root_excluded and "__pycache__" not in relative.parts and path.suffix not in {".pyc", ".pyo"}
    for path in sorted(p for p in root.rglob("*") if included(p)):
        h.update(path.relative_to(root).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


class ArtifactRun:
    """Immutable content-addressed artifact directory with atomic file writes."""

    def __init__(self, output_root: Path, study: str, config_hash: str, source_hash: str, seed: int):
        self.path = (output_root / study / config_hash / source_hash / f"seed_{seed}").resolve()
        if self.path.exists():
            raise FileExistsError(f"immutable run already exists: {self.path}")
        self.path.mkdir(parents=True)

    def _atomic_bytes(self, relative: str, payload: bytes) -> Path:
        target = self.path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(payload); f.flush(); os.fsync(f.fileno())
            os.replace(name, target)
        finally:
            if os.path.exists(name): os.unlink(name)
        return target

    def json(self, relative: str, value: Any) -> Path:
        return self._atomic_bytes(relative, (json.dumps(value, sort_keys=True, indent=2) + "\n").encode())

    def csv(self, relative: str, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> Path:
        target = self.path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent, text=True)
        try:
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="raise")
                writer.writeheader(); writer.writerows(rows); f.flush(); os.fsync(f.fileno())
            os.replace(name, target)
        finally:
            if os.path.exists(name): os.unlink(name)
        return target

    def provenance(
        self,
        config: dict[str, Any],
        *,
        config_hash: str,
        source_hash: str,
        source_revision: str,
        source_state: str,
        dependency_lock_hash: str,
        named_seeds: dict[str, int],
        publication_eligible: bool,
        parent_artifact_hashes: list[str] | None = None,
    ) -> Path:
        cuda = torch.cuda.is_available()
        info = {
            "schema_version": 1,
            "artifact_kind": "run_provenance",
            "configuration": config,
            "configuration_hash": config_hash,
            "source_snapshot_hash": source_hash,
            "source_revision": source_revision,
            "source_state": source_state,
            "dependency_lock_hash": dependency_lock_hash,
            "named_seeds": named_seeds,
            "publication_eligible": publication_eligible,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": cuda,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version() if cuda else None,
            "gpu": torch.cuda.get_device_name(0) if cuda else None,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "amp_enabled": False,
            "command": sys.argv,
            "working_directory": str(Path.cwd()),
            "parent_artifact_hashes": list(parent_artifact_hashes or []),
        }
        return self.json("provenance.json", info)

    def finalize_manifest(self) -> Path:
        entries = []
        for p in sorted(x for x in self.path.rglob("*") if x.is_file() and x.name != "manifest.json"):
            entries.append({"path": p.relative_to(self.path).as_posix(), "sha256": file_sha256(p), "bytes": p.stat().st_size})
        return self.json("manifest.json", {"schema_version": 1, "artifact_kind": "run_manifest", "files": entries})
