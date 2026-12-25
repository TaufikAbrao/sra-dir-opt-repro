from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Iterable

from sra_optimization.artifacts import file_sha256, source_snapshot_hash


def canonical_hash(value: dict[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def named_seed(root: int, name: str) -> int:
    payload = f"{root}:{name}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def source_metadata(root: Path) -> dict[str, str]:
    revision = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()
    )
    lock_path = root / "uv.lock"
    return {
        "source_hash": source_snapshot_hash(root),
        "source_revision": revision,
        "source_state": "exploratory_dirty" if dirty else "clean",
        "dependency_hash": file_sha256(lock_path if lock_path.exists() else root / "pyproject.toml"),
    }


def manifest_hash(run: Path) -> str:
    manifest = run / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"parent run has no finalized manifest: {run}")
    return file_sha256(manifest)


def require_keys(value: dict[str, Any], keys: Iterable[str], *, context: str) -> None:
    missing = set(keys) - value.keys()
    if missing:
        raise ValueError(f"{context} missing fields: {sorted(missing)}")
