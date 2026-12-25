from __future__ import annotations

from pathlib import Path

import pytest

from sra_optimization.artifacts import source_snapshot_hash


pytestmark = pytest.mark.unit


def test_source_hash_includes_nested_source_package_but_ignores_root_outputs(tmp_path: Path):
    source = tmp_path / "src" / "package" / "artifacts" / "store.py"
    source.parent.mkdir(parents=True)
    source.write_text("version = 1\n", encoding="utf-8")
    output = tmp_path / "artifacts" / "result.csv"
    output.parent.mkdir()
    output.write_text("one\n", encoding="utf-8")
    initial = source_snapshot_hash(tmp_path)
    output.write_text("two\n", encoding="utf-8")
    assert source_snapshot_hash(tmp_path) == initial
    source.write_text("version = 2\n", encoding="utf-8")
    assert source_snapshot_hash(tmp_path) != initial
