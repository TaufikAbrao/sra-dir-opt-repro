from __future__ import annotations

import pytest
import torch

from sra_optimization.cli import __main__ as cli


def test_archive_check_uses_backend_appropriate_tolerances() -> None:
    assert cli._archive_check_tolerances(torch.float32) == (1e-3, 1e-4)
    assert cli._archive_check_tolerances(torch.float64) == (1e-10, 1e-10)


def test_archive_check_rejects_unsupported_dtype() -> None:
    with pytest.raises(ValueError, match="unsupported archive-check dtype"):
        cli._archive_check_tolerances(torch.float16)
