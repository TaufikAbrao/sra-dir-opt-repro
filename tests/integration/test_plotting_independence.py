from pathlib import Path
import pytest


@pytest.mark.integration
def test_plotting_module_has_no_scientific_compute_imports():
    root = Path(__file__).resolve().parents[2]
    source = (root / "src" / "sra_optimization" / "reporting" / "figures.py").read_text(encoding="utf-8")
    forbidden = ("sra_optimization.geometry", "sra_optimization.physics", "sra_optimization.models", "sra_optimization.optim", "torch")
    assert not any(name in source for name in forbidden)
