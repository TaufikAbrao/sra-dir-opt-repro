from __future__ import annotations

import os
from pathlib import Path
import sys

# Must be set before test modules import torch or initialize CUDA.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
