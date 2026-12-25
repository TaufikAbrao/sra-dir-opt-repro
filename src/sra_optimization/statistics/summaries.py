from __future__ import annotations

from collections import defaultdict
import math
from typing import Any


def summarize_evaluations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        groups[(row["deformation_model"], row["method"])].append(float(row["directivity_dbi"]))
    out = []
    for (model, method), values in sorted(groups.items()):
        n = len(values); mean = sum(values) / n
        sd = math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1)) if n > 1 else 0.0
        se = sd / math.sqrt(n)
        out.append({"deformation_model": model, "method": method, "n_directions": n, "mean_dbi": mean, "sd_dbi": sd, "se_dbi": se, "ci95_low_dbi": mean - 1.96 * se, "ci95_high_dbi": mean + 1.96 * se})
    return out

