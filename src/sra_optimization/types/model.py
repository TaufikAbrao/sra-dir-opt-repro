from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ModelKind(str, Enum):
    TWO_SMM = "2smm"
    SWMM = "swmm"


@dataclass(frozen=True)
class ModelLayout:
    kind: ModelKind
    tentacles: int
    segments: int = 2

    @property
    def structured_shape(self) -> tuple[int, ...]:
        return (self.tentacles, 7) if self.kind is ModelKind.TWO_SMM else (self.tentacles, self.segments, 5)

    @property
    def parameter_count(self) -> int:
        n = 1
        for v in self.structured_shape:
            n *= v
        return n

