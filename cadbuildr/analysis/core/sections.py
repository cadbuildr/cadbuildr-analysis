from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SectionModel:
    name: str
    area: float
    iy: float = 0.0
    iz: float = 0.0
    j: float = 0.0
