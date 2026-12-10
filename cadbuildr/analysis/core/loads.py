from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class NodalLoad:
    node_id: str
    fx: float = 0.0
    fy: float = 0.0
    fz: float = 0.0


@dataclass(frozen=True)
class ElementLoad:
    """A uniform line load on one beam element, N/m in GLOBAL x / y / z.

    Solved exactly (fixed-end forces included), so deflections and member
    moments do not depend on how finely the beam is subdivided.
    """

    element_id: str
    wx: float = 0.0
    wy: float = 0.0
    wz: float = 0.0


@dataclass
class LoadCase:
    name: str
    nodal_loads: list[NodalLoad] = field(default_factory=list)
    element_loads: list[ElementLoad] = field(default_factory=list)
