"""Fluids and gases a study flows; solids come from the Foundation materials
library (``cadbuildr.foundation.materials``), by name."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

__all__ = ["AIR_20C", "GASES", "WATER_20C", "GasMaterial", "Medium"]


@dataclass(frozen=True)
class Medium:
    """An incompressible Newtonian fluid."""

    name: str
    density: float  # kg/m3
    viscosity: float  # kinematic, m2/s


AIR_20C = Medium("air", 1.204, 1.516e-5)
WATER_20C = Medium("water", 998.2, 1.004e-6)


@dataclass(frozen=True)
class GasMaterial:
    """A calorically perfect gas."""

    name: str
    heat_capacity_ratio: float  # gamma
    gas_constant: float  # J/(kg K), specific


GASES: Dict[str, GasMaterial] = {
    m.name: m
    for m in (
        GasMaterial("air", 1.4, 287.05),
        GasMaterial("nitrogen", 1.4, 296.8),
        GasMaterial("helium", 1.667, 2077.1),
        GasMaterial("carbon dioxide", 1.289, 188.9),
    )
}
