"""What happens on the interfaces one study key names.

A condition is bound to an interface name or group (``"bore"``, ``"mount"``),
never to faces: the faces are found again on every build of the design. Units
are SI. ``physics`` says which studies accept a condition.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

__all__ = [
    "Bolted",
    "Condition",
    "Convection",
    "Displacement",
    "Fixed",
    "Force",
    "HeatFlux",
    "HeatPower",
    "Pressure",
    "PressureOutlet",
    "StagnationInlet",
    "Symmetry",
    "Temperature",
    "VelocityInlet",
    "Wall",
]

TYPES: Dict[str, type] = {}  # condition and study classes, by name (from_dict)


class Named:
    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        TYPES[cls.__name__] = cls


@dataclass(frozen=True)
class Condition(Named):
    """Base class of every condition."""

    physics = ()

    def to_dict(self) -> Dict[str, Any]:
        return {"type": type(self).__name__, **asdict(self)}


# -- held ---------------------------------------------------------------------
@dataclass(frozen=True)
class Fixed(Condition):
    """No displacement."""

    physics = ("structural", "modal")


@dataclass(frozen=True)
class Bolted(Fixed):
    """Held by a screw; ``preload`` in N when it matters. Solved as fixed."""

    preload: Optional[float] = None


@dataclass(frozen=True)
class Displacement(Condition):
    """Prescribed displacement (m) per global axis; None leaves an axis free."""

    value: Tuple[Optional[float], Optional[float], Optional[float]]
    physics = ("structural",)


@dataclass(frozen=True)
class Symmetry(Condition):
    """No displacement across the surface (a flat face normal to a global
    axis); in a flow, no flow across it and no shear on it."""

    physics = ("structural", "modal", "flow", "gas")


# -- loads --------------------------------------------------------------------
@dataclass(frozen=True)
class Force(Condition):
    """Total force on the surface, N, world axes, spread evenly over it."""

    vector: Tuple[float, float, float]
    physics = ("structural",)

    def __post_init__(self) -> None:
        object.__setattr__(self, "vector", tuple(float(x) for x in self.vector))


@dataclass(frozen=True)
class Pressure(Condition):
    """Pa, pushing into the body."""

    value: float
    physics = ("structural",)


# -- heat ---------------------------------------------------------------------
@dataclass(frozen=True)
class Temperature(Condition):
    """Held at ``value`` K."""

    value: float
    physics = ("thermal",)


@dataclass(frozen=True)
class HeatPower(Condition):
    """``value`` W enters through the surface, spread evenly over it."""

    value: float
    physics = ("thermal",)


@dataclass(frozen=True)
class HeatFlux(Condition):
    """``value`` W/m2 enters through the surface."""

    value: float
    physics = ("thermal",)


@dataclass(frozen=True)
class Convection(Condition):
    """Exchange with a fluid at ``ambient`` K, ``coefficient`` W/m2/K."""

    coefficient: float
    ambient: float
    physics = ("thermal",)


# -- flow ---------------------------------------------------------------------
@dataclass(frozen=True)
class VelocityInlet(Condition):
    """Uniform inflow, normal to the opening."""

    speed: float  # m/s into the fluid volume
    physics = ("flow",)


@dataclass(frozen=True)
class PressureOutlet(Condition):
    """Fixed static pressure on the opening: gauge for an incompressible
    flow, absolute for a gas flow."""

    pressure: float = 0.0  # Pa
    physics = ("flow", "gas")


@dataclass(frozen=True)
class StagnationInlet(Condition):
    """Gas entering from a reservoir at total pressure (Pa, absolute) and
    total temperature (K), along the inward normal of the opening."""

    total_pressure: float
    total_temperature: float
    physics = ("gas",)


@dataclass(frozen=True)
class Wall(Condition):
    """No flow through the surface; no slip unless ``slip``. Faces without a
    condition are walls already: name one to say so explicitly."""

    slip: bool = False
    physics = ("flow", "gas")
