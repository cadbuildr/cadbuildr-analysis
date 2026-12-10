"""Benchmark cases with known answers.

Each case is a Foundation design whose loaded, held or heated faces are named
interfaces and whose material is a name of the materials library, plus a
study (``cadbuildr.analysis.studies``) on those names and a closed-form
reference. A solver adapter reads the conditions by patch name and never sees
a coordinate. Shape-specific on purpose: this is a benchmark, not the generic
flow.

The fin convects through its sides, which no interface names yet: its study
uses the remainder patch ``walls``. ``studies.bind`` refuses that key, so the
runner resolves surfaces and materials itself until side references exist.

Geometry in mm (Foundation); conditions and results in SI.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Tuple

from cadbuildr.foundation.materials import material_properties

from cadbuildr.analysis.studies import (
    Condition,
    Convection,
    Fixed,
    Force,
    StructuralStudy,
    Study,
    Temperature,
    ThermalStudy,
)

STEEL, ALUMINIUM = "S235", "6061-T6"


@dataclass(frozen=True)
class Case:
    name: str
    build: Callable[[], Any]
    study: Study  # Fixed and Force, or Temperature and Convection, by patch
    # ("displacement", patch, axis) m | ("von_mises_max",) Pa | ("heat_flow", patch) W
    quantity: Tuple
    reference: float
    unit: str
    source: str
    mesh_mm: float
    tolerance: float  # relative error the regression suite accepts
    assumptions: str = field(default="")

    @property
    def conditions(self) -> Dict[str, Condition]:
        return {
            key: condition
            for name in self.study.CONDITIONS
            for key, condition in getattr(self.study, name).items()
        }


def _prism(
    name: str,
    material: str,
    width: float,
    height: float,
    length: float,
    start: str,
    end: str,
):
    """A rectangular bar along +Z with a named face on each cap."""
    from cadbuildr.foundation import Material, Part, Rectangle, Sketch
    from cadbuildr.foundation.interfaces import PlaneFace

    from cadbuildr.analysis.surfaces import add_cap_interface

    part = Part()
    part.name.value = name
    part.set_material(Material(name=material))
    sketch = Sketch(part.xy())
    bar = part.extrude(
        Rectangle.from_center_and_sides(sketch.origin, width, height), length
    )
    add_cap_interface(part, start, bar, "start", PlaneFace(name=start))
    add_cap_interface(part, end, bar, "end", PlaneFace(name=end))
    return part


# Cantilever: 10 x 20 x 200 mm steel bar, clamped at the root, 100 N end shear.
_B, _H, _L, _F = 10e-3, 20e-3, 200e-3, 100.0


def _cantilever_tip_deflection() -> float:
    steel = material_properties(STEEL)
    e, nu = steel.young_modulus, steel.poisson_ratio
    inertia, area = _B * _H**3 / 12, _B * _H
    shear = 10 * (1 + nu) / (12 + 11 * nu)  # Cowper's coefficient, rectangle
    return -_F * _L**3 / (3 * e * inertia) - _F * _L / (
        shear * e / (2 * (1 + nu)) * area
    )


# Plate with a hole: 100 x 2.5 x 200 mm, 20 mm hole, 100 MPa on the far end.
_W, _T, _LP, _D, _S = 100e-3, 2.5e-3, 200e-3, 20e-3, 100e6


def _plate():
    from cadbuildr.foundation import Circle, Extrusion, Point, Sketch

    part = _prism("plate", STEEL, _W * 1e3, _T * 1e3, _LP * 1e3, "root", "pull")
    hole = Circle(Point(Sketch(part.xz()), 0, _LP * 1e3 / 2), _D * 1e3 / 2)
    part.add_operation(Extrusion(hole, _T * 1e3, -_T * 1e3, cut=True))
    return part


# Pin fin: 4 x 4 x 40 mm 6061-T6, base 100 K above ambient, h = 50 W/m2K.
_A, _LF, _HC, _DT = 4e-3, 40e-3, 50.0, 100.0


def _fin_base_heat_flow() -> float:
    k = material_properties(ALUMINIUM).thermal_conductivity
    m = math.sqrt(_HC * 4 * _A / (k * _A**2))
    tip = _HC / (m * k)
    return (
        math.sqrt(_HC * 4 * _A * k * _A**2)
        * _DT
        * (math.sinh(m * _LF) + tip * math.cosh(m * _LF))
        / (math.cosh(m * _LF) + tip * math.sinh(m * _LF))
    )


CASES = [
    Case(
        name="cantilever",
        build=lambda: _prism(
            "beam", STEEL, _B * 1e3, _H * 1e3, _L * 1e3, "root", "tip"
        ),
        study=StructuralStudy(
            supports={"root": Fixed()}, loads={"tip": Force((0, -_F, 0))}
        ),
        quantity=("displacement", "tip", 1),
        reference=_cantilever_tip_deflection(),
        unit="m",
        source="Timoshenko beam, F L^3 / 3EI + F L / kGA (Cowper k)",
        mesh_mm=4.0,
        tolerance=0.02,
        assumptions="clamped root restrains Poisson contraction; the beam formula does not",
    ),
    Case(
        name="plate-with-hole",
        build=_plate,
        study=StructuralStudy(
            supports={"root": Fixed()}, loads={"pull": Force((0, 0, _S * _W * _T))}
        ),
        quantity=("von_mises_max",),
        # Heywood: Ktn = 2 + (1 - d/W)^3 on the net section (Howland's exact
        # series gives the same 3.14 gross factor at d/W = 0.2).
        reference=(2 + (1 - _D / _W) ** 3) * _S * _W / (_W - _D),
        unit="Pa",
        source="Heywood / Howland, finite-width plate, d/W = 0.2",
        mesh_mm=2.5,
        tolerance=0.05,
        assumptions="plane-stress formula against a 2.5 mm thick solid; hole as tessellated by the kernel",
    ),
    Case(
        name="heated-fin",
        build=lambda: _prism(
            "fin", ALUMINIUM, _A * 1e3, _A * 1e3, _LF * 1e3, "base", "tip"
        ),
        study=ThermalStudy(
            boundaries={
                "base": Temperature(293.15 + _DT),
                "tip": Convection(_HC, 293.15),
                "walls": Convection(_HC, 293.15),
            }
        ),
        quantity=("heat_flow", "base"),
        reference=_fin_base_heat_flow(),
        unit="W",
        source="1D fin with convecting tip (Incropera, eq. 3.72)",
        mesh_mm=1.0,
        tolerance=0.01,
        assumptions="Biot number 6e-4: the 1D fin equation holds to that order",
    ),
]
