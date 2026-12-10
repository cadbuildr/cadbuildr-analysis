"""Laminar flow in a rectangular duct, from Foundation code to an OpenFOAM run.

The fluid is modelled as a part; its inlet and outlet are interfaces on the
caps of the extrusion. A ``FlowStudy`` binds a velocity and a pressure to those
names and the OpenFOAM adapter writes, runs and reads the case. Nothing names
a face by index or coordinate.

    python duct_flow_openfoam.py <case_dir>          # needs docker

This is a benchmark, not part of the generic flow: it compares the solved
pressure gradient with the closed form for fully developed laminar flow in a
rectangular duct (constants: ``WIDTH_MM``, ``HEIGHT_MM``, ``VELOCITY``,
``REYNOLDS`` below, used by both the study and the closed form).
"""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cadbuildr.analysis.backends.openfoam import run_case, run_flow
from cadbuildr.analysis.studies import FlowStudy, Medium, PressureOutlet, VelocityInlet

# Benchmark inputs (SI unless noted).
WIDTH_MM, HEIGHT_MM, LENGTH_MM = 40.0, 20.0, 240.0
VELOCITY = 0.1  # m/s, uniform at the inlet
REYNOLDS = 20.0  # on the hydraulic diameter
CELL_MM = 2.0


def hydraulic_diameter() -> float:
    a, b = WIDTH_MM * 1e-3, HEIGHT_MM * 1e-3
    return 2 * a * b / (a + b)


def viscosity() -> float:
    return VELOCITY * hydraulic_diameter() / REYNOLDS


def developed_pressure_gradient() -> float:
    """-dp/dz divided by density (m/s2) for fully developed laminar flow in a
    rectangular duct of half-sides a >= b (series solution, White, Viscous
    Fluid Flow, eq. 3-48)."""
    a, b = max(WIDTH_MM, HEIGHT_MM) * 0.5e-3, min(WIDTH_MM, HEIGHT_MM) * 0.5e-3
    series = sum(
        math.tanh(n * math.pi * a / (2 * b)) / n**5 for n in range(1, 200, 2)
    )
    flow_per_gradient = (4 * a * b**3 / (3 * viscosity())) * (
        1 - (192 * b / (math.pi**5 * a)) * series
    )
    return VELOCITY * (4 * a * b) / flow_per_gradient


def build():
    from cadbuildr.foundation import Part, Rectangle, Sketch

    from cadbuildr.analysis.surfaces import Opening

    duct = Part()
    duct.name.value = "duct"
    profile = Rectangle.from_center_and_sides(
        Sketch(duct.xy()).origin, WIDTH_MM, HEIGHT_MM
    )
    fluid = duct.extrude(profile, LENGTH_MM)
    duct.add_interface(Opening(medium="oil"), on=fluid.cap("start"), name="inlet")
    duct.add_interface(Opening(medium="oil"), on=fluid.cap("end"), name="outlet")
    return duct


def study() -> FlowStudy:
    return FlowStudy(
        medium=Medium("oil", density=870.0, viscosity=viscosity()),
        conditions={"inlet": VelocityInlet(VELOCITY), "outlet": PressureOutlet(0.0)},
        cell_size=CELL_MM * 1e-3,
    )


def _scalars(path: Path) -> np.ndarray:
    """The internal field of an OpenFOAM scalar field file."""
    match = re.search(
        r"nonuniform List<scalar>\s*\n?(\d+)\s*\n?\(([^)]*)\)", path.read_text()
    )
    if match is None:
        raise ValueError(f"no nonuniform scalar list in {path}")
    values = np.array(match.group(2).split(), dtype=float)
    assert len(values) == int(match.group(1))
    return values


def run(case: Path) -> dict:
    result = run_flow(study(), build(), case)
    run_case(case, ["postProcess -func writeCellCentres -latestTime"])
    latest = case / str(result.iterations)
    p, z = _scalars(latest / "p"), _scalars(latest / "Cz")  # p is Pa over density
    # Developed stretch: the downstream half, away from the outlet face.
    length = LENGTH_MM * 1e-3
    stretch = (z > 0.5 * length) & (z < 0.9 * length)
    gradient = -float(np.polyfit(z[stretch], p[stretch], 1)[0])
    expected = developed_pressure_gradient()
    return {
        **asdict(result),
        "cells": int(len(p)),
        "flow_expected_m3s": VELOCITY * WIDTH_MM * HEIGHT_MM * 1e-6,
        "pressure_gradient": gradient,
        "pressure_gradient_closed_form": expected,
        "pressure_gradient_error": abs(gradient - expected) / expected,
    }


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
