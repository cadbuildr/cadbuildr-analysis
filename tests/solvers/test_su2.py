"""A converging-diverging nozzle in SU2 (Euler), against one-dimensional
isentropic theory. Needs ``SU2_CFD`` (``CADBUILDR_SU2``); run with
``CADBUILDR_RUN_SOLVERS=1 pytest -m solver``."""

import math
import os

import pytest

pytestmark = [
    pytest.mark.solver,
    pytest.mark.skipif(
        os.environ.get("CADBUILDR_RUN_SOLVERS") != "1",
        reason="set CADBUILDR_RUN_SOLVERS=1",
    ),
]

from cadbuildr.foundation import Part, Polygon, Sketch  # noqa: E402

from cadbuildr.analysis.meshing import mesh_body  # noqa: E402
from cadbuildr.analysis.backends import su2  # noqa: E402
from cadbuildr.analysis.studies import (
    GASES,
    GasFlowStudy,
    PressureOutlet,
    StagnationInlet,
    Symmetry,
)  # noqa: E402
from cadbuildr.analysis.surfaces import (
    Opening,
    SymmetryPlane,
    add_cap_interface,
    resolve_surfaces,
)  # noqa: E402

AIR = GASES["air"]
INLET, THROAT, EXIT = 12.0, 4.0, 8.0  # half-heights, mm
DEPTH = 3.0


def planar_nozzle():
    """The gas in a planar nozzle: a slice of the channel, its two flat sides
    symmetry planes. Inlet at x = 0, throat at x = 30, exit at x = 80."""
    part = Part()
    part.name.value = "gas"
    sketch = Sketch(part.xy())
    outline = Polygon.from_points(
        sketch,
        [
            (0.0, -INLET),
            (30.0, -THROAT),
            (80.0, -EXIT),
            (80.0, EXIT),
            (30.0, THROAT),
            (0.0, INLET),
        ],
    )
    gas = part.extrude(outline, DEPTH)
    part.add_interface(
        Opening(medium="air"), on=gas.sides(outline.lines[5]), name="inlet"
    )
    part.add_interface(
        Opening(medium="air"), on=gas.sides(outline.lines[2]), name="exit"
    )
    add_cap_interface(part, "front", gas, "start", SymmetryPlane())
    add_cap_interface(part, "back", gas, "end", SymmetryPlane())
    return part


def mach_for_area(ratio, gamma, supersonic):
    """Isentropic Mach number where A / A* = ratio (bisection)."""

    def area(m):
        return (1 / m) * ((2 / (gamma + 1)) * (1 + (gamma - 1) / 2 * m * m)) ** (
            (gamma + 1) / (2 * (gamma - 1))
        )

    lo, hi = (1.0, 10.0) if supersonic else (1e-6, 1.0)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if (area(mid) > ratio) == supersonic:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def test_choked_nozzle_matches_isentropic_theory(tmp_path):
    report = resolve_surfaces(planar_nozzle()).check()
    mesh = mesh_body(
        report.bodies["gas"], size=1.0, sizes={"exit": 0.8}, dag_hash=report.dag_hash
    )
    p0, t0 = 500e3, 300.0
    gamma, r = AIR.heat_capacity_ratio, AIR.gas_constant
    exit_mach = mach_for_area(EXIT / THROAT, gamma, supersonic=True)
    exit_pressure = p0 * (1 + (gamma - 1) / 2 * exit_mach**2) ** (
        -gamma / (gamma - 1)
    )
    study = GasFlowStudy(
        name="design point",
        conditions={
            "inlet": StagnationInlet(p0, t0),
            "exit": PressureOutlet(exit_pressure),
            "front": Symmetry(),
            "back": Symmetry(),
        },
        gas=AIR,
    )
    case = su2.write_case(
        mesh, study, tmp_path, openings=["inlet", "exit"], iterations=3000
    )
    su2.run_case(case)
    result = su2.read_gas_flow(case).check_continuity(0.01)

    # Choked mass flow: depends only on the reservoir and the throat area.
    throat = 2 * THROAT * DEPTH * 1e-6
    choked = (
        throat
        * p0
        / math.sqrt(t0)
        * math.sqrt(gamma / r)
        * (2 / (gamma + 1)) ** ((gamma + 1) / (2 * (gamma - 1)))
    )
    assert -result.mass_flow("inlet") == pytest.approx(choked, rel=0.03)
    assert result.patch_mean("exit", result.mach) == pytest.approx(exit_mach, rel=0.04)
    assert result.patch_mean("inlet", result.mach) == pytest.approx(
        mach_for_area(INLET / THROAT, gamma, False), rel=0.08
    )
