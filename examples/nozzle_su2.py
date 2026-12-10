"""A planar converging-diverging nozzle, from Foundation code to SU2.

The inlet and the exit are interfaces on two lines of the nozzle's profile
(``on=gas.sides(line)``); the two flat sides are symmetry
planes on the extrusion's caps. Change the throat or the exit height and the
study runs again unchanged.

    python nozzle_su2.py [out_dir]

SU2 runs when ``SU2_CFD`` is on the PATH or ``CADBUILDR_SU2`` names it.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

from cadbuildr.foundation import Part, Polygon, Sketch

from cadbuildr.analysis.meshing import mesh_body, write_mesh
from cadbuildr.analysis.backends import su2
from cadbuildr.analysis.studies import (
    GASES,
    GasFlowStudy,
    PressureOutlet,
    StagnationInlet,
    Symmetry,
)
from cadbuildr.analysis.surfaces import (
    Opening,
    SymmetryPlane,
    add_cap_interface,
    resolve_surfaces,
)

INLET, THROAT, EXIT, DEPTH = 12.0, 4.0, 8.0, 3.0  # mm
AIR = GASES["air"]


def nozzle() -> Part:
    part = Part()
    part.name.value = "gas"
    outline = Polygon.from_points(
        Sketch(part.xy()),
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


def isentropic_exit_mach(ratio: float, gamma: float) -> float:
    lo, hi = 1.0, 10.0
    for _ in range(200):
        m = 0.5 * (lo + hi)
        area = (1 / m) * ((2 / (gamma + 1)) * (1 + (gamma - 1) / 2 * m * m)) ** (
            (gamma + 1) / (2 * (gamma - 1))
        )
        lo, hi = (lo, m) if area > ratio else (m, hi)
    return m


def main(out: Path) -> None:
    report = resolve_surfaces(nozzle()).check()
    print(report.summary())
    mesh = mesh_body(
        report.bodies["gas"], size=1.0, sizes={"exit": 0.8}, dag_hash=report.dag_hash
    )
    gamma, r, p0, t0 = AIR.heat_capacity_ratio, AIR.gas_constant, 500e3, 300.0
    mach = isentropic_exit_mach(EXIT / THROAT, gamma)
    p_exit = p0 * (1 + (gamma - 1) / 2 * mach**2) ** (-gamma / (gamma - 1))
    study = GasFlowStudy(
        name="design point",
        conditions={
            "inlet": StagnationInlet(p0, t0),
            "exit": PressureOutlet(p_exit),
            "front": Symmetry(),
            "back": Symmetry(),
        },
        gas=AIR,
    )
    case = su2.write_case(mesh, study, out, openings=["inlet", "exit"], iterations=3000)
    su2.run_case(case)
    result = su2.read_gas_flow(case).check_continuity(0.01)
    throat = 2 * THROAT * DEPTH * 1e-6
    choked = (
        throat
        * p0
        / math.sqrt(t0)
        * math.sqrt(gamma / r)
        * (2 / (gamma + 1)) ** ((gamma + 1) / (2 * (gamma - 1)))
    )
    print(
        f"mass flow      SU2 {-result.mass_flow('inlet'):.5f} kg/s   isentropic {choked:.5f} kg/s"
    )
    print(
        f"exit Mach      SU2 {result.patch_mean('exit', result.mach):.3f}        isentropic {mach:.3f}"
    )
    print(f"thrust (2D slice) {-result.momentum_flux('exit', ambient=p_exit)[0]:.2f} N")
    write_mesh(mesh, out / "nozzle.vtu", **result.fields())


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "nozzle_out")
    out.mkdir(parents=True, exist_ok=True)
    main(out)
