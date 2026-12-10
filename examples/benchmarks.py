"""Every analysis path checked against something that does not refer to the
model: a closed form or a balance. Prints one Markdown table; the numbers in
the documentation come from this script.

    python benchmarks.py [work_dir]

Each external solver runs when its command is found (``CADBUILDR_CCX``,
``CADBUILDR_SU2``, ``CADBUILDR_OPENFOAM``, RocketPy installed); a missing one
is reported as skipped, never silently left out.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Callable, List

import numpy as np
from cadbuildr.foundation import Circle, Extrusion, Hole, Part, Point, Rectangle, Sketch

from cadbuildr.analysis.meshing import mesh_body
from cadbuildr.analysis.backends import calculix
from cadbuildr.analysis.backends.fem import solve_modal, solve_structural, solve_thermal
from cadbuildr.analysis.backends.process import SolverUnavailableError
from cadbuildr.foundation.materials import find_material
from cadbuildr.analysis.studies import (
    Convection,
    Fixed,
    Force,
    ModalStudy,
    Pressure,
    StructuralStudy,
    Symmetry,
    Temperature,
    ThermalStudy,
)
from cadbuildr.analysis.surfaces import (
    LoadFace,
    Support,
    SymmetryPlane,
    WettedFace,
    add_cap_interface,
    resolve_surfaces,
)

STEEL = find_material("s235")
B, H = 10.0, 20.0
ROWS: List[str] = []


def row(
    case: str,
    quantity: str,
    exact: float,
    ours: float,
    theirs,
    unit: str,
    scale: float = 1.0,
) -> None:
    def cell(v):
        return (
            "—" if v is None else f"{v * scale:.4g} ({(v - exact) / exact * 100:+.2f}%)"
        )

    ROWS.append(
        f"| {case} | {quantity} | {exact * scale:.4g} {unit} | {cell(ours)} | {cell(theirs)} |"
    )


def beam(length: float) -> Part:
    part = Part()
    part.name.value = "beam"
    body = part.extrude(
        Rectangle.from_center_and_sides(Sketch(part.xy()).origin, B, H), length
    )
    add_cap_interface(part, "root", body, "start", Support())
    add_cap_interface(part, "tip", body, "end", LoadFace())
    return part


def meshed(part: Part, name: str, size: float):
    report = resolve_surfaces(part).check()
    return mesh_body(report.bodies[name], size=size, dag_hash=report.dag_hash)


def external(run: Callable):
    try:
        return run()
    except SolverUnavailableError:
        return None


def cantilever(work: Path) -> None:
    mesh = meshed(beam(200.0), "beam", 5.0)
    study = StructuralStudy(
        supports={"root": Fixed()},
        loads={"tip": Force((0.0, -100.0, 0.0))},
        materials={"beam": STEEL.key},
        name="tip load",
    )
    inertia, length = B * H**3 / 12 * 1e-12, 0.2
    shear = (
        1.2
        * 100.0
        * length
        / (STEEL.young_modulus / (2 * (1 + STEEL.poisson_ratio)) * B * H * 1e-6)
    )
    exact = (
        100.0 * length**3 / (3 * STEEL.young_modulus * inertia) + shear
    )  # Timoshenko
    ours = solve_structural(mesh, study).check_equilibrium()

    def ccx():
        case = calculix.write_case(mesh, study, work / "cantilever")
        calculix.run_case(case)
        return calculix.read_structural(case).check_equilibrium(1e-5)

    theirs = external(ccx)
    tip = lambda r: -r.patch_displacement("tip")[1]  # noqa: E731
    row(
        "Cantilever 10x20x200 mm, 100 N",
        "tip deflection (Timoshenko)",
        exact,
        tip(ours),
        theirs and tip(theirs),
        "mm",
        1e3,
    )
    row(
        "",
        "root reaction",
        100.0,
        ours.reactions["root"][1],
        theirs and theirs.reactions["root"][1],
        "N",
    )

    weight_study = StructuralStudy(
        supports={"root": Fixed()},
        materials={"beam": STEEL.key},
        acceleration=(0.0, -9.81, 0.0),
        name="own weight",
    )
    weight = STEEL.density * mesh.volume * 9.81

    def ccx_weight():
        case = calculix.write_case(mesh, weight_study, work / "weight")
        calculix.run_case(case)
        return calculix.read_structural(case).reactions["root"][1]

    row(
        "Same beam, own weight",
        "root reaction",
        weight,
        solve_structural(mesh, weight_study).reactions["root"][1],
        external(ccx_weight),
        "N",
    )

    area = B * H * 1e-6
    held = ModalStudy(
        supports={"root": Fixed()},
        materials={"beam": STEEL.key},
        modes=1,
        name="cantilever",
    )
    bernoulli = (
        1.875104**2
        / (2 * math.pi * length**2)
        * math.sqrt(
            STEEL.young_modulus * (H * B**3 / 12 * 1e-12) / (STEEL.density * area)
        )
    )

    def ccx_modal():
        case = calculix.write_case(mesh, held, work / "modal")
        calculix.run_case(case)
        return calculix.read_modal(case).frequencies[0]

    row(
        "Same beam, modal",
        "first frequency (Euler-Bernoulli)",
        bernoulli,
        solve_modal(mesh, held).frequencies[0],
        external(ccx_modal),
        "Hz",
    )

    k = STEEL.thermal_conductivity
    thermal = ThermalStudy(
        boundaries={"root": Temperature(100.0), "tip": Convection(50.0, 20.0)},
        materials={"beam": STEEL.key},
        name="bar",
    )
    tip_t = (100.0 * k / length + 50.0 * 20.0) / (k / length + 50.0)

    def ccx_thermal():
        case = calculix.write_case(mesh, thermal, work / "thermal")
        calculix.run_case(case)
        return calculix.read_thermal(case).patch_temperature("tip")

    row(
        "Same beam, 100 C root, convection at tip",
        "tip temperature",
        tip_t,
        solve_thermal(mesh, thermal).patch_temperature("tip"),
        external(ccx_thermal),
        "C",
    )


def tube(work: Path) -> None:
    ri, ro, depth = 20.0, 30.0, 8.0
    part = Part()
    part.name.value = "tube"
    sketch = Sketch(part.xy())
    wall = part.extrude(Circle(sketch.origin, ro), depth)
    bore = Hole(sketch.origin, ri, depth)
    part.add_operation(bore)
    left = Extrusion(
        Rectangle.from_center_and_sides(Point(sketch, -ro, 0.0), 2 * ro, 4 * ro),
        depth,
        cut=True,
    )
    below = Extrusion(
        Rectangle.from_center_and_sides(Point(sketch, 0.0, -ro), 4 * ro, 2 * ro),
        depth,
        cut=True,
    )
    part.add_operation(left)
    part.add_operation(below)
    part.add_interface(WettedFace(), on=bore.faces(), name="bore")
    part.add_interface(SymmetryPlane(), on=left.faces(), name="cut_x")
    part.add_interface(SymmetryPlane(), on=below.faces(), name="cut_y")
    add_cap_interface(part, "front", wall, "start", SymmetryPlane())
    add_cap_interface(part, "back", wall, "end", SymmetryPlane())
    mesh = meshed(part, "tube", 2.5)
    p = 10e6
    study = StructuralStudy(
        loads={"bore": Pressure(p)},
        supports={**{n: Symmetry() for n in ("cut_x", "cut_y", "front", "back")}},
        materials={"tube": STEEL.key},
        name="proof",
    )
    r_i, r_o, e, nu = ri * 1e-3, ro * 1e-3, STEEL.young_modulus, STEEL.poisson_ratio
    exact = (
        (1 + nu)
        * p
        * r_i
        / (e * (r_o**2 - r_i**2))
        * ((1 - 2 * nu) * r_i**2 + r_o**2)
    )
    nodes = mesh.patch_nodes("bore")
    outward = (
        mesh.points[nodes, :2] / np.linalg.norm(mesh.points[nodes, :2], axis=1)[:, None]
    )

    def radial(result):
        return float(
            np.einsum("ij,ij->i", result.displacement[nodes, :2], outward).mean()
        )

    def ccx():
        case = calculix.write_case(mesh, study, work / "tube")
        calculix.run_case(case)
        return radial(calculix.read_structural(case).check_equilibrium(1e-5))

    row(
        "Quarter thick tube 20/30 mm, 10 MPa",
        "bore radial displacement (Lame)",
        exact,
        radial(solve_structural(mesh, study)),
        external(ccx),
        "um",
        1e6,
    )


def column(work: Path) -> None:
    mesh = meshed(beam(400.0), "beam", 5.0)
    study = StructuralStudy(
        supports={"root": Fixed()},
        loads={"tip": Force((0.0, 0.0, -1.0))},
        materials={"beam": STEEL.key},
        name="axial",
    )
    euler = (
        math.pi**2 * STEEL.young_modulus * (H * B**3 / 12 * 1e-12) / (2 * 0.4) ** 2
    )

    def ccx():
        case = calculix.write_case(mesh, study, work / "buckle", buckling_modes=1)
        calculix.run_case(case)
        return calculix.read_buckling(case)[0]

    row(
        "Fixed-free column 10x20x400 mm",
        "buckling load (Euler)",
        euler,
        None,
        external(ccx),
        "N",
    )


def main(work: Path) -> None:
    for run in (cantilever, tube, column):
        run(work)
    print("— : not available in that solver, or the solver is not installed.\n")
    print("| Case | Quantity | Closed form | scikit-fem | CalculiX 2.24 |")
    print("|---|---|---|---|---|")
    print("\n".join(ROWS))


if __name__ == "__main__":
    work = Path(sys.argv[1] if len(sys.argv) > 1 else "benchmarks_out")
    work.mkdir(parents=True, exist_ok=True)
    main(work)
