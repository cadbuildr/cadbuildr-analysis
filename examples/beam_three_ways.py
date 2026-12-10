"""A cantilever solved three ways from the same Foundation code: the closed
form, scikit-fem in-process and CalculiX. The supports and the load are bound
to interface names, so the study does not change when the beam does.

    python beam_three_ways.py [length_mm] [out_dir]

CalculiX runs when ``ccx`` is on the PATH or ``CADBUILDR_CCX`` names it.
"""

from __future__ import annotations

import sys
from pathlib import Path

from cadbuildr.foundation import Part, Rectangle, Sketch

from cadbuildr.analysis.meshing import mesh_body, write_mesh
from cadbuildr.analysis.backends import calculix
from cadbuildr.analysis.backends.fem import solve_structural
from cadbuildr.analysis.backends.process import SolverUnavailableError
from cadbuildr.foundation.materials import find_material
from cadbuildr.analysis.studies import Fixed, Force, StructuralStudy
from cadbuildr.analysis.surfaces import (
    LoadFace,
    Support,
    add_cap_interface,
    resolve_surfaces,
)

B, H = 10.0, 20.0  # mm
STEEL = find_material("s235")


def beam(length: float) -> Part:
    part = Part()
    part.name.value = "beam"
    body = part.extrude(
        Rectangle.from_center_and_sides(Sketch(part.xy()).origin, B, H), length
    )
    add_cap_interface(part, "root", body, "start", Support())
    add_cap_interface(part, "tip", body, "end", LoadFace())
    return part


STUDY = StructuralStudy(
    supports={"root": Fixed()},
    loads={"tip": Force((0.0, -100.0, 0.0))},
    materials={"beam": STEEL.key},
    name="tip load",
)


def main(length: float, out: Path) -> None:
    report = resolve_surfaces(beam(length)).check()
    mesh = mesh_body(report.bodies["beam"], size=5.0, dag_hash=report.dag_hash)
    print(mesh.summary())
    inertia = B * H**3 / 12 * 1e-12
    closed = 100.0 * (length * 1e-3) ** 3 / (3 * STEEL.young_modulus * inertia)
    ours = solve_structural(mesh, STUDY).check_equilibrium()
    print(f"Euler-Bernoulli tip deflection   {closed * 1e3:.4f} mm")
    print(
        f"scikit-fem (P2 tetrahedra)       {-ours.patch_displacement('tip')[1] * 1e3:.4f} mm"
    )
    write_mesh(mesh, out / "beam.vtu", **ours.fields())
    try:
        case = calculix.write_case(mesh, STUDY, out / "calculix")
        calculix.run_case(case)
    except SolverUnavailableError as error:
        print(f"CalculiX skipped: {error}")
        return
    theirs = calculix.read_structural(case).check_equilibrium(1e-5)
    print(
        f"CalculiX (C3D10)                 {-theirs.patch_displacement('tip')[1] * 1e3:.4f} mm"
    )
    print(f"root reaction (CalculiX)         {theirs.reactions['root'].round(3)} N")


if __name__ == "__main__":
    length = float(sys.argv[1]) if len(sys.argv) > 1 else 200.0
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "beam_out")
    out.mkdir(parents=True, exist_ok=True)
    main(length, out)
