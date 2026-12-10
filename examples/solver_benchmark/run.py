"""Run solver candidates on the benchmark set and record what each one cost.

    python run.py [--only scikit-fem,calculix,openfoam,xlb] [--out results/<name>.json]

Every row has the solver's answer, the closed-form reference, the relative
error, a balance that does not use the reference, wall time and the machine.
``python run.py --table results/<name>.json`` prints the Markdown table.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import calculix_solver  # noqa: E402
import openfoam_solver  # noqa: E402
import skfem_solver  # noqa: E402
import xlb_solver  # noqa: E402
from cases import CASES  # noqa: E402

BODY_SOLVERS = {"scikit-fem": skfem_solver, "calculix": calculix_solver}
FLOW_SOLVERS = {"openfoam": openfoam_solver, "xlb": xlb_solver}


def machine() -> dict:
    cpuinfo = Path("/proc/cpuinfo")
    models = [
        line.split(":", 1)[1].strip()
        for line in (cpuinfo.read_text().splitlines() if cpuinfo.exists() else [])
        if line.startswith("model name")
    ]
    return {
        "cpu": models[0] if models else platform.processor(),
        "cores": os.cpu_count(),
        "memory_gb": round(
            os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        ),
        "gpu": None,  # set by hand for a GPU run: nothing here detects one
        "os": platform.platform(),
    }


def _row(case, unit, source, solver, reference, value, seconds, **extra) -> dict:
    return {
        "case": case,
        "solver": solver.NAME,
        "version": solver.version(),
        "licence": solver.LICENCE,
        "value": value,
        "reference": reference,
        "unit": unit,
        "error": abs(value - reference) / abs(reference),
        "wall_s": round(seconds, 2),
        "source": source,
        **extra,
    }


def run(only: set) -> list:
    from mesh import tet_mesh

    from cadbuildr.analysis.interop import component_materials
    from cadbuildr.analysis.surfaces import resolve_surfaces

    rows = []
    for case in CASES:
        solvers = {k: s for k, s in BODY_SOLVERS.items() if k in only}
        if not solvers:
            break
        start = time.perf_counter()
        design = case.build()
        (material,) = component_materials(design).values()
        tets = tet_mesh(resolve_surfaces(design).check(), case.mesh_mm)
        meshing = time.perf_counter() - start
        for solver in solvers.values():
            start = time.perf_counter()
            out = solver.solve(case, tets, material)
            rows.append(
                _row(
                    case.name,
                    case.unit,
                    case.source,
                    solver,
                    case.reference,
                    out.pop("value"),
                    time.perf_counter() - start,
                    mesh_s=round(meshing, 2),
                    **out,
                )
            )
            print(json.dumps(rows[-1]), flush=True)

    duct = openfoam_solver.duct
    reference = duct.developed_pressure_gradient()
    flow = duct.VELOCITY * duct.WIDTH_MM * duct.HEIGHT_MM * 1e-6
    for key, solver in FLOW_SOLVERS.items():
        if key not in only:
            continue
        start = time.perf_counter()
        if key == "openfoam":
            with tempfile.TemporaryDirectory() as tmp:
                out = solver.solve_duct(Path(tmp) / "duct")
        else:
            report = resolve_surfaces(duct.build()).check()
            out = solver.solve_duct(
                report,
                velocity=duct.VELOCITY,
                viscosity=duct.viscosity(),
                cell_mm=duct.CELL_MM,
            )
        rows.append(
            _row(
                "laminar-duct",
                "m/s2",
                "White, Viscous Fluid Flow, eq. 3-48",
                solver,
                reference,
                out.pop("pressure_gradient"),
                time.perf_counter() - start,
                balance=out.pop("flow_out") / flow,
                **out,
            )
        )
        print(json.dumps(rows[-1]), flush=True)
    return rows


def table(result: dict) -> str:
    lines = [
        "| Case | Solver | Licence | Result | Reference | Error | Balance | Size | Wall time |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["rows"]:
        size = f"{r['cells']:,} cells" + (
            f", {r['dofs']:,} unknowns" if "dofs" in r else ""
        )
        lines.append(
            f"| {r['case']} | {r['solver']} {r['version']} | {r['licence']} "
            f"| {r['value']:.4g} {r['unit']} | {r['reference']:.4g} | {100 * r['error']:.2f}% "
            f"| {r['balance']:.4f} | {size} | {r['wall_s']:.1f} s |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=",".join([*BODY_SOLVERS, *FLOW_SOLVERS]))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--table", type=Path, help="print the table of a results file")
    args = parser.parse_args()
    if args.table:
        print(table(json.loads(args.table.read_text())))
    else:
        result = {
            "date": date.today().isoformat(),
            "machine": machine(),
            "rows": run(set(args.only.split(","))),
        }
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(table(result))
