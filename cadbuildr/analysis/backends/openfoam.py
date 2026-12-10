"""OpenFOAM adapter for :class:`~cadbuildr.analysis.studies.FlowStudy`.

    result = run_flow(study, manifold, "out/manifold")
    result.outflow_share()          # {"outlet_1": 0.31, "outlet_2": 0.33, ...}

``write_case`` turns the study and the design's named patches into a case:
background hex mesh, snappyHexMesh with one region per patch (so each mesh
patch carries its interface name), boundary files from the study's conditions.
``run_case`` runs it in an OpenFOAM (openfoam.com) container, capped in memory,
CPU and time. ``read_results`` returns flow rate and mean pressure per opening
and the force on each wall patch, by interface name.

Scope: steady incompressible flow (simpleFoam), laminar or k-omega SST with
wall functions, one fluid part, serial run, uniform cells without boundary
layers. OpenFOAM is GPL-3 and is only ever run as a separate process in its
own image: nothing here imports or links it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from ..core.errors import AnalysisError, UnsupportedModelError
from ..studies import FlowStudy, PressureOutlet, VelocityInlet
from ..surfaces import resolve_surfaces, write_patches

__all__ = [
    "FlowResult",
    "SolverRunError",
    "read_results",
    "run_case",
    "run_flow",
    "write_case",
]

IMAGE = "opencfd/openfoam-run:2606"
MESH_AND_SOLVE = ("blockMesh", "snappyHexMesh -overwrite", "checkMesh", "simpleFoam")
TURBULENCE = ("laminar", "kOmegaSST")
# Inlet turbulence for k-omega SST: intensity, and mixing length as a share of
# the square root of the inlet area (0.07 of a hydraulic diameter).
INTENSITY, MIXING_LENGTH = 0.05, 0.07
BALANCE_TOL = 1e-3  # |sum of flow rates| allowed, as a share of the inflow


class SolverRunError(AnalysisError, RuntimeError):
    """The solver could not run, failed, timed out or did not converge."""


@dataclass
class FlowResult:
    """Results by interface name, SI."""

    dag_hash: str
    iterations: int
    flow_rate: Dict[str, float]  # m3/s per opening, positive out of the fluid volume
    pressure: Dict[str, float]  # Pa, gauge, area mean per opening
    force: Dict[str, Tuple[float, float, float]]  # N, by the fluid on each wall patch

    def outflow_share(self) -> Dict[str, float]:
        """Share of the total outflow leaving through each opening."""
        out = {name: q for name, q in self.flow_rate.items() if q > 0}
        total = sum(out.values())
        return {name: q / total for name, q in out.items()}


# --------------------------------------------------------------------------- #
# Case files
# --------------------------------------------------------------------------- #

_HEADER = "FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {cls};\n    object {obj};\n}}\n"

_SNAPPY_CONTROLS = """
snapControls
{
    nSmoothPatch 3;
    tolerance 2.0;
    nSolveIter 50;
    nRelaxIter 5;
    nFeatureSnapIter 10;
    implicitFeatureSnap true;
    explicitFeatureSnap false;
    multiRegionFeatureSnap false;
}
addLayersControls
{
    relativeSizes true;
    layers {}
    expansionRatio 1.0;
    finalLayerThickness 0.3;
    minThickness 0.1;
    nGrow 0;
    featureAngle 60;
    nRelaxIter 3;
    nSmoothSurfaceNormals 1;
    nSmoothNormals 3;
    nSmoothThickness 10;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedialAxisAngle 90;
    nBufferCellsNoExtrude 0;
    nLayerIter 50;
}
meshQualityControls
{
    maxNonOrtho 65;
    maxBoundarySkewness 20;
    maxInternalSkewness 4;
    maxConcave 80;
    minVol 1e-13;
    minTetQuality -1e30;
    minArea -1;
    minTwist 0.02;
    minDeterminant 0.001;
    minFaceWeight 0.05;
    minVolRatio 0.01;
    minTriangleTwist -1;
    nSmoothScale 4;
    errorReduction 0.75;
}
mergeTolerance 1e-6;
"""

_FV_SCHEMES = """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss linearUpwind grad(U);
    div(phi,k) bounded Gauss upwind;
    div(phi,omega) bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
"""

_FV_SOLUTION = """
solvers
{
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-9; relTol 0.01; }
    "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-10; relTol 0.05; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 1;
    consistent yes;
    residualControl { p 1e-6; U 1e-7; "(k|omega)" 1e-6; }
}
relaxationFactors { equations { U 0.9; "(k|omega)" 0.7; } fields { p 0.6; } }
"""


def _write(case: Path, rel: str, cls: str, body: str) -> None:
    path = case / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_HEADER.format(cls=cls, obj=path.name) + body)


def _vec(v: Sequence[float]) -> str:
    return "(" + " ".join(f"{x + 0.0:.9g}" for x in v) + ")"  # no "-0"


def write_case(
    study: FlowStudy,
    design: Any,
    case_dir: Any,
    *,
    max_iterations: int = 2000,
    geometry: Any = None,
) -> Dict[str, Any]:
    """Write a complete OpenFOAM case for ``study`` on ``design`` into
    ``case_dir`` and return its setup (also saved as ``setup.json``).

    Raises before writing any solver file: ``UnresolvedSurfacesError``,
    :class:`~cadbuildr.analysis.studies.StudyError`, or
    ``UnsupportedModelError`` for a study outside this adapter's scope."""
    if study.turbulence not in TURBULENCE:
        raise UnsupportedModelError(
            f"turbulence '{study.turbulence}' is not supported (one of {TURBULENCE})"
        )
    case = Path(case_dir)
    report = resolve_surfaces(design, geometry).check()
    manifest = write_patches(report, case / "constant" / "triSurface")
    part = study.bind(manifest)
    patches = {p["patch"]: p for p in part["patches"]}
    conditions = {name: p["condition"] for name, p in patches.items()}
    inlets = {n: c for n, c in conditions.items() if isinstance(c, VelocityInlet)}
    outlets = {n: c for n, c in conditions.items() if isinstance(c, PressureOutlet)}
    if not inlets or not outlets:
        raise UnsupportedModelError(
            "a flow study needs at least one VelocityInlet and one PressureOutlet"
        )
    walls = [n for n, c in conditions.items() if c is None]
    cell = (
        study.cell_size
        or min(patches[n]["area"] ** 0.5 for n in (*inlets, *outlets)) / 8
    )

    # Background mesh: a box a fraction of a cell larger than the body, so no
    # cell face falls on a body face; snappyHexMesh snaps its boundary onto the
    # named surfaces and names each mesh patch after its region.
    body = report.bodies[part["part"]]
    points = body.triangles.reshape(-1, 3) * 1e-3
    lo, hi = points.min(axis=0) - 0.37 * cell, points.max(axis=0) + 0.37 * cell
    cells = np.maximum(np.round((hi - lo) / cell).astype(int), 1)
    # A point inside the fluid: behind the largest triangle of an inlet.
    inlet = next(iter(inlets))
    triangles = body.patch(patches[inlet]["interface"]) * 1e-3
    largest = triangles[
        np.linalg.norm(
            np.cross(
                triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
            ),
            axis=1,
        ).argmax()
    ]
    inside = largest.mean(axis=0) - 0.43 * cell * np.array(
        patches[inlet]["outward_normal"]
    )
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    _write(
        case,
        "system/blockMeshDict",
        "dictionary",
        f"""
scale 1;
vertices
(
    ({x0} {y0} {z0}) ({x1} {y0} {z0}) ({x1} {y1} {z0}) ({x0} {y1} {z0})
    ({x0} {y0} {z1}) ({x1} {y0} {z1}) ({x1} {y1} {z1}) ({x0} {y1} {z1})
);
blocks ( hex (0 1 2 3 4 5 6 7) ({cells[0]} {cells[1]} {cells[2]}) simpleGrading (1 1 1) );
edges ();
boundary
(
    background {{ type patch; faces ((0 3 2 1) (4 5 6 7) (0 1 5 4) (2 3 7 6) (1 2 6 5) (0 4 7 3)); }}
);
""",
    )
    surface = Path(part["files"]["stl"]).stem
    regions = "\n".join(f"            {n} {{ name {n}; }}" for n in patches)
    levels = "\n".join(
        f"                {n} {{ level (0 0); patchInfo {{ type {'wall' if n in walls else 'patch'}; }} }}"
        for n in patches
    )
    _write(
        case,
        "system/snappyHexMeshDict",
        "dictionary",
        f"""
castellatedMesh true;
snap            true;
addLayers       false;
geometry
{{
    {part['files']['stl']}
    {{
        type triSurfaceMesh;
        name {surface};
        regions
        {{
{regions}
        }}
    }}
}}
castellatedMeshControls
{{
    maxLocalCells 1000000;
    maxGlobalCells 2000000;
    minRefinementCells 0;
    nCellsBetweenLevels 2;
    maxLoadUnbalance 0.10;
    features ();
    refinementSurfaces
    {{
        {surface}
        {{
            level (0 0);
            regions
            {{
{levels}
            }}
        }}
    }}
    resolveFeatureAngle 30;
    refinementRegions {{}}
    locationInMesh {_vec(inside)};
    allowFreeStandingZoneFaces true;
}}
{_SNAPPY_CONTROLS}""",
    )

    def field(name: str, cls: str, dimensions: str, internal: str, per_patch) -> None:
        rows = "\n".join(f"    {n} {{ {per_patch(n)} }}" for n in patches)
        _write(
            case,
            f"0/{name}",
            cls,
            f"\ndimensions {dimensions};\ninternalField uniform {internal};\n"
            f"boundaryField\n{{\n{rows}\n}}\n",
        )

    def inflow(n: str) -> str:
        normal = np.array(patches[n]["outward_normal"])
        return _vec(-inlets[n].speed * normal)

    def fixed(value: Any) -> str:
        return f"type fixedValue; value uniform {value};"

    def scalar(inlet_value: float, wall: str):
        """Boundary rows of a transported scalar (k, omega)."""
        backflow = f"type inletOutlet; inletValue uniform {inlet_value:.9g}; value uniform {inlet_value:.9g};"
        return lambda n: (
            fixed(f"{inlet_value:.9g}")
            if n in inlets
            else (
                backflow
                if n in outlets
                else f"type {wall}; value uniform {inlet_value:.9g};"
            )
        )

    field(
        "U",
        "volVectorField",
        "[0 1 -1 0 0 0 0]",
        "(0 0 0)",
        lambda n: (
            fixed(inflow(n))
            if n in inlets
            else (
                "type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);"
                if n in outlets
                else "type noSlip;"
            )
        ),
    )
    rho = study.medium.density
    field(
        "p",  # kinematic: Pa over density
        "volScalarField",
        "[0 2 -2 0 0 0 0]",
        "0",
        lambda n: (
            fixed(f"{outlets[n].pressure / rho:.9g}")
            if n in outlets
            else "type zeroGradient;"
        ),
    )
    if study.turbulence == "kOmegaSST":
        speed = max(c.speed for c in inlets.values())
        length = MIXING_LENGTH * min(patches[n]["area"] for n in inlets) ** 0.5
        k = 1.5 * (INTENSITY * speed) ** 2
        omega = k**0.5 / (0.09**0.25 * length)
        field(
            "k",
            "volScalarField",
            "[0 2 -2 0 0 0 0]",
            f"{k:.9g}",
            scalar(k, "kqRWallFunction"),
        )
        field(
            "omega",
            "volScalarField",
            "[0 0 -1 0 0 0 0]",
            f"{omega:.9g}",
            scalar(omega, "omegaWallFunction"),
        )
        field(
            "nut",
            "volScalarField",
            "[0 2 -1 0 0 0 0]",
            "0",
            lambda n: (
                "type nutkWallFunction; value uniform 0;"
                if n in walls
                else "type calculated; value uniform 0;"
            ),
        )
    _write(
        case,
        "constant/transportProperties",
        "dictionary",
        f"\ntransportModel Newtonian;\nnu {study.medium.viscosity:.9e};\n",
    )
    _write(
        case,
        "constant/turbulenceProperties",
        "dictionary",
        (
            "\nsimulationType laminar;\n"
            if study.turbulence == "laminar"
            else "\nsimulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs off; }\n"
        ),
    )
    # Results by patch name, written by the solver at the last iteration.
    reports = [
        f"    {kind}_{n} {{ type surfaceFieldValue; libs (fieldFunctionObjects); regionType patch; "
        f"name {n}; operation {operation}; fields ({what}); writeFields false; "
        "writeControl onEnd; }"
        for n in (*inlets, *outlets)
        for kind, operation, what in (
            ("flow", "sum", "phi"),
            ("pressure", "areaAverage", "p"),
        )
    ] + [
        f"    force_{n} {{ type forces; libs (forces); patches ({n}); rho rhoInf; rhoInf {rho}; "
        "CofR (0 0 0); writeControl onEnd; }"
        for n in walls
    ]
    _write(
        case,
        "system/controlDict",
        "dictionary",
        f"""
application simpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {max_iterations};
deltaT 1;
writeControl timeStep;
writeInterval {max_iterations};
purgeWrite 1;
writeFormat ascii;
writePrecision 10;
timeFormat general;
runTimeModifiable false;
functions
{{
{chr(10).join(reports)}
}}
""",
    )
    _write(case, "system/fvSchemes", "dictionary", _FV_SCHEMES)
    _write(case, "system/fvSolution", "dictionary", _FV_SOLUTION)
    setup = {
        "dag_hash": manifest["dag_hash"],
        "fluid": part["part"],
        "medium": asdict(study.medium),
        "turbulence": study.turbulence,
        "cell_size": cell,
        "background_cells": [int(c) for c in cells],
        "max_iterations": max_iterations,
        # mesh patch name -> interface name
        "openings": {n: patches[n]["interface"] for n in (*inlets, *outlets)},
        "walls": walls,
    }
    (case / "setup.json").write_text(json.dumps(setup, indent=2) + "\n")
    return setup


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #


def run_case(
    case_dir: Any,
    commands: Sequence[str] = MESH_AND_SOLVE,
    *,
    image: str = IMAGE,
    runtime: str = "docker",
    memory: str = "4g",
    cpus: float = 1,
    timeout: float = 1800,
) -> None:
    """Run OpenFOAM ``commands`` in order inside ``case_dir``, in a container
    of ``image`` with no network, at most ``memory`` and ``cpus``, killed after
    ``timeout`` seconds. Each command logs to ``log.<application>``."""
    case = Path(case_dir).resolve()
    if shutil.which(runtime) is None:
        raise SolverRunError(
            f"'{runtime}' is not installed: OpenFOAM runs in the {image} container"
        )
    # The image's entry point starts in its own home directory.
    script = "cd /case && " + " && ".join(
        f"{{ {c} > log.{c.split()[0]} 2>&1 || {{ echo {c.split()[0]}; exit 1; }}; }}"
        for c in commands
    )
    name = f"cadbuildr-openfoam-{uuid.uuid4().hex[:12]}"
    run = [runtime, "run", "--rm", "--name", name, "--network", "none"]
    run += ["--memory", memory, "--memory-swap", memory, "--cpus", str(cpus)]
    run += ["--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{case}:/case"]
    try:
        done = subprocess.run(
            [*run, image, "bash", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        subprocess.run([runtime, "kill", name], capture_output=True)
        raise SolverRunError(
            f"OpenFOAM stopped after {timeout:g} s in {case}"
        ) from None
    if done.returncode != 0:
        failed = done.stdout.strip().splitlines()[-1:] or [""]
        log = case / f"log.{failed[0]}"
        tail = log.read_text()[-2000:] if failed[0] and log.is_file() else done.stderr
        raise SolverRunError(
            f"{failed[0] or runtime} failed (exit {done.returncode}) in {case}:\n{tail}"
        )


def _last_row(path: Path) -> list:
    rows = [r for r in path.read_text().splitlines() if r and not r.startswith("#")]
    return [float(x) for x in rows[-1].replace("(", " ").replace(")", " ").split()]


def read_results(case_dir: Any) -> FlowResult:
    """Results of a solved case, by interface name. Raises
    :class:`SolverRunError` when the run stopped at the iteration limit or the
    flow rates through the openings do not balance."""
    case = Path(case_dir)
    setup = json.loads((case / "setup.json").read_text())
    rho = setup["medium"]["density"]

    def report(function: str, file: str) -> list:
        (path,) = (case / "postProcessing" / function).glob(f"*/{file}")
        return _last_row(path)

    flow, pressure, iterations = {}, {}, 0
    for patch, interface in setup["openings"].items():
        iterations, flow[interface] = report(f"flow_{patch}", "surfaceFieldValue.dat")
        pressure[interface] = (
            rho * report(f"pressure_{patch}", "surfaceFieldValue.dat")[1]
        )
    force = {w: tuple(report(f"force_{w}", "force.dat")[1:4]) for w in setup["walls"]}
    result = FlowResult(setup["dag_hash"], int(iterations), flow, pressure, force)
    if result.iterations >= setup["max_iterations"]:
        raise SolverRunError(
            f"not converged after {result.iterations} iterations in {case} (see log.simpleFoam)"
        )
    inflow = -sum(q for q in flow.values() if q < 0)
    if abs(sum(flow.values())) > BALANCE_TOL * inflow:
        raise SolverRunError(
            f"flow rates do not balance in {case}: {flow} (m3/s, positive out)"
        )
    (case / "result.json").write_text(json.dumps(asdict(result), indent=2) + "\n")
    return result


def run_flow(
    study: FlowStudy,
    design: Any,
    case_dir: Any,
    *,
    max_iterations: int = 2000,
    geometry: Optional[Any] = None,
    **limits: Any,
) -> FlowResult:
    """Write the case, mesh and solve it in the container (``limits``: see
    :func:`run_case`), and return the results by interface name."""
    write_case(
        study, design, case_dir, max_iterations=max_iterations, geometry=geometry
    )
    run_case(case_dir, **limits)
    return read_results(case_dir)
