"""CalculiX (ccx) adapter: static, buckling, modal and steady thermal studies.

``write_case`` turns a mesh with named patches and a study into an input deck:
every condition lands on the node set or element faces of the surface it
names. ``run_case`` calls ``ccx`` (``CADBUILDR_CCX``); the ``read_*``
functions return the same result types as the in-process solvers, so the two
can be compared number for number.

Ten-node tetrahedra (C3D10), SI units.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..meshing.formats import quadratic_nodes, safe_name, write_mesh
from ..meshing.tagged import TET_FACES, TaggedMesh
from ..studies import conditions as c
from ..studies.study import ModalStudy, StructuralStudy, Study, ThermalStudy
from .fem import ModalResult, StructuralResult, ThermalResult
from .process import SolverFailedError, run_solver

__all__ = [
    "CalculixCase",
    "read_buckling",
    "read_modal",
    "read_structural",
    "read_thermal",
    "run_case",
    "write_case",
]

_EDGE = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (1, 3): 8, (2, 3): 9}


@dataclass
class CalculixCase:
    directory: Path
    job: str
    mesh: TaggedMesh
    study: Study
    applied: Dict[str, np.ndarray]  # N per loaded surface (structural)
    buckling_modes: int = 0


def _label(name: str) -> str:
    return safe_name(name).upper()


def _face_lines(mesh: TaggedMesh, name: str, text: str) -> List[str]:
    """One line per element face of a patch: ``<element>, <text with {face}>``."""
    elements, faces = mesh.facet_elements()
    mask = mesh.facet_patch == mesh.patch_index(name)
    return [
        f"{int(e) + 1}, " + text.format(face=int(f) + 1)
        for e, f in zip(elements[mask], faces[mask])
    ]


def _facet_loads(mesh: TaggedMesh, name: str, forces: np.ndarray) -> np.ndarray:
    """Consistent nodal loads ``(nodes10, 3)`` of a force per facet of a patch,
    uniform over each six-node triangle: a third on each mid-edge node,
    nothing on the corners."""
    points, tets = quadratic_nodes(mesh)
    elements, faces = mesh.facet_elements()
    mask = mesh.facet_patch == mesh.patch_index(name)
    loads = np.zeros((len(points), 3))
    for element, face, force in zip(elements[mask], faces[mask], forces):
        a, b, d = TET_FACES[int(face)]
        for u, v in ((a, b), (b, d), (a, d)):
            loads[int(tets[element, _EDGE[(min(u, v), max(u, v))]])] += force / 3.0
    return loads


def _external_loads(mesh: TaggedMesh, study: StructuralStudy) -> np.ndarray:
    """Consistent nodal loads of the study on the ten-node mesh (N)."""
    points, tets = quadratic_nodes(mesh)
    loads = np.zeros((len(points), 3))
    for name, cond in study.on.items():
        mask = mesh.facet_patch == mesh.patch_index(name)
        if isinstance(cond, c.Pressure):
            corners = mesh.points[mesh.facets[mask]]
            vectors = 0.5 * np.cross(
                corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
            )
            loads += _facet_loads(mesh, name, -cond.value * vectors)
        elif isinstance(cond, c.Force):
            areas = mesh.facet_areas()[mask]
            loads += _facet_loads(
                mesh, name, np.outer(areas / areas.sum(), cond.vector)
            )
    if study.acceleration is not None:
        # Straight-edged ten-node tetrahedron: -1/20 of its weight on each
        # corner, 1/5 on each mid-edge node.
        weight = (
            study.material_for(mesh.region).density
            * mesh.tet_volumes()[:, None]
            * np.asarray(study.acceleration, dtype=float)
        )
        np.add.at(loads, tets[:, :4], -weight[:, None, :] / 20.0)
        np.add.at(loads, tets[:, 4:], weight[:, None, :] / 5.0)
    return loads


def _held_dofs(mesh: TaggedMesh, study: Study) -> Dict[str, np.ndarray]:
    """Per held surface, a ``(nodes10, 3)`` mask of the degrees of freedom it
    holds; a degree of freedom held by two surfaces counts for the first."""
    points, _ = quadratic_nodes(mesh)
    taken = np.zeros((len(points), 3), dtype=bool)
    out = {}
    for name, cond in study.on.items():
        if not isinstance(cond, (c.Fixed, c.Displacement, c.Symmetry)):
            continue
        axes = [0, 1, 2]
        if isinstance(cond, c.Displacement):
            axes = [i for i, v in enumerate(cond.value) if v is not None]
        elif isinstance(cond, c.Symmetry):
            axes = [int(np.argmax(np.abs(mesh.patch_normal_area(name))))]
        mask = np.zeros_like(taken)
        nodes = _patch_nodes10(mesh, name)
        for axis in axes:
            mask[nodes, axis] = True
        mask &= ~taken
        taken |= mask
        out[name] = mask
    return out


def _patch_nodes10(mesh: TaggedMesh, name: str) -> np.ndarray:
    """Corner and mid-edge nodes of a patch on the ten-node mesh."""
    _, tets = quadratic_nodes(mesh)
    elements, faces = mesh.facet_elements()
    mask = mesh.facet_patch == mesh.patch_index(name)
    nodes = [mesh.facets[mask].ravel()]
    for element, face in zip(elements[mask], faces[mask]):
        a, b, d = TET_FACES[int(face)]
        nodes.append(
            np.array(
                [
                    tets[element, _EDGE[(min(u, v), max(u, v))]]
                    for u, v in ((a, b), (b, d), (a, d))
                ]
            )
        )
    return np.unique(np.concatenate(nodes))


def write_case(
    mesh: TaggedMesh,
    study: Study,
    directory: Any,
    *,
    job: str = "job",
    buckling_modes: int = 0,
) -> CalculixCase:
    """Write ``mesh.inp`` and ``<job>.inp`` for ``study`` (checked first).
    ``buckling_modes``: for a structural study, solve for that many buckling
    factors of its loads instead of the static response."""
    study.check(mesh.patches)
    out = Path(directory)
    write_mesh(mesh, out / "mesh.inp", order=2)
    region = _label(mesh.region)
    material = study.material_for(mesh.region)
    deck = [
        f"** cadbuildr-analysis: study '{study.name}' ({study.key()[:12]}) on dag {mesh.dag_hash[:12]}",
        "*INCLUDE, INPUT=mesh.inp",
        "*MATERIAL, NAME=MAT",
        "*ELASTIC",
        f"{material.young_modulus:.9e}, {material.poisson_ratio}",
        "*DENSITY",
        f"{material.density:.9e}",
    ]
    if material.thermal_conductivity is not None:
        deck += ["*CONDUCTIVITY", f"{material.thermal_conductivity:.9e}"]
    deck.append(f"*SOLID SECTION, ELSET={region}, MATERIAL=MAT")
    applied: Dict[str, np.ndarray] = {}

    if isinstance(study, ThermalStudy):
        # Starting temperature of the iteration (the study check requires one level).
        level = next(
            (cond.value if isinstance(cond, c.Temperature) else cond.ambient)
            for cond in study.on.values()
            if isinstance(cond, (c.Temperature, c.Convection))
        )
        deck += [
            "*INITIAL CONDITIONS, TYPE=TEMPERATURE",
            f"NALL, {level}",
            "*STEP",
            "*HEAT TRANSFER, STEADY STATE",
        ]
        fixed = [
            f"{_label(n)}, 11, 11, {cond.value}"
            for n, cond in study.of(c.Temperature).items()
        ]
        if fixed:
            deck += ["*BOUNDARY", *fixed]
        films, fluxes = [], []
        for name, cond in study.on.items():
            if isinstance(cond, c.Convection):
                films += _face_lines(
                    mesh, name, f"F{{face}}, {cond.ambient}, {cond.coefficient}"
                )
            elif isinstance(cond, (c.HeatFlux, c.HeatPower)):
                flux = (
                    cond.value
                    if isinstance(cond, c.HeatFlux)
                    else cond.value / mesh.patch_area(name)
                )
                fluxes += _face_lines(mesh, name, f"S{{face}}, {flux:.12e}")
        if study.generation:
            fluxes.append(f"{region}, BF, {study.generation:.12e}")
        if films:
            deck += ["*FILM", *films]
        if fluxes:
            deck += ["*DFLUX", *fluxes]
        deck += ["*NODE PRINT, NSET=NALL", "NT"]
        for name in study.of(c.Temperature):
            deck += [f"*NODE PRINT, NSET={_label(name)}, TOTALS=ONLY", "RFL"]
        deck.append("*END STEP")
    else:
        held = []
        for name, cond in study.on.items():
            if isinstance(cond, c.Fixed):
                held.append(f"{_label(name)}, 1, 3")
            elif isinstance(cond, c.Displacement):
                held += [
                    f"{_label(name)}, {i + 1}, {i + 1}, {v}"
                    for i, v in enumerate(cond.value)
                    if v is not None
                ]
            elif isinstance(cond, c.Symmetry):
                axis = int(np.argmax(np.abs(mesh.patch_normal_area(name)))) + 1
                held.append(f"{_label(name)}, {axis}, {axis}")
        if held:
            deck += ["*BOUNDARY", *held]
        deck.append("*STEP")
        if isinstance(study, ModalStudy):
            free = not held
            deck += ["*FREQUENCY", f"{study.modes + (6 if free else 0)}", "*END STEP"]
        else:
            deck += ["*BUCKLE", f"{buckling_modes}"] if buckling_modes else ["*STATIC"]
            nodal, distributed = [], []
            for name, cond in study.on.items():
                if isinstance(cond, c.Pressure):
                    distributed += _face_lines(
                        mesh, name, f"P{{face}}, {cond.value:.12e}"
                    )
                    applied[name] = -cond.value * mesh.patch_normal_area(name)
                elif isinstance(cond, c.Force):
                    areas = mesh.facet_areas()[
                        mesh.facet_patch == mesh.patch_index(name)
                    ]
                    loads = _facet_loads(
                        mesh, name, np.outer(areas / areas.sum(), cond.vector)
                    )
                    nodal += [
                        f"{node + 1}, {axis + 1}, {loads[node, axis]:.12e}"
                        for node in np.flatnonzero(np.abs(loads).sum(axis=1))
                        for axis in range(3)
                        if loads[node, axis] != 0.0
                    ]
                    applied[name] = loads.sum(axis=0)
            if study.acceleration is not None:
                g = np.asarray(study.acceleration, dtype=float)
                size = float(np.linalg.norm(g))
                distributed.append(
                    f"{region}, GRAV, {size:.12e}, "
                    + ", ".join(f"{v:.12e}" for v in g / size)
                )
                applied["body"] = material.density * mesh.volume * g
            if nodal:
                deck += ["*CLOAD", *nodal]
            if distributed:
                deck += ["*DLOAD", *distributed]
            if not buckling_modes:
                # RF is the internal force K u at every node; reactions are
                # taken from it in read_structural.
                deck += ["*NODE PRINT, NSET=NALL", "U", "*NODE PRINT, NSET=NALL", "RF"]
                deck += [f"*EL PRINT, ELSET={region}", "S"]
            deck.append("*END STEP")
    (out / f"{job}.inp").write_text("\n".join(deck) + "\n")
    return CalculixCase(out, job, mesh, study, applied, buckling_modes)


def run_case(case: CalculixCase, *, timeout: float = 900.0) -> str:
    output = run_solver(
        "CADBUILDR_CCX",
        "ccx",
        case.directory,
        [case.job],
        log="ccx.log",
        timeout=timeout,
    )
    if "*ERROR" in output:
        raise SolverFailedError(f"ccx reported an error:\n{output[-2000:]}")
    return output


# --------------------------------------------------------------------------- #
# Reading <job>.dat
# --------------------------------------------------------------------------- #

_NUMBER = re.compile(r"^[\s\d.+\-Ee]+$")


def _blocks(case: CalculixCase) -> List[Tuple[str, np.ndarray]]:
    """``(heading, rows)`` for every printed table of the .dat file; a heading
    spread over several lines is joined with ``|``."""
    path = case.directory / f"{case.job}.dat"
    if not path.exists():
        raise SolverFailedError(f"{path} is missing: ccx wrote no results")
    blocks: List[Tuple[str, List[List[float]]]] = []
    heading: List[str] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        if _NUMBER.match(line) and (blocks or heading):
            if heading:
                blocks.append((" | ".join(heading).lower(), []))
                heading = []
            blocks[-1][1].append([float(v) for v in line.split()])
        else:
            heading.append(line.strip())
    return [(header, np.array(rows)) for header, rows in blocks if rows]


def _find(
    blocks: List[Tuple[str, np.ndarray]], *words: str, set_name: Optional[str] = None
) -> np.ndarray:
    for header, rows in blocks:
        if all(word in header for word in words) and (
            set_name is None or f"set {set_name.lower()} " in header + " "
        ):
            return rows
    wanted = " ".join(words) + (f" for set {set_name}" if set_name else "")
    raise SolverFailedError(f"no '{wanted}' table in the ccx output")


def read_structural(case: CalculixCase) -> StructuralResult:
    mesh, blocks = case.mesh, _blocks(case)
    nodal = _find(blocks, "displacements", set_name="NALL")
    displacement = np.zeros((int(nodal[:, 0].max()), 3))
    displacement[nodal[:, 0].astype(int) - 1] = nodal[:, 1:4]
    forces = _find(blocks, "forces", set_name="NALL")
    internal = np.zeros_like(displacement)
    internal[forces[:, 0].astype(int) - 1] = forces[:, 1:4]
    # K u = f_ext + R at every node: the support's force is K u - f_ext on
    # the degrees of freedom it holds.
    support = internal - _external_loads(mesh, case.study)
    reactions = {
        name: (support * mask).sum(axis=0)
        for name, mask in _held_dofs(mesh, case.study).items()
    }
    stress = _find(blocks, "stresses")
    sxx, syy, szz, sxy, sxz, syz = (stress[:, i] for i in range(2, 8))
    mises = np.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (sxy**2 + sxz**2 + syz**2)
    )
    element = stress[:, 0].astype(int) - 1
    mean = np.bincount(element, weights=mises, minlength=len(mesh.tets)) / np.maximum(
        np.bincount(element, minlength=len(mesh.tets)), 1
    )
    return StructuralResult(
        mesh=mesh,
        displacement=displacement[: len(mesh.points)],
        von_mises=mean,
        reactions=reactions,
        applied=dict(case.applied),
        strain_energy=float("nan"),
    )


def read_modal(case: CalculixCase) -> ModalResult:
    table = _find(_blocks(case), "mode no", "eigenvalue")
    frequencies = table[:, 3]
    free = not any(
        isinstance(cond, (c.Fixed, c.Symmetry)) for cond in case.study.on.values()
    )
    if free:
        frequencies = frequencies[6:]
    return ModalResult(
        mesh=case.mesh,
        frequencies=frequencies,
        shapes=np.zeros((0, len(case.mesh.points), 3)),
        free=free,
    )


def read_buckling(case: CalculixCase) -> np.ndarray:
    """Buckling factors: multiples of the study's loads at which the body buckles."""
    return _find(_blocks(case), "buckling")[:, 1]


def read_thermal(case: CalculixCase) -> ThermalResult:
    mesh, blocks = case.mesh, _blocks(case)
    nodal = _find(blocks, "temperatures", set_name="NALL")
    temperature = np.zeros(int(nodal[:, 0].max()))
    temperature[nodal[:, 0].astype(int) - 1] = nodal[:, 1]
    flows = {}
    for name, cond in case.study.on.items():
        if isinstance(cond, c.Temperature):
            flows[name] = float(_find(blocks, "total", set_name=_label(name))[0, 0])
        elif isinstance(cond, (c.HeatFlux, c.HeatPower)):
            flows[name] = cond.value * (
                mesh.patch_area(name) if isinstance(cond, c.HeatFlux) else 1.0
            )
    return ThermalResult(
        mesh=mesh, temperature=temperature[: len(mesh.points)], heat_flow=flows
    )
