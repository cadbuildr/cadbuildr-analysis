"""SU2 adapter: steady compressible flow of a perfect gas without viscosity.

``write_case`` writes ``mesh.su2`` (patch names as markers) and a
configuration whose markers are the study's surfaces; ``run_case`` runs
``SU2_CFD`` (``CADBUILDR_SU2``); ``read_gas_flow`` reads the nodal solution
and integrates it over the named patches itself, so the numbers do not depend
on a solver report format.

Subset: Euler equations, calorically perfect gas, total-condition inlets,
static-pressure outlets, slip walls, symmetry planes. Tested with SU2 8.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np

from ..meshing.formats import safe_name, write_mesh
from ..meshing.tagged import TaggedMesh
from ..studies import conditions as c
from ..studies.study import GasFlowStudy
from .fem import EquilibriumError
from .process import SolverFailedError, run_solver

__all__ = ["GasFlowResult", "Su2Case", "read_gas_flow", "run_case", "write_case"]


@dataclass
class Su2Case:
    directory: Path
    mesh: TaggedMesh
    study: GasFlowStudy


def _marker_list(names: Iterable[str]) -> str:
    names = list(names)
    return "( " + ", ".join(names) + " )" if names else "( NONE )"


def write_case(
    mesh: TaggedMesh,
    study: GasFlowStudy,
    directory: Any,
    *,
    openings: Iterable[str] = (),
    iterations: int = 1500,
    cfl: float = 10.0,
    residual: float = -9.0,
) -> Su2Case:
    study.check(mesh.patches, openings)
    case = Path(directory)
    write_mesh(mesh, case / "mesh.su2")
    present = [
        name for i, name in enumerate(mesh.patches) if (mesh.facet_patch == i).any()
    ]
    cond = {name: study.on.get(name, c.Wall(slip=True)) for name in present}
    inlets = {n: k for n, k in cond.items() if isinstance(k, c.StagnationInlet)}
    outlets = {n: k for n, k in cond.items() if isinstance(k, c.PressureOutlet)}
    inlet_entries = []
    for name, k in inlets.items():
        direction = -mesh.patch_normal_area(name) / mesh.patch_area(name)
        inlet_entries.append(
            f"{safe_name(name)}, {k.total_temperature}, {k.total_pressure}, "
            + ", ".join(f"{v:.9f}" for v in direction)
        )
    first = next(iter(inlets.values()))
    back = min(k.pressure for k in outlets.values())
    lines = [
        f"% cadbuildr-analysis: study '{study.name}' ({study.key()[:12]}) on dag {mesh.dag_hash[:12]}",
        "SOLVER= EULER",
        "MATH_PROBLEM= DIRECT",
        "RESTART_SOL= NO",
        "% Starting state: slow flow at the outlet pressure.",
        "MACH_NUMBER= 0.1",
        "AOA= 0.0",
        "SIDESLIP_ANGLE= 0.0",
        "INIT_OPTION= TD_CONDITIONS",
        "FREESTREAM_OPTION= TEMPERATURE_FS",
        f"FREESTREAM_PRESSURE= {back}",
        f"FREESTREAM_TEMPERATURE= {first.total_temperature}",
        "REF_DIMENSIONALIZATION= DIMENSIONAL",
        "FLUID_MODEL= IDEAL_GAS",
        f"GAMMA_VALUE= {study.gas.heat_capacity_ratio}",
        f"GAS_CONSTANT= {study.gas.gas_constant}",
        "MARKER_EULER= "
        + _marker_list(safe_name(n) for n, k in cond.items() if isinstance(k, c.Wall)),
        "MARKER_SYM= "
        + _marker_list(
            safe_name(n) for n, k in cond.items() if isinstance(k, c.Symmetry)
        ),
        "INLET_TYPE= TOTAL_CONDITIONS",
        "MARKER_INLET= ( " + ", ".join(inlet_entries) + " )",
        "MARKER_OUTLET= ( "
        + ", ".join(f"{safe_name(n)}, {k.pressure}" for n, k in outlets.items())
        + " )",
        "NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES",
        f"CFL_NUMBER= {cfl}",
        "CFL_ADAPT= NO",
        f"ITER= {iterations}",
        "LINEAR_SOLVER= FGMRES",
        "LINEAR_SOLVER_PREC= ILU",
        "LINEAR_SOLVER_ERROR= 1E-4",
        "LINEAR_SOLVER_ITER= 8",
        "CONV_NUM_METHOD_FLOW= ROE",
        "MUSCL_FLOW= YES",
        "SLOPE_LIMITER_FLOW= VENKATAKRISHNAN",
        "VENKAT_LIMITER_COEFF= 0.05",
        "TIME_DISCRE_FLOW= EULER_IMPLICIT",
        "CONV_FIELD= RMS_DENSITY",
        f"CONV_RESIDUAL_MINVAL= {residual}",
        "CONV_STARTITER= 10",
        "MESH_FILENAME= mesh.su2",
        "MESH_FORMAT= SU2",
        "OUTPUT_FILES= ( RESTART_ASCII )",
        "RESTART_FILENAME= restart_flow",
        "OUTPUT_WRT_FREQ= 100000",
        "SCREEN_OUTPUT= ( INNER_ITER, RMS_DENSITY, RMS_ENERGY )",
        "SCREEN_WRT_FREQ_INNER= 25",
        "HISTORY_OUTPUT= ( ITER, RMS_RES )",
        "CONV_FILENAME= history",
        "TABULAR_FORMAT= CSV",
    ]
    (case / "case.cfg").write_text("\n".join(lines) + "\n")
    return Su2Case(case, mesh, study)


def run_case(case: Su2Case, *, timeout: float = 900.0) -> str:
    output = run_solver(
        "CADBUILDR_SU2",
        "SU2_CFD",
        case.directory,
        ["case.cfg"],
        log="su2.log",
        timeout=timeout,
    )
    if not (case.directory / "restart_flow.csv").exists():
        raise SolverFailedError(f"SU2 wrote no solution:\n{output[-2000:]}")
    return output


@dataclass
class GasFlowResult:
    mesh: TaggedMesh
    density: np.ndarray  # (nodes,) kg/m3
    velocity: np.ndarray  # (nodes, 3) m/s
    pressure: np.ndarray  # (nodes,) Pa absolute
    temperature: np.ndarray  # (nodes,) K
    mach: np.ndarray  # (nodes,)
    residual: float  # last log10 RMS density residual

    def _facet_values(self, name: str, values: np.ndarray) -> np.ndarray:
        return values[self.mesh.patch_facets(name)].mean(axis=1)

    def _area_vectors(self, name: str) -> np.ndarray:
        p = self.mesh.points[self.mesh.patch_facets(name)]
        return 0.5 * np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])

    def mass_flow(self, name: str) -> float:
        """kg/s leaving the volume through a surface (negative: entering)."""
        momentum = self._facet_values(name, self.density[:, None] * self.velocity)
        return float(np.einsum("ij,ij->", momentum, self._area_vectors(name)))

    def patch_mean(self, name: str, values: np.ndarray) -> float:
        """Area mean of a nodal field on a surface."""
        areas = np.linalg.norm(self._area_vectors(name), axis=1)
        return float((self._facet_values(name, values) * areas).sum() / areas.sum())

    def momentum_flux(self, name: str, ambient: float = 0.0) -> np.ndarray:
        """Momentum leaving through a surface plus pressure above ``ambient``
        on it (N): summed over the openings, minus the thrust on the body."""
        vectors = self._area_vectors(name)
        through = np.einsum(
            "ij,ij->i",
            self._facet_values(name, self.density[:, None] * self.velocity),
            vectors,
        )
        speed = self._facet_values(name, self.velocity)
        gauge = self._facet_values(name, self.pressure) - ambient
        return (through[:, None] * speed + gauge[:, None] * vectors).sum(axis=0)

    def check_continuity(self, tolerance: float = 5e-3) -> "GasFlowResult":
        flows = {
            name: self.mass_flow(name)
            for name in self.mesh.patches
            if (self.mesh.facet_patch == self.mesh.patch_index(name)).any()
        }
        entering = -sum(v for v in flows.values() if v < 0)
        if abs(sum(flows.values())) > tolerance * max(entering, 1e-30):
            raise EquilibriumError(
                f"mass flow through the boundary does not balance: {flows}"
            )
        return self

    def fields(self) -> Dict[str, Dict[str, np.ndarray]]:
        return {
            "point_data": {
                "mach": self.mach,
                "pressure": self.pressure,
                "temperature": self.temperature,
                "velocity": self.velocity,
            },
            "cell_data": {},
        }


def read_gas_flow(case: Su2Case) -> GasFlowResult:
    with open(case.directory / "restart_flow.csv", newline="") as handle:
        rows = list(csv.reader(handle))
    header = [h.strip().strip('"') for h in rows[0]]
    data = np.array(
        [[float(v) for v in row] for row in rows[1:] if len(row) == len(header)]
    )
    if len(data) != len(case.mesh.points):
        raise SolverFailedError(
            f"the SU2 solution has {len(data)} nodes, the mesh {len(case.mesh.points)}"
        )
    data = data[np.argsort(data[:, header.index("PointID")])]
    column = lambda name: data[:, header.index(name)]  # noqa: E731
    # The restart file holds the conservative variables only.
    gamma, gas_constant = (
        case.study.gas.heat_capacity_ratio,
        case.study.gas.gas_constant,
    )
    density = column("Density")
    velocity = (
        np.stack([column(f"Momentum_{axis}") for axis in "xyz"], axis=1)
        / density[:, None]
    )
    pressure = (gamma - 1) * (
        column("Energy") - 0.5 * density * np.einsum("ij,ij->i", velocity, velocity)
    )
    history = (case.directory / "history.csv").read_text().strip().splitlines()
    names = [h.strip().strip('"') for h in history[0].split(",")]
    last = history[-1].split(",")
    residual = (
        float(last[names.index("rms[Rho]")]) if "rms[Rho]" in names else float("nan")
    )
    return GasFlowResult(
        mesh=case.mesh,
        density=density,
        velocity=velocity,
        pressure=pressure,
        temperature=pressure / (density * gas_constant),
        mach=np.linalg.norm(velocity, axis=1) / np.sqrt(gamma * pressure / density),
        residual=residual,
    )
