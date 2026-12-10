"""Static, modal and thermal studies solved in-process with scikit-fem.

Quadratic tetrahedra on the straight-sided mesh of the body. Boundary
conditions are applied on the mesh's named patches, so nothing here knows a
coordinate of the design.

Scope: one body, small strains, one isotropic material, steady state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..meshing.tagged import TaggedMesh
from ..studies import conditions as c
from ..studies.study import ModalStudy, StructuralStudy, StudyError, ThermalStudy

__all__ = [
    "EquilibriumError",
    "FemUnavailableError",
    "ModalResult",
    "StructuralResult",
    "ThermalResult",
    "solve_modal",
    "solve_structural",
    "solve_thermal",
]


class FemUnavailableError(RuntimeError):
    """scikit-fem is not installed (``cadbuildr-analysis[fem]``)."""


class EquilibriumError(RuntimeError):
    """A solution does not balance: reactions against loads, or heat in against heat out."""


def _skfem():
    try:
        import skfem
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise FemUnavailableError(
            "in-process studies need scikit-fem: install cadbuildr-analysis[fem]"
        ) from exc
    return skfem


class _Model:
    """The scikit-fem mesh of a :class:`TaggedMesh` and its patches as facet sets."""

    def __init__(self, mesh: TaggedMesh) -> None:
        skfem = _skfem()
        self.mesh = mesh
        self.m = skfem.MeshTet(
            np.ascontiguousarray(mesh.points.T), np.ascontiguousarray(mesh.tets.T)
        )
        index = {
            tuple(f): i
            for i, f in zip(
                self.m.boundary_facets(),
                np.sort(self.m.facets[:, self.m.boundary_facets()].T, axis=1),
            )
        }
        self.facets: Dict[str, np.ndarray] = {}
        keys = [tuple(f) for f in np.sort(mesh.facets, axis=1)]
        for i, name in enumerate(mesh.patches):
            self.facets[name] = np.array(
                [index[keys[j]] for j in np.nonzero(mesh.facet_patch == i)[0]],
                dtype=np.int64,
            )

    def patch_axis(self, name: str) -> int:
        """Global axis a flat patch is normal to (for symmetry planes)."""
        area = self.mesh.patch_normal_area(name)
        total = self.mesh.patch_area(name)
        axis = int(np.argmax(np.abs(area)))
        if abs(abs(area[axis]) - total) > 1e-6 * total:
            raise StudyError(
                [
                    f"'{name}' is not a flat face normal to a global axis: symmetry is applied on such faces only"
                ],
            )
        return axis


# --------------------------------------------------------------------------- #
# Structural
# --------------------------------------------------------------------------- #


@dataclass
class StructuralResult:
    mesh: TaggedMesh
    displacement: np.ndarray  # (nodes, 3), m
    von_mises: np.ndarray  # (tets,), Pa, mean over each element
    reactions: Dict[str, np.ndarray]  # N, force the support applies to the body
    applied: Dict[
        str, np.ndarray
    ]  # N, per loaded surface; "body" for the acceleration load
    strain_energy: float  # J

    @property
    def max_displacement(self) -> float:
        return float(np.linalg.norm(self.displacement, axis=1).max())

    @property
    def max_von_mises(self) -> float:
        return float(self.von_mises.max())

    def patch_displacement(self, name: str) -> np.ndarray:
        """Mean displacement of a surface's nodes (m)."""
        return self.displacement[self.mesh.patch_nodes(name)].mean(axis=0)

    def check_equilibrium(self, tolerance: float = 1e-6) -> "StructuralResult":
        """Reactions must balance the applied loads."""
        applied = sum(self.applied.values(), np.zeros(3))
        reaction = sum(self.reactions.values(), np.zeros(3))
        scale = max(np.linalg.norm(applied), np.linalg.norm(reaction), 1e-30)
        if np.linalg.norm(applied + reaction) > tolerance * scale:
            raise EquilibriumError(
                f"applied {applied} N and reactions {reaction} N do not balance"
            )
        return self

    def fields(self) -> Dict[str, Dict[str, np.ndarray]]:
        return {
            "point_data": {"displacement": self.displacement},
            "cell_data": {"von_mises": self.von_mises},
        }


def _vector_basis(model: _Model):
    skfem = _skfem()
    element = skfem.ElementVector(skfem.ElementTetP2())
    return element, skfem.Basis(model.m, element)


def _component_dofs(
    basis: Any, facets: np.ndarray, axes: Tuple[int, ...] = (0, 1, 2)
) -> List[np.ndarray]:
    dofs = basis.get_dofs(facets)
    return [dofs.all(f"u^{axis + 1}") for axis in axes]


def _structural_system(model: _Model, study: Any):
    """Stiffness, load vector, per-surface load vectors and the constraints."""
    skfem = _skfem()
    from skfem.helpers import dot
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    element, basis = _vector_basis(model)
    material = study.material_for(model.mesh.region)
    stiffness = skfem.asm(
        linear_elasticity(
            *lame_parameters(material.young_modulus, material.poisson_ratio)
        ),
        basis,
    )
    loads: Dict[str, np.ndarray] = {}
    for name, cond in study.on.items():
        if not isinstance(cond, (c.Pressure, c.Force)):
            continue
        facet_basis = skfem.FacetBasis(model.m, element, facets=model.facets[name])
        if isinstance(cond, c.Pressure):
            form = skfem.LinearForm(lambda v, w, p=cond.value: -p * dot(w.n, v))
        else:
            traction = np.asarray(cond.vector, dtype=float) / model.mesh.patch_area(
                name
            )
            form = skfem.LinearForm(
                lambda v, w, t=traction: t[0] * v[0] + t[1] * v[1] + t[2] * v[2]
            )
        loads[name] = skfem.asm(form, facet_basis)
    acceleration = getattr(study, "acceleration", None)
    if acceleration is not None:
        body = material.density * np.asarray(acceleration, dtype=float)
        loads["body"] = skfem.asm(
            skfem.LinearForm(
                lambda v, w, b=body: b[0] * v[0] + b[1] * v[1] + b[2] * v[2]
            ),
            basis,
        )

    prescribed = basis.zeros()
    held: Dict[str, List[Tuple[int, np.ndarray]]] = {}
    for name, cond in study.on.items():
        facets = model.facets[name]
        if isinstance(cond, c.Fixed):
            held[name] = list(enumerate(_component_dofs(basis, facets)))
        elif isinstance(cond, c.Displacement):
            axes = tuple(i for i, v in enumerate(cond.value) if v is not None)
            held[name] = list(zip(axes, _component_dofs(basis, facets, axes)))
            for axis, dofs in held[name]:
                prescribed[dofs] = cond.value[axis]
        elif isinstance(cond, c.Symmetry):
            axis = model.patch_axis(name)
            held[name] = [(axis, _component_dofs(basis, facets, (axis,))[0])]
    return basis, stiffness, loads, prescribed, held


def solve_structural(mesh: TaggedMesh, study: StructuralStudy) -> StructuralResult:
    """Solve a linear static study on ``mesh``. The study is checked first
    (:class:`~..studies.StudyError`); the result's ``check_equilibrium``
    compares reactions with applied loads."""
    skfem = _skfem()
    from skfem.helpers import eye, sym_grad, trace
    from skfem.models.elasticity import lame_parameters

    study.check(mesh.patches)
    material = study.material_for(mesh.region)
    model = _Model(mesh)
    basis, stiffness, loads, prescribed, held = _structural_system(model, study)
    load = sum(loads.values(), basis.zeros())
    fixed = np.unique(
        np.concatenate([dofs for parts in held.values() for _, dofs in parts])
    )
    solution = skfem.solve(*skfem.condense(stiffness, load, x=prescribed, D=fixed))

    residual = stiffness @ solution - load
    reactions = {}
    for name, parts in held.items():
        force = np.zeros(3)
        for axis, dofs in parts:
            force[axis] = residual[dofs].sum()
        reactions[name] = force
    applied = {
        name: np.array(
            [
                vector[basis.nodal_dofs[axis]].sum()
                + vector[basis.edge_dofs[axis]].sum()
                for axis in range(3)
            ]
        )
        for name, vector in loads.items()
    }

    lam, mu = lame_parameters(material.young_modulus, material.poisson_ratio)
    strain = sym_grad(basis.interpolate(solution))
    stress = 2.0 * mu * strain + lam * eye(trace(strain), 3)
    mises = np.sqrt(
        0.5
        * (
            (stress[0, 0] - stress[1, 1]) ** 2
            + (stress[1, 1] - stress[2, 2]) ** 2
            + (stress[2, 2] - stress[0, 0]) ** 2
        )
        + 3.0 * (stress[0, 1] ** 2 + stress[1, 2] ** 2 + stress[0, 2] ** 2)
    )
    return StructuralResult(
        mesh=mesh,
        displacement=solution[basis.nodal_dofs].T.copy(),
        von_mises=np.asarray(mises).mean(axis=1),
        reactions=reactions,
        applied=applied,
        strain_energy=float(0.5 * solution @ (stiffness @ solution)),
    )


# --------------------------------------------------------------------------- #
# Modal
# --------------------------------------------------------------------------- #


@dataclass
class ModalResult:
    mesh: TaggedMesh
    frequencies: np.ndarray  # Hz, ascending
    shapes: np.ndarray  # (modes, nodes, 3), each scaled to a largest displacement of 1
    free: bool  # True when nothing held the body (rigid-body modes left out)

    def fields(self) -> Dict[str, Dict[str, np.ndarray]]:
        return {
            "point_data": {
                f"mode_{i + 1}_{f:.0f}Hz": s
                for i, (f, s) in enumerate(zip(self.frequencies, self.shapes))
            },
            "cell_data": {},
        }


def solve_modal(mesh: TaggedMesh, study: ModalStudy) -> ModalResult:
    """Lowest natural frequencies of the body, held on the study's Fixed and
    Symmetry surfaces, or free when it has none."""
    skfem = _skfem()
    from scipy.sparse.linalg import eigsh
    from skfem.helpers import dot

    study.check(mesh.patches)
    material = study.material_for(mesh.region)
    model = _Model(mesh)
    basis, stiffness, _, _, held = _structural_system(model, study)
    mass = skfem.asm(
        skfem.BilinearForm(lambda u, v, w: material.density * dot(u, v)), basis
    )
    fixed = (
        np.unique(
            np.concatenate([dofs for parts in held.values() for _, dofs in parts])
        )
        if held
        else np.zeros(0, dtype=np.int64)
    )
    free_dofs = np.setdiff1d(np.arange(basis.N), fixed)
    k = stiffness[free_dofs][:, free_dofs].tocsc()
    m = mass[free_dofs][:, free_dofs].tocsc()
    rigid = 0 if held else 6
    # Shift-invert just below zero: also regular for a free body.
    shift = -1e-6 * k.diagonal().sum() / m.diagonal().sum()
    values, vectors = eigsh(k, k=study.modes + rigid, M=m, sigma=shift, which="LM")
    order = np.argsort(values)[rigid:]
    frequencies = np.sqrt(np.maximum(values[order], 0.0)) / (2.0 * np.pi)
    shapes = []
    for column in order:
        full = basis.zeros()
        full[free_dofs] = vectors[:, column]
        shape = full[basis.nodal_dofs].T
        shapes.append(shape / np.linalg.norm(shape, axis=1).max())
    return ModalResult(
        mesh=mesh, frequencies=frequencies, shapes=np.array(shapes), free=not held
    )


# --------------------------------------------------------------------------- #
# Thermal
# --------------------------------------------------------------------------- #


@dataclass
class ThermalResult:
    mesh: TaggedMesh
    temperature: np.ndarray  # (nodes,)
    heat_flow: Dict[
        str, float
    ]  # W into the body through each surface; "source" for generation
    flux: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3))
    )  # (tets, 3), W/m2

    def patch_temperature(self, name: str) -> float:
        return float(self.temperature[self.mesh.patch_nodes(name)].mean())

    def check_balance(self, tolerance: float = 1e-6) -> "ThermalResult":
        """Heat entering the body must equal heat leaving it."""
        flows = np.array(list(self.heat_flow.values()))
        scale = max(np.abs(flows).max(), 1e-30)
        if abs(flows.sum()) > tolerance * scale:
            raise EquilibriumError(f"heat flows do not balance: {self.heat_flow}")
        return self

    def fields(self) -> Dict[str, Dict[str, np.ndarray]]:
        return {
            "point_data": {"temperature": self.temperature},
            "cell_data": {"heat_flux": self.flux},
        }


def solve_thermal(mesh: TaggedMesh, study: ThermalStudy) -> ThermalResult:
    """Steady conduction with prescribed temperatures, heat flows and
    convection on named surfaces; every other surface is insulated."""
    skfem = _skfem()
    from skfem.helpers import dot, grad

    study.check(mesh.patches)
    material = study.material_for(mesh.region)
    model = _Model(mesh)
    element = skfem.ElementTetP2()
    basis = skfem.Basis(model.m, element)
    k = material.require("thermal_conductivity")
    matrix = skfem.asm(
        skfem.BilinearForm(lambda u, v, w: k * dot(grad(u), grad(v))), basis
    )
    load = basis.zeros()
    flows: Dict[str, float] = {}
    if study.generation:
        load += skfem.asm(skfem.LinearForm(lambda v, w: study.generation * v), basis)
        flows["source"] = study.generation * mesh.volume

    prescribed = basis.zeros()
    fixed_by: Dict[str, np.ndarray] = {}
    films: Dict[str, Tuple[Any, c.Convection]] = {}
    for name, cond in study.on.items():
        facets = model.facets[name]
        if isinstance(cond, c.Temperature):
            fixed_by[name] = basis.get_dofs(facets).all()
            prescribed[fixed_by[name]] = cond.value
            continue
        facet_basis = skfem.FacetBasis(model.m, element, facets=facets)
        if isinstance(cond, (c.HeatFlux, c.HeatPower)):
            flux = (
                cond.value
                if isinstance(cond, c.HeatFlux)
                else cond.value / mesh.patch_area(name)
            )
            load += skfem.asm(skfem.LinearForm(lambda v, w, q=flux: q * v), facet_basis)
            flows[name] = flux * mesh.patch_area(name)
        elif isinstance(cond, c.Convection):
            matrix = matrix + skfem.asm(
                skfem.BilinearForm(lambda u, v, w, h=cond.coefficient: h * u * v),
                facet_basis,
            )
            load += skfem.asm(
                skfem.LinearForm(
                    lambda v, w, h=cond.coefficient, t=cond.ambient: h * t * v
                ),
                facet_basis,
            )
            films[name] = (facet_basis, cond)
    fixed = (
        np.unique(np.concatenate(list(fixed_by.values())))
        if fixed_by
        else np.zeros(0, dtype=np.int64)
    )
    solution = skfem.solve(*skfem.condense(matrix, load, x=prescribed, D=fixed))

    residual = matrix @ solution - load
    for name, dofs in fixed_by.items():
        flows[name] = float(residual[dofs].sum())
    for name, (facet_basis, cond) in films.items():
        exchange = skfem.Functional(
            lambda w, h=cond.coefficient, t=cond.ambient: h * (t - w["T"])
        )
        flows[name] = float(
            exchange.assemble(facet_basis, T=facet_basis.interpolate(solution))
        )
    gradient = basis.interpolate(solution).grad
    return ThermalResult(
        mesh=mesh,
        temperature=solution[basis.nodal_dofs[0]].copy(),
        heat_flow=flows,
        flux=(-k * np.asarray(gradient).mean(axis=2)).T,
    )
