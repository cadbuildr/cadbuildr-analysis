"""scikit-fem (BSD-3) on the tetrahedra of a case: quadratic elements, direct solve."""

from __future__ import annotations

import numpy as np

from cadbuildr.analysis.studies import (
    Convection,
    Fixed,
    Force,
    StructuralStudy,
    Temperature,
)

NAME, LICENCE = "scikit-fem", "BSD-3-Clause"


def version() -> str:
    import skfem

    return skfem.__version__


def solve(case, tets, material) -> dict:
    """Solve ``case`` on ``tets`` (a :class:`TetMesh`) of ``material``. Returns the case's
    quantity as ``value``, the problem size, and ``balance``: reaction over
    applied load, or heat in over heat convected away (1 when the solution is
    in equilibrium; it does not use the reference)."""
    from skfem import (
        Basis,
        BilinearForm,
        ElementTetP1,
        ElementTetP2,
        ElementVector,
        FacetBasis,
        Functional,
        LinearForm,
        MeshTet,
        asm,
        condense,
        solve as linear_solve,
    )
    from skfem.helpers import dot, sym_grad
    from skfem.models.elasticity import (
        lame_parameters,
        linear_elasticity,
        linear_stress,
    )
    from skfem.models.poisson import laplace

    _ONE = Functional(lambda w: 1.0 + 0 * w.x[0])  # area of a patch
    mesh = MeshTet(tets.points.T, tets.tets.T)
    facet_of = {tuple(f): i for i, f in enumerate(np.sort(mesh.facets, axis=0).T)}
    on = {
        patch: np.array([facet_of[tuple(sorted(f))] for f in facets], dtype=np.int64)
        for patch, facets in tets.facets.items()
    }
    vector = isinstance(case.study, StructuralStudy)
    element = ElementVector(ElementTetP2()) if vector else ElementTetP2()
    basis = Basis(mesh, element)
    area = {
        p: _ONE.assemble(FacetBasis(mesh, ElementTetP2(), facets=f))
        for p, f in on.items()
    }

    if vector:
        lam, mu = lame_parameters(
            material.require("young_modulus"), material.require("poisson_ratio")
        )
        matrix = asm(linear_elasticity(lam, mu), basis)
    else:
        matrix = material.require("thermal_conductivity") * asm(laplace, basis)
    rhs = basis.zeros()
    x = basis.zeros()
    held = []
    for patch, cond in case.conditions.items():
        if isinstance(cond, (Fixed, Temperature)):
            dofs = basis.get_dofs(on[patch]).all()
            held.append(dofs)
            x[dofs] = cond.value if isinstance(cond, Temperature) else 0.0
            continue
        side = FacetBasis(mesh, element, facets=on[patch])
        if isinstance(cond, Force):
            traction = np.array(cond.vector)[:, None, None] / area[patch]
            traction = traction * np.ones((3, *side.dx.shape))
            rhs += asm(LinearForm(lambda v, w: dot(w["t"], v)), side, t=traction)
        elif isinstance(cond, Convection):
            matrix = matrix + cond.coefficient * asm(
                BilinearForm(lambda u, v, w: u * v), side
            )
            rhs += (
                cond.coefficient * cond.ambient * asm(LinearForm(lambda v, w: v), side)
            )
        else:
            raise NotImplementedError(f"{NAME}: no handling of {type(cond).__name__}")
    held = np.concatenate(held)
    x = linear_solve(*condense(matrix, rhs, x=x, D=held))
    reaction = matrix @ x - rhs  # nodal forces (N) or heat flows (W) at held dofs
    out = {"dofs": int(basis.N), "cells": int(mesh.t.shape[1])}

    kind = case.quantity[0]
    if vector:
        applied = sum(
            np.array(c.vector) for c in case.conditions.values() if isinstance(c, Force)
        )
        axis = int(np.argmax(np.abs(applied)))
        along = np.concatenate([basis.nodal_dofs[axis], basis.edge_dofs[axis]])
        out["balance"] = float(
            -reaction[np.intersect1d(along, held)].sum() / applied[axis]
        )
        if kind == "displacement":
            patch, i = case.quantity[1:]
            side = FacetBasis(mesh, element, facets=on[patch])
            moved = Functional(lambda w: w["u"][i]).assemble(
                side, u=side.interpolate(x)
            )
            out["value"] = float(moved / area[patch])
        elif kind == "von_mises_max":
            # Stress at the quadrature points of the cells, projected to the nodes.
            s = linear_stress(lam, mu)(sym_grad(basis.interpolate(x)))
            mises = np.sqrt(
                0.5
                * (
                    (s[0, 0] - s[1, 1]) ** 2
                    + (s[1, 1] - s[2, 2]) ** 2
                    + (s[2, 2] - s[0, 0]) ** 2
                )
                + 3 * (s[0, 1] ** 2 + s[1, 2] ** 2 + s[0, 2] ** 2)
            )
            out["value"] = float(
                basis.with_element(ElementTetP1()).project(mises).max()
            )
        else:
            raise NotImplementedError(f"{NAME}: quantity {kind}")
    else:
        if kind != "heat_flow":
            raise NotImplementedError(f"{NAME}: quantity {kind}")
        out["value"] = float(reaction[basis.get_dofs(on[case.quantity[1]]).all()].sum())
        lost = 0.0
        for p, c in case.conditions.items():
            if isinstance(c, Convection):
                side = FacetBasis(mesh, element, facets=on[p])
                excess = Functional(lambda w: w["u"] - c.ambient)
                lost += c.coefficient * excess.assemble(side, u=side.interpolate(x))
        out["balance"] = float(reaction[held].sum() / lost)
    return out
