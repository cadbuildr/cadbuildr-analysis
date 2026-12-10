"""Regression suite of the solver benchmark: each solver that
is installed must stay within the case's tolerance of the closed form, on a
design whose conditions are bound to interface names only."""

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("castiron")
pytest.importorskip("gmsh")

sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "solver_benchmark"))

from cases import CASES  # noqa: E402
from mesh import tet_mesh  # noqa: E402

from cadbuildr.analysis.interop import component_materials  # noqa: E402
from cadbuildr.analysis.surfaces import resolve_surfaces  # noqa: E402


def _area(triangles):
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    return 0.5 * np.linalg.norm(cross, axis=1).sum()


@pytest.fixture(scope="module", params=CASES, ids=lambda case: case.name)
def meshed(request):
    case = request.param
    design = case.build()
    report = resolve_surfaces(design).check()
    (material,) = component_materials(design).values()
    return case, report, tet_mesh(report, case.mesh_mm), material


def test_every_boundary_facet_carries_its_patch_name(meshed):
    case, report, tets, _ = meshed
    (body,) = report.bodies.values()
    assert set(tets.facets) == set(body.names) >= set(case.conditions)
    for name in body.names:
        # Flat patches keep their area exactly; the hole is re-meshed on its facets.
        assert _area(tets.points[tets.facets[name]]) == pytest.approx(
            _area(body.patch(name)) * 1e-6, rel=1e-3
        )


@pytest.mark.integration
@pytest.mark.parametrize("solver", ["skfem_solver", "calculix_solver"])
def test_solver_matches_the_closed_form(meshed, solver):
    case, _, tets, material = meshed
    if solver == "skfem_solver":
        pytest.importorskip("skfem")
    elif shutil.which("ccx") is None:
        pytest.skip("CalculiX (ccx) is not installed")
    out = __import__(solver).solve(case, tets, material)
    assert out["value"] == pytest.approx(case.reference, rel=case.tolerance)
    # Equilibrium, which does not refer to the closed form.
    assert out["balance"] == pytest.approx(1.0, abs=5e-3)
