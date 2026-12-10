from __future__ import annotations

import numpy as np
import pytest

from cadbuildr.analysis.backends import solve_static
from cadbuildr.analysis.core import MaterialModel, SectionModel
from cadbuildr.analysis.core.analysis_model import AnalysisModel
from cadbuildr.analysis.core.conditions import SupportCondition
from cadbuildr.analysis.core.elements import BeamElement
from cadbuildr.analysis.core.geometry import Node
from cadbuildr.analysis.core.loads import LoadCase, NodalLoad


def _build_cantilever(load_n: float, length: float, n_segments: int) -> AnalysisModel:
    model = AnalysisModel()
    x_nodes = np.linspace(0.0, length, n_segments + 1)
    for i, x in enumerate(x_nodes):
        model.add_node(Node(id=f"n{i}", x=float(x), y=0.0, z=0.0))

    model.add_material(MaterialModel(name="steel", young_modulus=200e9, density=7850.0))
    model.add_section(
        SectionModel(
            name="h_beam_equivalent",
            area=0.0075,
            iy=8.0e-5,
            iz=6.0e-6,
            j=2.5e-6,
        )
    )

    for i in range(n_segments):
        model.beam_elements.append(
            BeamElement(
                id=f"e{i}",
                start_node_id=f"n{i}",
                end_node_id=f"n{i+1}",
                material="steel",
                section="h_beam_equivalent",
            )
        )

    model.supports.append(SupportCondition(node_id="n0"))
    model.add_load_case(
        LoadCase(
            name="tip_load",
            nodal_loads=[NodalLoad(node_id=f"n{n_segments}", fz=-load_n)],
        )
    )
    return model


@pytest.mark.integration
def test_hbeam_tip_deflection_matches_euler_bernoulli_cantilever() -> None:
    length = 2.5
    young_modulus = 200e9
    inertia_iy = 8.0e-5
    loads = [5000.0, 20000.0, 80000.0, 320000.0, 640000.0]

    for load_n in loads:
        model = _build_cantilever(load_n=load_n, length=length, n_segments=28)
        result = solve_static(model, "tip_load")

        fem_tip_abs = abs(result.displacements_by_node["n28"][2])
        theory_tip_abs = load_n * (length**3) / (3.0 * young_modulus * inertia_iy)
        rel_err = abs(fem_tip_abs - theory_tip_abs) / max(theory_tip_abs, 1e-20)

        assert rel_err < 1e-3, (
            f"Load {load_n:.1f} N: FEM tip {fem_tip_abs:.6e} m vs "
            f"theory {theory_tip_abs:.6e} m (rel_err={rel_err:.3e})"
        )
