import pytest

from cadbuildr.analysis.backends import solve_static
from cadbuildr.analysis.core.analysis_model import AnalysisModel
from cadbuildr.analysis.core.elements import BeamElement
from cadbuildr.analysis.core.conditions import SupportCondition
from cadbuildr.analysis.core.geometry import Node
from cadbuildr.analysis.core.loads import LoadCase, NodalLoad
from cadbuildr.analysis.core.materials import MaterialModel
from cadbuildr.analysis.core.sections import SectionModel


@pytest.mark.integration
def test_opensees_static_solver_smoke() -> None:
    model = AnalysisModel()
    model.add_node(Node(id="n1", x=0.0, y=0.0, z=0.0))
    model.add_node(Node(id="n2", x=1.0, y=0.0, z=0.0))
    model.add_material(MaterialModel(name="steel", young_modulus=200e9, density=7850.0))
    model.add_section(SectionModel(name="demo", area=1e-3, iy=1e-6, iz=1e-6, j=1e-6))
    model.beam_elements.append(
        BeamElement(
            id="e1",
            start_node_id="n1",
            end_node_id="n2",
            material="steel",
            section="demo",
        )
    )
    model.supports.append(SupportCondition(node_id="n1"))
    model.add_load_case(
        LoadCase(name="gravity", nodal_loads=[NodalLoad(node_id="n2", fz=-100.0)])
    )

    result = solve_static(model, "gravity")

    assert "n2" in result.displacements_by_node
    assert result.displacements_by_node["n2"][2] < 0.0
