from cadbuildr.analysis.core.analysis_model import AnalysisModel
from cadbuildr.analysis.core.geometry import Node
from cadbuildr.analysis.core.loads import LoadCase, NodalLoad


def test_analysis_model_adds_nodes_and_load_cases() -> None:
    model = AnalysisModel()
    model.add_node(Node(id="n1", x=0.0, y=0.0, z=0.0))
    model.add_load_case(
        LoadCase(name="gravity", nodal_loads=[NodalLoad(node_id="n1", fz=-10.0)])
    )

    assert "n1" in model.nodes
    assert "gravity" in model.load_cases
