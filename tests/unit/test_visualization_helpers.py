from cadbuildr.analysis.core.analysis_model import AnalysisModel
from cadbuildr.analysis.core.geometry import Node
from cadbuildr.analysis.core.results import StaticResult
from cadbuildr.analysis.visualization.deformation import (
    build_deformed_node_map,
    displacement_magnitudes,
)


def test_deformed_node_map_and_magnitudes() -> None:
    model = AnalysisModel()
    model.add_node(Node(id="n1", x=0.0, y=0.0, z=0.0))
    model.add_node(Node(id="n2", x=1.0, y=0.0, z=0.0))

    result = StaticResult(displacements_by_node={"n2": (0.01, 0.0, -0.02)})
    deformed = build_deformed_node_map(model, result, scale=10.0)
    mags = displacement_magnitudes(result)

    assert deformed["n1"] == (0.0, 0.0, 0.0)
    assert deformed["n2"] == (1.1, 0.0, -0.2)
    assert mags["n2"] > 0.0
