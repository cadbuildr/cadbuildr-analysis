import importlib.util

import pytest

from cadbuildr.analysis.backends.gmsh_adapter import GmshAdapter
from cadbuildr.analysis.core.analysis_model import AnalysisModel
from cadbuildr.analysis.core.elements import BeamElement, ShellElement
from cadbuildr.analysis.core.geometry import Node
from cadbuildr.analysis.core.materials import MaterialModel
from cadbuildr.analysis.core.sections import SectionModel


@pytest.mark.skipif(
    importlib.util.find_spec("gmsh") is None,
    reason="gmsh optional dependency is not installed",
)
def test_gmsh_adapter_roundtrip_summary() -> None:
    model = AnalysisModel()
    model.add_node(Node(id="n1", x=0.0, y=0.0, z=0.0))
    model.add_node(Node(id="n2", x=2.0, y=0.0, z=0.0))
    model.add_node(Node(id="n3", x=2.0, y=2.0, z=0.0))
    model.add_node(Node(id="n4", x=0.0, y=2.0, z=0.0))
    model.add_material(MaterialModel(name="steel", young_modulus=200e9, density=7850.0))
    model.add_section(
        SectionModel(name="w_test", area=0.01, iy=1.0e-5, iz=1.0e-5, j=1.0e-6)
    )
    model.beam_elements.append(
        BeamElement(
            id="b1",
            start_node_id="n1",
            end_node_id="n2",
            material="steel",
            section="w_test",
        )
    )
    model.shell_elements.append(
        ShellElement(
            id="s1", node_ids=("n1", "n2", "n3", "n4"), material="steel", thickness=0.02
        )
    )

    summary = GmshAdapter().export_summary(model)

    assert summary["nodes"] == 4
    assert summary["beam_elements"] == 1
    assert summary["shell_elements"] == 1
