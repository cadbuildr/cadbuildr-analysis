from cadbuildr.analysis.core.analysis_model import AnalysisModel
from cadbuildr.analysis.core.geometry import Node
from cadbuildr.analysis.idealization.compiler import compile_components
from cadbuildr.analysis.idealization.context import (
    IdealizationContext,
    IdealizationPolicies,
)


class _DummyComponent:
    def __init__(self, component_kind: str) -> None:
        self.component_kind = component_kind

    def to_analysis_model(
        self, model: AnalysisModel, context: IdealizationContext
    ) -> None:
        model.add_node(Node(id=f"{self.component_kind}_n1", x=0.0, y=0.0, z=0.0))
        model.add_node(Node(id=f"{self.component_kind}_n2", x=1.0, y=0.0, z=0.0))
        context.element_family_for(self.component_kind)
        context.connector_type_for(self.component_kind)
        context.diaphragm_representation()


def test_compile_components_with_default_policies() -> None:
    model = compile_components(
        [_DummyComponent("plate")], context=IdealizationContext(level="standard")
    )
    assert len(model.nodes) == 2


def test_compile_components_with_custom_policies() -> None:
    policies = IdealizationPolicies(
        beam_shell=lambda _: "beam",
        connector=lambda _kind, _level: "spring",
        diaphragm=lambda _level: "rigid_diaphragm",
    )
    model = compile_components(
        [_DummyComponent("sheathing")],
        context=IdealizationContext(level="detailed", policies=policies),
    )
    assert len(model.nodes) == 2
