from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..core.analysis_model import AnalysisModel
from .context import IdealizationContext


@runtime_checkable
class StructuralComponent(Protocol):
    def to_analysis_model(
        self, model: AnalysisModel, context: IdealizationContext
    ) -> None:
        ...


def compile_components(
    components: list[StructuralComponent],
    context: IdealizationContext | None = None,
) -> AnalysisModel:
    model = AnalysisModel()
    compilation_context = context or IdealizationContext()
    for component in components:
        if not isinstance(component, StructuralComponent):
            raise TypeError(
                f"Component {component!r} does not implement to_analysis_model(model, context)"
            )
        component.to_analysis_model(model, compilation_context)
    return model
