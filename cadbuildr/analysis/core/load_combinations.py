from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .loads import ElementLoad, LoadCase, NodalLoad

if TYPE_CHECKING:  # pragma: no cover
    from .analysis_model import AnalysisModel


@dataclass(frozen=True)
class CombinationTerm:
    load_case: str
    factor: float


@dataclass
class LoadCombination:
    name: str
    terms: list[CombinationTerm] = field(default_factory=list)

    def to_load_case(self, model: "AnalysisModel") -> LoadCase:
        """The factored sum of the terms' nodal loads (linear superposition)."""
        from .errors import UnknownLoadCaseError

        combined: dict[str, list[float]] = {}
        on_elements: dict[str, list[float]] = {}
        for term in self.terms:
            case = model.load_cases.get(term.load_case)
            if case is None:
                raise UnknownLoadCaseError(
                    f"combination '{self.name}' uses unknown load case '{term.load_case}'"
                )
            for load in case.nodal_loads:
                acc = combined.setdefault(load.node_id, [0.0, 0.0, 0.0])
                acc[0] += term.factor * load.fx
                acc[1] += term.factor * load.fy
                acc[2] += term.factor * load.fz
            for eload in case.element_loads:
                acc = on_elements.setdefault(eload.element_id, [0.0, 0.0, 0.0])
                acc[0] += term.factor * eload.wx
                acc[1] += term.factor * eload.wy
                acc[2] += term.factor * eload.wz
        return LoadCase(
            name=self.name,
            nodal_loads=[
                NodalLoad(node_id=n, fx=f[0], fy=f[1], fz=f[2])
                for n, f in combined.items()
            ],
            element_loads=[
                ElementLoad(element_id=e, wx=f[0], wy=f[1], wz=f[2])
                for e, f in on_elements.items()
            ],
        )

    def describe(self) -> str:
        """``1.35 G + 1.5 Q`` style text for reports."""
        return " + ".join(f"{t.factor:g} {t.load_case}" for t in self.terms)
