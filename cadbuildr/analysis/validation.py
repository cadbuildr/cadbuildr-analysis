"""Non-self-referential checks on a solved model (analysis-modeling guideline).

:func:`check_equilibrium` compares the support reactions the solver reports
with the loads that were applied — an independent sum, not the solver's own
residual — and raises :class:`EquilibriumError` when they disagree.
"""

from __future__ import annotations

from dataclasses import dataclass

from .core.analysis_model import AnalysisModel
from .core.errors import EquilibriumError, UnknownLoadCaseError
from .core.results import StaticResult


@dataclass(frozen=True)
class EquilibriumReport:
    applied: tuple[float, float, float]
    reactions: tuple[float, float, float]
    residual: tuple[float, float, float]
    relative_error: float

    def describe(self) -> str:
        a, r = self.applied, self.reactions
        return (
            f"ΣF applied = ({a[0]:.4g}, {a[1]:.4g}, {a[2]:.4g}) N, "
            f"ΣR = ({r[0]:.4g}, {r[1]:.4g}, {r[2]:.4g}) N, "
            f"relative error {self.relative_error:.2e}"
        )


def _applied(model: AnalysisModel, name: str) -> tuple[float, float, float]:
    if name in model.load_cases:
        case = model.load_cases[name]
    elif name in model.load_combinations:
        case = model.load_combinations[name].to_load_case(model)
    else:
        raise UnknownLoadCaseError(f"Unknown load case '{name}'")
    fx = sum(load.fx for load in case.nodal_loads)
    fy = sum(load.fy for load in case.nodal_loads)
    fz = sum(load.fz for load in case.nodal_loads)
    if case.element_loads:
        beams = {b.id: b for b in model.beam_elements}
        for eload in case.element_loads:
            beam = beams.get(eload.element_id)
            if beam is None:
                raise UnknownLoadCaseError(
                    f"load case '{name}' loads unknown beam '{eload.element_id}'"
                )
            a, b = model.nodes[beam.start_node_id], model.nodes[beam.end_node_id]
            length = ((b.x - a.x) ** 2 + (b.y - a.y) ** 2 + (b.z - a.z) ** 2) ** 0.5
            fx += eload.wx * length
            fy += eload.wy * length
            fz += eload.wz * length
    return fx, fy, fz


def check_equilibrium(
    model: AnalysisModel,
    result: StaticResult,
    load_case: str | None = None,
    *,
    rtol: float = 1e-6,
) -> EquilibriumReport:
    """Global force balance ``ΣF + ΣR = 0``; raises :class:`EquilibriumError`
    when ``|residual| > rtol · max(|ΣF|, 1 N)``."""
    name = load_case or result.load_case
    if name is None:
        raise UnknownLoadCaseError(
            "check_equilibrium: pass load_case (result has none)"
        )
    applied = _applied(model, name)
    reactions = tuple(
        sum(r[i] for r in result.reactions_by_node.values()) for i in range(3)
    )
    residual = tuple(applied[i] + reactions[i] for i in range(3))
    scale = max(sum(a * a for a in applied) ** 0.5, 1.0)
    rel = (sum(x * x for x in residual) ** 0.5) / scale
    report = EquilibriumReport(applied, reactions, residual, rel)  # type: ignore[arg-type]
    if rel > rtol:
        raise EquilibriumError(
            f"load case '{name}' is not in equilibrium: {report.describe()}"
        )
    return report
