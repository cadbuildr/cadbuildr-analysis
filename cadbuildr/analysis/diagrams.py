"""Internal force diagrams (N, V, M) sampled along members.

Exact for the load types the backend applies: from each element's start
end forces (``StaticResult.element_forces_by_id``) and its uniform element
loads, statics of the free body ``[0, x]`` give the internal forces at any
section — no extra mesh needed.

Sign convention (local axes, as :func:`beam_local_axes`): the values are
the forces / moments the part of the member *beyond* the section applies on
the part *before* it — the backend's end-J convention, so at ``x = L`` they
equal the element's end-J forces and the diagram is continuous across the
pieces of a member. Use :func:`extremes` for design magnitudes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .backends.opensees_static import beam_local_axes
from .core.analysis_model import AnalysisModel
from .core.errors import UnknownLoadCaseError
from .core.results import StaticResult
from .idealization.connectivity import elements_of


@dataclass(frozen=True)
class DiagramPoint:
    x: float  # m along the member from its first node
    n: float  # N, axial
    vy: float
    vz: float
    t: float
    my: float  # N·m about local y (strong axis by the iy convention)
    mz: float


def _dot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _local_loads(
    model: AnalysisModel, load_case: str
) -> dict[str, tuple[float, float, float]]:
    if load_case in model.load_cases:
        case = model.load_cases[load_case]
    elif load_case in model.load_combinations:
        case = model.load_combinations[load_case].to_load_case(model)
    else:
        raise UnknownLoadCaseError(f"Unknown load case '{load_case}'")
    beams = {b.id: b for b in model.beam_elements}
    out: dict[str, list[float]] = {}
    for el in case.element_loads:
        lx, ly, lz = beam_local_axes(model, beams[el.element_id])
        w = (el.wx, el.wy, el.wz)
        acc = out.setdefault(el.element_id, [0.0, 0.0, 0.0])
        acc[0] += _dot(w, lx)
        acc[1] += _dot(w, ly)
        acc[2] += _dot(w, lz)
    return {k: (v[0], v[1], v[2]) for k, v in out.items()}


def element_diagram(
    model: AnalysisModel,
    result: StaticResult,
    element_id: str,
    points: int = 11,
    *,
    x0: float = 0.0,
    load_case: str | None = None,
) -> list[DiagramPoint]:
    """``points`` evenly spaced sections of one beam element."""
    if points < 2:
        raise ValueError("element_diagram: points must be >= 2")
    name = load_case or result.load_case
    if name is None:
        raise UnknownLoadCaseError("element_diagram: pass load_case (result has none)")
    beam = next((b for b in model.beam_elements if b.id == element_id), None)
    if beam is None:
        raise KeyError(f"element_diagram: unknown beam element '{element_id}'")
    f = result.element_forces_by_id[element_id]
    wx, wy, wz = _local_loads(model, name).get(element_id, (0.0, 0.0, 0.0))
    a, b = model.nodes[beam.start_node_id], model.nodes[beam.end_node_id]
    length = math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))
    n_i, vy_i, vz_i, t_i, my_i, mz_i = f[:6]
    out = []
    for k in range(points):
        x = length * k / (points - 1)
        # Free body [0, x]: F(x) = -(F_I + w x); M(x) = -(M_I + (-x e1) × F_I + (-x/2 e1) × w x)
        n = -(n_i + wx * x)
        vy = -(vy_i + wy * x)
        vz = -(vz_i + wz * x)
        t = -t_i
        my = -(my_i + x * vz_i + x * x / 2 * wz)
        mz = -(mz_i - x * vy_i - x * x / 2 * wy)
        out.append(DiagramPoint(x0 + x, n, vy, vz, t, my, mz))
    return out


def member_diagram(
    model: AnalysisModel,
    result: StaticResult,
    member_id: str,
    points_per_element: int = 11,
    *,
    load_case: str | None = None,
) -> list[DiagramPoint]:
    """Diagram over every element a member became (in chain order)."""
    ids = elements_of(model, member_id)
    if not ids:
        raise KeyError(f"member_diagram: no beam elements for member '{member_id}'")
    out: list[DiagramPoint] = []
    x0 = 0.0
    beams = {b.id: b for b in model.beam_elements}
    for eid in ids:
        pts = element_diagram(
            model, result, eid, points_per_element, x0=x0, load_case=load_case
        )
        out.extend(pts if not out else pts[1:])
        b = beams[eid]
        na, nb = model.nodes[b.start_node_id], model.nodes[b.end_node_id]
        x0 += math.dist((na.x, na.y, na.z), (nb.x, nb.y, nb.z))
    return out


def extremes(diagram: list[DiagramPoint]) -> dict[str, float]:
    """Largest absolute value of each component over a diagram."""
    return {
        c: max(abs(getattr(p, c)) for p in diagram)
        for c in ("n", "vy", "vz", "t", "my", "mz")
    }
