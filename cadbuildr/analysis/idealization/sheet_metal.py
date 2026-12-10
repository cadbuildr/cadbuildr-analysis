"""Shell and solid models of a sheet-metal part, built from its features.

A sheet-metal feature states the thickness and the bend radius, so the
mid-surface does not have to be extracted from the solid: it is the feature's
mold line offset by half a thickness. The same construction, offset to several
depths instead of one, gives a brick model of the solid. Both come from one
section (:func:`contour_section`) and share node naming and edge names, so a
study written against the edges runs on either.

Scope: ``SheetMetalContourFlange`` (one open profile swept along the sketch
normal, a bend at every corner), the same section the CAD kernel builds for
that feature. Any other sheet-metal
operation raises :class:`UnsupportedModelError` naming it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Sequence

import numpy as np

from ..core.analysis_model import AnalysisModel
from ..core.elements import ShellElement, SolidElement
from ..core.errors import UnsupportedModelError
from ..core.geometry import Node
from ..core.materials import MaterialModel
from ..interop.foundation_frames import _frame_world_transform
from ..surfaces.dag import DagView
from .context import IdealizationContext

__all__ = ["IdealizedSheet", "contour_section", "idealize_sheet_metal"]

MM_TO_M = 1e-3
Family = Literal["shell", "solid"]
_SUPPORTED = {"SheetMetalContourFlange", "SheetMetalToSolid"}


def contour_section(
    points: Sequence[Sequence[float]],
    radius: float,
    lo: float,
    hi: float,
    offsets: Sequence[float],
    size: float,
) -> np.ndarray:
    """Stations of a contour flange's section, ``(len(offsets), stations, 2)``.

    ``points`` is the mold line. The material spans offsets ``[lo, hi]`` along
    the left normal of the direction of travel; each corner is a bend whose
    inside face has ``radius``. Every offset gets the same stations (straight
    runs and arcs cut into steps of at most ``size`` at mid-thickness), so
    neighbouring offsets form quads."""
    pts = np.asarray(points, dtype=float)
    steps = np.diff(pts, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    dirs = steps / lengths[:, None]
    left = np.column_stack([-dirs[:, 1], dirs[:, 0]])
    turns = np.arctan2(
        dirs[:-1, 0] * dirs[1:, 1] - dirs[:-1, 1] * dirs[1:, 0],
        np.einsum("ij,ij->i", dirs[:-1], dirs[1:]),
    )
    side = np.sign(turns)  # +1: bend centre on the left of travel
    dist = np.where(side > 0, radius + hi, radius - lo)  # centre to mold line
    setback = dist * np.tan(np.abs(turns) / 2)
    before = np.concatenate([[0.0], setback])
    after = np.concatenate([setback, [0.0]])
    if np.any(turns == 0) or np.any(lengths - before - after <= 0):
        raise UnsupportedModelError(
            "contour flange: a run is collinear with the next or too short for its bends"
        )
    w = np.asarray(offsets, dtype=float)[:, None, None]
    mid = (lo + hi) / 2
    runs: List[np.ndarray] = []
    for i, d in enumerate(dirs):
        start = pts[i] + d * before[i]
        s = np.linspace(0, lengths[i] - before[i] - after[i], _cuts(lengths[i], size))
        runs.append(start + s[:, None] * d + w * left[i])
        if i < len(turns):
            centre = start + d * s[-1] + left[i] * side[i] * dist[i]
            arc = abs(turns[i]) * abs(mid - side[i] * dist[i])
            phi = np.linspace(0, turns[i], _cuts(arc, size))[1:-1]
            spoke = np.column_stack(
                [
                    np.cos(phi) * left[i, 0] - np.sin(phi) * left[i, 1],
                    np.sin(phi) * left[i, 0] + np.cos(phi) * left[i, 1],
                ]
            )
            runs.append(centre + (w - side[i] * dist[i]) * spoke)
    return np.concatenate(runs, axis=1)


def _cuts(length: float, size: float) -> int:
    return max(2, math.ceil(length / size) + 1)


@dataclass
class IdealizedSheet:
    """An analysis model of one sheet-metal part and its named edges."""

    model: AnalysisModel
    family: Family
    thickness: float  # m
    edges: Dict[str, List[str]] = field(default_factory=dict)  # edge -> node ids

    def edge(self, name: str) -> List[str]:
        """Node ids of a named edge. On a solid model it is the edge's face:
        the nodes of every layer through the thickness."""
        if name not in self.edges:
            raise KeyError(f"unknown edge '{name}' (known: {', '.join(self.edges)})")
        return self.edges[name]


def idealize_sheet_metal(
    design: Any,
    material: MaterialModel,
    family: Family | None = None,
    *,
    context: IdealizationContext | None = None,
    size: float | None = None,
    layers: int = 2,
) -> IdealizedSheet:
    """Model of a sheet-metal part (a Part or its serialized DAG), in SI units.

    ``family="shell"``: 4-node shells on the mid-surface, thickness from the
    feature. ``family="solid"``: 8-node bricks, ``layers`` through the
    thickness. Left out, the context's policy chooses for ``sheet_metal``
    (shells by default). ``size`` is the element size in mm (default: twice the
    thickness). Supports and loads are the caller's, on :meth:`IdealizedSheet.edge`.
    """
    from ..surfaces.resolve import _as_dag

    family = family or (context or IdealizationContext()).element_family_for(
        "sheet_metal"
    )
    if family not in ("shell", "solid"):
        raise UnsupportedModelError(f"sheet metal has no '{family}' idealisation")
    dag = DagView(_as_dag(design))
    features = [n for n in dag.nodes if dag.type(n).startswith("SheetMetal")]
    feature = next(
        (n for n in features if dag.type(n) == "SheetMetalContourFlange"), None
    )
    other = sorted({dag.type(n) for n in features} - _SUPPORTED)
    if feature is None or other:
        raise UnsupportedModelError(
            "sheet-metal idealisation covers one SheetMetalContourFlange per design; "
            f"found {', '.join(other) or 'no contour flange'}"
        )
    t = float(dag.value(feature, "thickness"))
    direction = str(dag.value(feature, "direction", "POSITIVE")).upper()
    lo = {"NEGATIVE": -t, "SYMMETRIC": -t / 2}.get(direction, 0.0)
    offsets = [lo + t / 2] if family == "shell" else np.linspace(lo, lo + t, layers + 1)
    size = size or 2 * t
    section = contour_section(
        [(dag.value(p, "x"), dag.value(p, "y")) for p in dag.deps(feature, "points")],
        float(dag.value(feature, "default_bend_radius")),
        lo,
        lo + t,
        offsets,
        size,
    )
    extent = float(dag.value(feature, "extent"))
    along = np.linspace(0, extent, _cuts(extent, size))
    plane = dag.dep(dag.dep(feature, "sketch"), "plane")
    to_world = _frame_world_transform(dag.frame(dag.dep(plane, "frame")))

    # ids[k, j, m]: layer through the thickness, station on the section, step
    # along the sweep (the sketch normal).
    k, j, m = np.indices((len(offsets), section.shape[1], len(along)))
    local = np.stack(
        [section[k, j, 0], section[k, j, 1], along[m], np.ones(k.shape)], axis=-1
    )
    xyz = (local @ to_world.T)[..., :3] * MM_TO_M
    ids = np.array([f"{a}.{b}.{c}" for a, b, c in zip(k.flat, j.flat, m.flat)]).reshape(
        k.shape
    )

    model = AnalysisModel()
    model.add_material(material)
    for nid, (x, y, z) in zip(ids.ravel(), xyz.reshape(-1, 3)):
        model.add_node(Node(id=str(nid), x=float(x), y=float(y), z=float(z)))
    # Quad (j, m) of a layer. Travel x sweep points to the right of travel,
    # towards lower offsets, so a brick's bottom face is its upper layer.
    quads = np.stack(
        [ids[:, :-1, :-1], ids[:, 1:, :-1], ids[:, 1:, 1:], ids[:, :-1, 1:]], axis=-1
    )
    if family == "shell":
        model.shell_elements = [
            ShellElement(f"s{i}", tuple(map(str, q)), material.name, t * MM_TO_M)
            for i, q in enumerate(quads[0].reshape(-1, 4))
        ]
    else:
        bricks = np.concatenate([quads[1:], quads[:-1]], axis=-1).reshape(-1, 8)
        model.solid_elements = [
            SolidElement(f"b{i}", tuple(map(str, b)), material.name)
            for i, b in enumerate(bricks)
        ]
    # Names follow the schema's ``FlangeEdge``; ``root`` is the profile start.
    edges = {
        "root": ids[:, 0, :],
        "free": ids[:, -1, :],
        "start_side": ids[:, :, 0],
        "end_side": ids[:, :, -1],
    }
    return IdealizedSheet(
        model=model,
        family=family,
        thickness=t * MM_TO_M,
        edges={name: [str(n) for n in nodes.ravel()] for name, nodes in edges.items()},
    )
