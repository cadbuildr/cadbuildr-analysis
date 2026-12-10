"""The CAD member contract: how a structural Part is placed and idealized.

A *member part* (a steel section, a timber stud, a glulam beam…) follows one
convention, so placement and idealization never need per-shape code:

- part-local frame, millimetres: the member runs along **+Z** from the local
  origin; the section's **depth** ("up") is **+Y**, its width **+X**;
- an identity anchor ``start`` at the local origin (what :func:`ground_member`
  grounds), plus ``end_a`` / ``end_b`` end-face anchors for mating;
- a ``structural_member()`` method returning a :class:`StructuralMember`
  (section, material and the *system line* — the analytical centre line,
  which may run past the cut piece, e.g. to a column centre line).

:func:`idealize_members` then walks a Foundation assembly (the DAG is the
source of truth for geometry), reads every member's world pose, and builds an
SI :class:`AnalysisModel` with beams on the system lines, connected by
:func:`~cadbuildr.analysis.idealization.connectivity.connect`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from ..core.analysis_model import AnalysisModel
from ..core.elements import BeamElement
from ..core.geometry import Node
from ..core.materials import MaterialModel
from ..core.section_properties import SectionProperties
from ..idealization.connectivity import connect
from .foundation_frames import _frame_world_transform

Vec3 = tuple[float, float, float]
MM_TO_M = 1e-3


@dataclass(frozen=True)
class StructuralMember:
    """What a member part declares for idealization (part-local, mm)."""

    section: SectionProperties
    material: MaterialModel
    end: Vec3
    start: Vec3 = (0.0, 0.0, 0.0)
    depth_axis: Vec3 = (0.0, 1.0, 0.0)
    kind: str = "member"  # beam / column / brace / stud / joist… (reports, policies)
    release_start: bool = False  # pinned (simple) connection at the system-line start
    release_end: bool = False


def _unit(v: Sequence[float], label: str) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        raise ValueError(f"{label} has zero length")
    return a / n


def member_basis(
    start: Sequence[float],
    end: Sequence[float],
    depth: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """3x3 rotation whose columns are the member's local X (width), Y (depth)
    and Z (axis) in world coordinates. ``depth`` is projected off the axis;
    when it is parallel to the member (a column with ``depth=+Z``) world +X
    is used instead."""
    z = _unit(np.subtract(end, start), "member axis")
    y = np.asarray(depth, dtype=float) - np.dot(depth, z) * z
    if np.linalg.norm(y) < 1e-9:
        fallback = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(fallback, z)) > 1 - 1e-9:
            fallback = np.array([0.0, 1.0, 0.0])
        y = fallback - np.dot(fallback, z) * z
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def rot_deg_of(rotation: np.ndarray) -> tuple[float, float, float]:
    """``(rx, ry, rz)`` degrees for :meth:`Assembly.ground` (``R = Rz·Ry·Rx``)."""
    r = rotation
    sy = -float(r[2, 0])
    sy = max(-1.0, min(1.0, sy))
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1e-9:
        rx = math.atan2(float(r[2, 1]), float(r[2, 2]))
        rz = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:  # gimbal lock: put everything in rz
        rx = 0.0
        rz = math.atan2(-float(r[0, 1]), float(r[1, 1]))
    return (math.degrees(rx), math.degrees(ry), math.degrees(rz))


def ground_member(
    assembly: Any,
    part: Any,
    start: Sequence[float],
    end: Sequence[float],
    depth: Sequence[float] = (0.0, 0.0, 1.0),
    anchor: str = "start",
) -> Any:
    """Fix a member part in ``assembly`` so it runs ``start -> end`` (mm,
    assembly frame) with its section depth towards ``depth``. Uses the part's
    identity anchor ``anchor`` and :meth:`Assembly.ground` — no transforms.
    The part's own length is not checked against ``end``; ``end`` only
    orients it."""
    rotation = member_basis(start, end, depth)
    assembly.ground(
        part.anchor(anchor),
        at=[float(c) for c in start],
        rot_deg=list(rot_deg_of(rotation)),
    )
    return part


@dataclass
class IdealizedAssembly:
    """An analysis model plus which CAD member each beam came from."""

    model: AnalysisModel
    members: dict[str, Any] = field(default_factory=dict)  # member id -> source Part
    kinds: dict[str, str] = field(
        default_factory=dict
    )  # member id -> StructuralMember.kind


def _walk(node: Any, path: str, out: list) -> None:
    from cadbuildr.foundation.gen.models import AssemblyRoot, PartRoot

    if isinstance(node, PartRoot):
        out.append((path, node))
        return
    if isinstance(node, AssemblyRoot):
        for i, child in enumerate(node.components):
            _walk(child, f"{path}.{i}" if path else str(i), out)


def idealize_members(
    assembly: Any,
    *,
    tol_mm: float = 0.5,
    connect_members: bool = True,
) -> IdealizedAssembly:
    """Beam model of every member part in a Foundation assembly.

    Each part whose source object has ``structural_member()`` becomes one
    beam on its system line (world pose read from the DAG). Other parts
    (plates, fasteners…) are ignored. Member ids are the part names, made
    unique with ``#k``. Supports and loads are the caller's job.
    """
    from cadbuildr.foundation.compute_functions import _convert_component_to_root

    root = _convert_component_to_root(assembly)
    parts: list = []
    _walk(root, "", parts)
    model = AnalysisModel()
    out = IdealizedAssembly(model=model)
    used: dict[str, int] = {}
    for path, part_root in parts:
        source = getattr(part_root, "_source_component", None)
        declare = getattr(source, "structural_member", None)
        if declare is None:
            continue
        spec: StructuralMember = declare()
        tf = _frame_world_transform(part_root.frame)
        rot = tf[:3, :3]

        def world(p: Sequence[float]) -> tuple[float, float, float]:
            w = tf @ np.array([p[0], p[1], p[2], 1.0])
            return (float(w[0]) * MM_TO_M, float(w[1]) * MM_TO_M, float(w[2]) * MM_TO_M)

        base = part_root.name.value or "member"
        k = used.get(base, 0)
        used[base] = k + 1
        mid = base if k == 0 else f"{base}#{k}"
        s, e = world(spec.start), world(spec.end)
        model.add_node(Node(id=f"{mid}:s", x=s[0], y=s[1], z=s[2]))
        model.add_node(Node(id=f"{mid}:e", x=e[0], y=e[1], z=e[2]))
        if spec.material.name not in model.materials:
            model.add_material(spec.material)
        if spec.section.name not in model.sections:
            model.add_section(spec.section.to_section_model())
        depth = rot @ np.asarray(spec.depth_axis, dtype=float)
        model.beam_elements.append(
            BeamElement(
                id=mid,
                start_node_id=f"{mid}:s",
                end_node_id=f"{mid}:e",
                material=spec.material.name,
                section=spec.section.name,
                orientation=(float(depth[0]), float(depth[1]), float(depth[2])),
                release_start=spec.release_start,
                release_end=spec.release_end,
            )
        )
        out.members[mid] = source
        out.kinds[mid] = spec.kind
    if not model.beam_elements:
        raise ValueError(
            "idealize_members: no member parts found (parts need a structural_member() method)"
        )
    if connect_members:
        connect(model, tol=tol_mm * MM_TO_M)
    return out


def nodes_at(
    model: AnalysisModel, *, z: Optional[float] = None, tol: float = 1e-6
) -> list[str]:
    """Node ids at elevation ``z`` (model units) — e.g. column bases for supports."""
    return [nid for nid, n in model.nodes.items() if z is None or abs(n.z - z) <= tol]
