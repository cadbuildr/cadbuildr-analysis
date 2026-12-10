"""Idealize a ``cadbuildr.frames`` weldment into a beam model.

``cadbuildr.frames`` solves a frame's layout (skeleton segments = profile
centre lines, profiles, member bases) before it builds any geometry; that
layout is exactly the analytical model a beam solver needs. This module
reads it by duck typing — analysis does not depend on frames:

- ``frame.layout.members[i]``: ``segment`` (``Line3D`` with ``start``/``end``,
  or ``Arc3D`` with ``center``/``normal``/``sweep``/``start``), ``profile`` and
  ``basis`` (member x, profile u, profile v = "up"), all in millimetres;
- profiles are recognised by their fields (``wall``, ``web``/``flange``,
  ``diameter``, ``thickness``…) and turned into
  :class:`~cadbuildr.analysis.core.section_properties.SectionProperties`.

An unrecognised profile raises; arcs are split into ``arc_segments`` chords.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import numpy as np

from ..core.analysis_model import AnalysisModel
from ..core.elements import BeamElement
from ..core.errors import UnsupportedModelError
from ..core.geometry import Node
from ..core.materials import MaterialModel
from ..core.section_properties import (
    SectionProperties,
    circular_section,
    i_section,
    polygon_section,
    rect_hollow_section,
    rectangular_section,
)
from ..idealization.connectivity import connect

MM_TO_M = 1e-3


def section_of_profile(profile: Any) -> SectionProperties:
    """Section properties (mm) of a frames profile, by its fields."""
    name = str(getattr(profile, "designation", type(profile).__name__))
    has = lambda *a: all(hasattr(profile, x) for x in a)  # noqa: E731
    if has("diameter", "wall"):
        return circular_section(profile.diameter, profile.wall, name=name)
    if has("diameter"):
        return circular_section(profile.diameter, name=name)
    if has("width", "height", "wall"):
        return rect_hollow_section(
            profile.width, profile.height, profile.wall, name=name
        )
    if has("width", "height", "web", "flange") and type(profile).__name__ == "IBeam":
        return i_section(
            profile.height, profile.width, profile.web, profile.flange, name=name
        )
    if has("width", "height", "web", "flange"):  # channel: thin-walled open torsion
        j = (
            2 * (profile.width - profile.web) * profile.flange**3
            + profile.height * profile.web**3
        ) / 3
        return polygon_section(profile.outer_points(), name=name, j=j)
    if has("width", "height", "thickness"):  # angle
        t = profile.thickness
        return polygon_section(
            profile.outer_points(),
            name=name,
            j=(profile.width + profile.height - t) * t**3 / 3,
        )
    if has("width", "height"):
        return rectangular_section(profile.width, profile.height, name=name)
    raise UnsupportedModelError(
        f"no section properties for profile {name!r} ({type(profile).__name__}); "
        "pass section_for= to idealize_frame"
    )


def _arc_points(seg: Any, n: int) -> list[np.ndarray]:
    c = np.asarray(seg.center, dtype=float)
    k = np.asarray(seg.normal, dtype=float)
    k = k / np.linalg.norm(k)
    r0 = np.asarray(seg.start, dtype=float) - c
    pts = []
    for i in range(n + 1):
        a = seg.sweep * i / n
        # Rodrigues rotation of r0 about k by a
        r = (
            r0 * math.cos(a)
            + np.cross(k, r0) * math.sin(a)
            + k * np.dot(k, r0) * (1 - math.cos(a))
        )
        pts.append(c + r)
    return pts


def idealize_frame(
    frame: Any,
    material: MaterialModel,
    *,
    section_for: Optional[Callable[[Any], SectionProperties]] = None,
    arc_segments: int = 8,
    tol_mm: float = 1e-3,
) -> AnalysisModel:
    """SI beam model of a ``cadbuildr.frames.Frame`` (or its ``FrameLayout``).

    One beam per straight member (``arc_segments`` chords per bent one) on
    the skeleton line, oriented by the member's profile "up" (``basis[2]``);
    members meeting at a node or landing on another member's span are
    connected. Supports and loads are added by the caller.
    """
    layout = getattr(frame, "layout", frame)
    members = getattr(layout, "members", None)
    if not members:
        raise UnsupportedModelError(
            "idealize_frame: expected a Frame or FrameLayout with members"
        )
    model = AnalysisModel()
    model.add_material(material)
    get_section = section_for or section_of_profile
    for m in members:
        sec = get_section(m.profile)
        if sec.name not in model.sections:
            model.add_section(sec.to_section_model())
        seg = m.segment
        if hasattr(seg, "sweep"):
            pts = _arc_points(seg, arc_segments)
        else:
            pts = [np.asarray(seg.start, dtype=float), np.asarray(seg.end, dtype=float)]
        up = tuple(float(c) for c in m.basis[2])
        name = getattr(m, "name", f"member_{m.index + 1}")
        ids = []
        for i, p in enumerate(pts):
            nid = f"{name}:{i}"
            model.add_node(
                Node(
                    id=nid,
                    x=float(p[0]) * MM_TO_M,
                    y=float(p[1]) * MM_TO_M,
                    z=float(p[2]) * MM_TO_M,
                )
            )
            ids.append(nid)
        for i in range(len(ids) - 1):
            eid = name if len(ids) == 2 else f"{name}__{i}"
            model.beam_elements.append(
                BeamElement(
                    id=eid,
                    start_node_id=ids[i],
                    end_node_id=ids[i + 1],
                    material=material.name,
                    section=sec.name,
                    orientation=up,
                )
            )
    return connect(model, tol=tol_mm * MM_TO_M)
