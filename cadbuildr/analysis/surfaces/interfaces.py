"""Interface types for analysis surfaces, and binding one to a feature's cap.

Like mating interfaces these are plain interface types (no schema change): the
type says what the surface *is* on the design (an opening of a fluid volume);
what happens there in one study (2 m/s of air) belongs to the study. Bind one
to faces with ``part.add_interface(Opening(), on=feature.cap("end"), name=...)``;
``add_cap_interface`` does the same for an extrusion cap.
"""

from __future__ import annotations

from typing import Any

from cadbuildr.foundation.gen.models import (
    Anchor,
    BoolParameter,
    CapEnd,
    FeatureCapRef,
    Frame,
    StringParameter,
)
from cadbuildr.foundation.interfaces import Interface

__all__ = [
    "HeatSource",
    "LoadFace",
    "Opening",
    "Support",
    "SymmetryPlane",
    "WettedFace",
    "add_cap_interface",
]


class Opening(Interface):
    """A face where fluid crosses the boundary of a modelled fluid volume
    (+Z out of the volume). ``medium``: what flows through it, when known."""

    PARAMS = ("medium",)


class Support(Interface):
    """A face the part is held by (clamped, glued, resting on a base)."""


class LoadFace(Interface):
    """A face that takes an external load."""


class HeatSource(Interface):
    """A face heat enters through (a component seat, a heater)."""


class SymmetryPlane(Interface):
    """A cut face of a model reduced by symmetry."""


class WettedFace(Interface):
    """A face of a solid in contact with a fluid: the inside of a tank or of a
    pipe, the hot-gas side of a nozzle wall. ``medium``: the fluid, when known."""

    PARAMS = ("medium",)


def add_cap_interface(
    part: Any, name: str, feature: Any, end: Any, interface: Interface, **options: Any
) -> Any:
    """Bind ``interface`` to the ``end`` (``CapEnd`` or ``"start"`` / ``"end"``)
    cap of ``feature`` on ``part``, as interface ``name``: an anchor on the cap
    plane with +Z out of the body, and a ``FeatureCapRef`` as its surface."""
    cap = end if isinstance(end, CapEnd) else CapEnd[str(end).upper()]
    forward = float(feature.end.value) >= float(feature.start.value)
    plane = (
        feature.end_face_plane() if cap == CapEnd.END else feature.start_face_plane()
    )
    # A cap plane keeps the sketch normal; out of the body is along it at the
    # far cap of a forward extrusion, against it at the near one.
    outward = forward == (cap == CapEnd.END)
    anchor = Anchor(
        frame=Frame(
            top_frame=plane.frame,
            name=StringParameter(value=f"anchor_{name}_frame"),
            display=BoolParameter(value=False),
            position=[0.0, 0.0, 0.0],
            # Identity, or half a turn about the plane's X to point +Z outwards.
            quaternion=[1.0, 0.0, 0.0, 0.0] if outward else [0.0, 1.0, 0.0, 0.0],
        ),
        name=StringParameter(value=name),
    )
    return part.add_interface(
        interface, anchor, surface=FeatureCapRef(feature=feature, end=cap), **options
    )
