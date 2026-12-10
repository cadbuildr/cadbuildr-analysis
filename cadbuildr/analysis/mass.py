"""Mass, centre of mass and inertia of bodies, from the same kernel bodies
the surfaces are resolved on. Flight dynamics, modal checks and any
multibody tool start from these numbers.

Exact for the body the kernel built (a closed triangle surface): no meshing,
no sampling. SI units; kernel triangles are millimetres and are scaled here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Sequence, Tuple

import numpy as np

__all__ = ["MassProperties", "bodies", "combine", "point_mass", "solid_properties"]


@dataclass(frozen=True)
class MassProperties:
    mass: float  # kg
    centre: np.ndarray  # (3,) m
    inertia: np.ndarray  # (3, 3) kg m2 about the centre of mass, global axes
    volume: float = 0.0  # m3 (0 for a point mass)

    def about(self, point: Sequence[float]) -> np.ndarray:
        """Inertia tensor about another point (parallel-axis theorem)."""
        d = self.centre - np.asarray(point, dtype=float)
        return self.inertia + self.mass * (float(d @ d) * np.eye(3) - np.outer(d, d))

    def principal(self) -> Tuple[np.ndarray, np.ndarray]:
        """Principal moments (ascending) and their axes (columns)."""
        return np.linalg.eigh(self.inertia)


def bodies(design: Any) -> Dict[str, np.ndarray]:
    """The closed triangle mesh ``(n, 3, 3)`` (mm) of every part of
    ``design``, keyed by component path, as castiron builds it."""
    from .surfaces.dag import DagView
    from .surfaces.geometry import CastironGeometry
    from .surfaces.resolve import _as_dag

    data = _as_dag(design)
    geometry = CastironGeometry(data)
    out = {}
    for path, part_id in DagView(data).parts():
        body = geometry.body(part_id)
        if body is not None:
            out[path] = body
    return out


def solid_properties(
    triangles: Any, density: float, *, scale: float = 1e-3
) -> MassProperties:
    """Properties of a closed body of uniform ``density`` (kg/m3) given by its
    outward-facing triangles ``(n, 3, 3)`` (``scale`` to metres)."""
    t = np.asarray(triangles, dtype=float) * scale
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    # Signed tetrahedra from the origin to every triangle.
    volumes = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    volume = float(volumes.sum())
    if volume <= 0:
        raise ValueError(
            "the triangles do not enclose a positive volume (open or inside-out body)"
        )
    centre = (volumes[:, None] * (a + b + c) / 4.0).sum(axis=0) / volume
    total = a + b + c
    second = (
        volumes[:, None, None]
        / 20.0
        * (
            np.einsum("ni,nj->nij", total, total)
            + np.einsum("ni,nj->nij", a, a)
            + np.einsum("ni,nj->nij", b, b)
            + np.einsum("ni,nj->nij", c, c)
        )
    ).sum(axis=0)
    about_origin = density * (np.trace(second) * np.eye(3) - second)
    mass = density * volume
    inertia = about_origin - mass * (
        float(centre @ centre) * np.eye(3) - np.outer(centre, centre)
    )
    return MassProperties(mass, centre, inertia, volume)


def point_mass(mass: float, position: Sequence[float]) -> MassProperties:
    """A lumped mass (kg) at ``position`` (m): a motor, a battery, a payload
    that is not modelled as a body."""
    return MassProperties(
        float(mass), np.asarray(position, dtype=float), np.zeros((3, 3))
    )


def combine(items: Iterable[MassProperties]) -> MassProperties:
    """Properties of several bodies and lumped masses taken together (all in
    the same frame)."""
    items = list(items)
    mass = sum(i.mass for i in items)
    if mass <= 0:
        raise ValueError("nothing to combine")
    centre = sum(i.mass * i.centre for i in items) / mass
    inertia = sum(i.about(centre) for i in items)
    return MassProperties(mass, centre, inertia, sum(i.volume for i in items))
