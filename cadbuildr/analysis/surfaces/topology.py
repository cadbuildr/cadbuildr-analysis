"""Topology of a labelled triangle soup: shared vertices, and the faces a
B-rep or a mesher needs (connected triangles of one patch that meet at less
than a given angle). What the Gmsh and STEP carriers have in common."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

__all__ = ["OpenBodyError", "faces", "weld"]


class OpenBodyError(ValueError):
    """The body's triangles do not close a volume edge to edge."""


def weld(triangles: np.ndarray, tol: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """Points ``(p, 3)`` and vertex indices ``(n, 3)`` of ``triangles``
    ``(n, 3, 3)``, with vertices closer than ``tol`` made one."""
    keys, index = np.unique(
        np.round(triangles.reshape(-1, 3) / tol).astype(np.int64),
        axis=0,
        return_inverse=True,
    )
    return keys * tol, index.reshape(-1, 3)


def faces(
    points: np.ndarray, tris: np.ndarray, labels: np.ndarray, angle: float
) -> np.ndarray:
    """Face index of each triangle. Two triangles are in one face when they
    share an edge, carry the same label and their normals differ by less than
    ``angle`` (radians): 0 gives flat faces, more gives smooth ones.

    Raises :class:`OpenBodyError` unless every edge is shared by exactly two
    triangles, in opposite directions."""
    corners = points[tris]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    owner: Dict[Tuple[int, int], int] = {}
    for t, (a, b, c) in enumerate(tris.tolist()):
        for edge in ((a, b), (b, c), (c, a)):
            if owner.setdefault(edge, t) != t:
                raise OpenBodyError(f"edge {edge} is used twice in one direction")
    parent = list(range(len(tris)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    limit = np.cos(angle) - 1e-9
    for (a, b), t in owner.items():
        other = owner.get((b, a))
        if other is None:
            raise OpenBodyError(f"edge {(a, b)} has no neighbouring triangle")
        if labels[t] == labels[other] and normal[t] @ normal[other] >= limit:
            parent[find(t)] = find(other)
    _, index = np.unique([find(t) for t in range(len(tris))], return_inverse=True)
    return index
