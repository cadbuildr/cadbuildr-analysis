"""A volume mesh whose boundary facets carry the names of the design's
interfaces: what every mesh-based solver adapter starts from."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

__all__ = ["MeshInputError", "TaggedMesh"]

# Local faces of a tetrahedron (corner indices), opposite to corners 3, 2, 0, 1:
# the numbering Abaqus and CalculiX use for element faces S1..S4.
TET_FACES = ((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0))


class MeshInputError(ValueError):
    """The body cannot be meshed as given (open, non-manifold, degenerate)."""


@dataclass
class TaggedMesh:
    """Linear tetrahedra of one body, in SI units.

    ``facets`` are the triangles of the boundary, each in exactly one patch;
    ``patches`` are the interface names of the part plus the name of the
    remaining faces, in the order of :class:`~..surfaces.BodyPatches`."""

    region: str  # component path of the body
    points: np.ndarray  # (n, 3), metres
    tets: np.ndarray  # (m, 4) node indices, positive volume
    facets: np.ndarray  # (k, 3) node indices, counter-clockwise seen from outside
    facet_patch: np.ndarray  # (k,) index into ``patches``
    patches: List[str]
    dag_hash: str = ""
    notes: List[str] = field(default_factory=list)

    # -- lookups -------------------------------------------------------------
    def patch_index(self, name: str) -> int:
        if name not in self.patches:
            known = ", ".join(self.patches)
            raise KeyError(
                f"no patch named '{name}' on '{self.region}' (patches: {known})"
            )
        return self.patches.index(name)

    def patch_facets(self, name: str) -> np.ndarray:
        return self.facets[self.facet_patch == self.patch_index(name)]

    def patch_nodes(self, name: str) -> np.ndarray:
        return np.unique(self.patch_facets(name))

    # -- measures ------------------------------------------------------------
    def facet_areas(self) -> np.ndarray:
        p = self.points[self.facets]
        return 0.5 * np.linalg.norm(
            np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1
        )

    def patch_area(self, name: str) -> float:
        return float(
            self.facet_areas()[self.facet_patch == self.patch_index(name)].sum()
        )

    def patch_normal_area(self, name: str) -> np.ndarray:
        """Sum of outward area vectors of a patch (m2): its area times its
        normal when it is flat."""
        p = self.points[self.patch_facets(name)]
        return 0.5 * np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]).sum(axis=0)

    def tet_volumes(self) -> np.ndarray:
        p = self.points[self.tets]
        return (
            np.einsum(
                "ij,ij->i",
                np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]),
                p[:, 3] - p[:, 0],
            )
            / 6.0
        )

    @property
    def volume(self) -> float:
        return float(self.tet_volumes().sum())

    def facet_elements(self) -> Tuple[np.ndarray, np.ndarray]:
        """For every boundary facet, the tetrahedron it belongs to and which of
        its faces it is (0..3, in ``TET_FACES`` order)."""
        owner: Dict[Tuple[int, int, int], Tuple[int, int]] = {}
        for local, corners in enumerate(TET_FACES):
            keys = np.sort(self.tets[:, corners], axis=1)
            for element, key in enumerate(map(tuple, keys)):
                owner[key] = (element, local) if key not in owner else (-1, -1)
        elements = np.empty(len(self.facets), dtype=np.int64)
        faces = np.empty(len(self.facets), dtype=np.int64)
        for i, key in enumerate(map(tuple, np.sort(self.facets, axis=1))):
            if key not in owner or owner[key][0] < 0:
                raise MeshInputError(
                    "a boundary facet is not the face of exactly one tetrahedron"
                )
            elements[i], faces[i] = owner[key]
        return elements, faces

    def summary(self) -> str:
        lines = [
            f"{self.region}: {len(self.points)} nodes, {len(self.tets)} tetrahedra, "
            f"{self.volume * 1e9:.1f} mm3"
        ]
        for name in self.patches:
            count = int((self.facet_patch == self.patch_index(name)).sum())
            lines.append(
                f"  {name:<20} {count:6d} facets {self.patch_area(name) * 1e6:12.2f} mm2"
            )
        return "\n".join(lines)
