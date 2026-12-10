"""What surface resolution needs from a kernel, and the castiron provider.

The contract is deliberately small, so that any kernel can meet it without
topological history: triangles of each part's body (finished, or right after
one of its operations), triangles of a single feature's own solid (before it
is fused into or cut from the part), the placement of a frame or sketch, the
points of a sketch element, and the space of a box that the parts leave free.
All in world coordinates, millimetres.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

__all__ = ["BuiltGeometry", "CastironGeometry", "KernelUnavailableError"]

Plane = Tuple[np.ndarray, np.ndarray]  # origin, unit normal

# Node types that carry no geometry and that castiron 0.4.0 has no handler for.
_NO_GEOMETRY = (
    "Interface",
    "LibraryRef",
    "FeatureCapRef",
    "FeatureSideRef",
    "FeatureFacesRef",
)


class KernelUnavailableError(RuntimeError):
    """The kernel binding needed to build the design is not installed."""


class BuiltGeometry(Protocol):
    def body(self, part_id: str, after: Optional[str] = None) -> Optional[np.ndarray]:
        """Triangles ``(n, 3, 3)`` of the part's finished body, or of its body
        right after its operation ``after``; None if it has none (yet)."""

    def feature(self, feature_id: str) -> Optional[np.ndarray]:
        """Triangles of the feature's own solid; None if it has none (a fillet
        of the body so far only reshapes it)."""

    def frame(self, node_id: str) -> Plane:
        """Origin and unit +Z of a frame, or of the plane a sketch lies on."""

    def element(self, element_id: str, sketch_id: str) -> Optional[np.ndarray]:
        """Points ``(n, 3)`` along one element of the sketch, as the kernel
        discretises it; None if it cannot say."""

    def space(
        self,
        lo: np.ndarray,
        hi: np.ndarray,
        part_ids: Sequence[str],
        plugs: Sequence[np.ndarray],
    ) -> np.ndarray:
        """Triangles of the box ``lo..hi`` minus the bodies of the parts and
        minus ``plugs`` (closed triangle meshes, normals outwards)."""


def _triangles(solid: Any) -> np.ndarray:
    mesh = solid.mesh()
    vertices = np.asarray(mesh.vertices_flat(), dtype=float).reshape(-1, 3)
    faces = np.asarray(mesh.triangles_flat(), dtype=np.int64).reshape(-1, 3)
    return vertices[faces]


class CastironGeometry:
    """Build the DAG in-process with castiron (IronStream) and keep every
    node's result, so a feature's own solid can be read next to the part it
    ends up in."""

    def __init__(self, dag: Dict[str, Any]) -> None:
        try:
            from castiron import nodes as castiron_nodes
            from castiron.compiler import Compiler
            from castiron.dag import Dag
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise KernelUnavailableError(
                "surface resolution builds the design with castiron: "
                "install cadbuildr-analysis[surfaces]"
            ) from exc
        for type_name in _NO_GEOMETRY:
            castiron_nodes.HANDLERS.setdefault(type_name, castiron_nodes._ignore)
        import ironstream

        self._kernel = ironstream
        self._castiron = castiron_nodes
        self._nodes = dag["DAG"]
        self._store = Compiler(Dag.from_compiler_input(dag)).run().store

    def _operations(self, part_id: str) -> List[str]:
        return list((self._nodes[part_id].get("deps") or {}).get("operations") or [])

    def _solid(self, part_id: str, count: Optional[int] = None) -> Any:
        """The part after its first ``count`` operations (all of them when None)."""
        if count is None:
            result = self._store.get(part_id)
        else:
            results = [self._store.get(o) for o in self._operations(part_id)[:count]]
            result = self._castiron._part(_Operations(results), None)
        return getattr(result, "solid", None)

    def body(self, part_id: str, after: Optional[str] = None) -> Optional[np.ndarray]:
        count = None if after is None else self._operations(part_id).index(after) + 1
        solid = self._solid(part_id, count)
        return None if solid is None else _triangles(solid)

    def feature(self, feature_id: str) -> Optional[np.ndarray]:
        solid = getattr(self._store.get(feature_id), "solid", None)
        return None if solid is None else _triangles(solid)

    def frame(self, node_id: str) -> Plane:
        placement = self._store[node_id]
        origin = np.asarray(placement.position, dtype=float)
        normal = np.asarray(placement.normal(), dtype=float)
        return origin, normal / np.linalg.norm(normal)

    def element(self, element_id: str, sketch_id: str) -> Optional[np.ndarray]:
        points, placement = self._store.get(element_id), self._store[sketch_id]
        if not isinstance(points, list):
            return None
        return np.array([placement.to_world(x, y) for x, y in points], dtype=float)

    def space(
        self,
        lo: np.ndarray,
        hi: np.ndarray,
        part_ids: Sequence[str],
        plugs: Sequence[np.ndarray],
    ) -> np.ndarray:
        kernel = self._kernel
        space = kernel.make_box(kernel.Pnt(*map(float, lo)), *map(float, hi - lo))
        for part_id in part_ids:
            space = kernel.cut(space, self._store[part_id].solid)
        for plug in plugs:
            corners = plug.reshape(-1).tolist()
            space = kernel.cut(
                space, kernel.solid_from_mesh(corners, list(range(len(corners) // 3)))
            )
        return _triangles(space)


class _Operations:
    """The results of some of a part's operations, as castiron's own part
    builder reads them from its compiler."""

    def __init__(self, results: List[Any]) -> None:
        self._results = results

    def get_list(self, node: Any, key: str) -> List[Any]:
        return self._results

    def get_opt(self, node: Any, key: str, default: Any = None) -> Any:
        return default
