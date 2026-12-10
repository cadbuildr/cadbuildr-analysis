"""Tetrahedral mesh of a body with named patches, built with Gmsh.

The body comes from the kernel as a closed triangle surface whose triangles
are already assigned to patches (:class:`~..surfaces.BodyPatches`). It is a
polyhedron: flat faces, with circles swept as polygons. The mesher rebuilds
those flat faces (one Gmsh plane surface per connected flat region of one
patch), so that

* patch boundaries are edges of the mesh by construction, never re-found;
* Gmsh meshes every face at the requested size instead of keeping the
  kernel's long thin triangles;
* the mesh conforms to the kernel's body exactly: patch areas and the volume
  are checked against it after meshing.

A kernel with smooth faces would hand over B-rep faces instead; the output
(:class:`TaggedMesh`) would be the same.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .tagged import MeshInputError, TaggedMesh

__all__ = ["GmshUnavailableError", "mesh_body"]

MM_TO_M = 1e-3
_COPLANAR = 1e-9  # 1 - cos of the largest angle between two triangles of one flat face


class GmshUnavailableError(RuntimeError):
    """Gmsh is not installed (``cadbuildr-analysis[mesh]``)."""


def _weld(triangles: np.ndarray, tol: float) -> Tuple[np.ndarray, np.ndarray]:
    flat = triangles.reshape(-1, 3)
    keys = np.round(flat / tol).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return flat[first], inverse.reshape(-1, 3)


def _flat_faces(
    points: np.ndarray, faces: np.ndarray, labels: np.ndarray
) -> Tuple[np.ndarray, Dict[Tuple[int, int], int]]:
    """Group triangles into flat faces: connected over shared edges, same
    patch, same plane. Returns the face id of every triangle and, for every
    directed edge, the triangle on its left."""
    p = points[faces]
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    length = np.linalg.norm(cross, axis=1)
    if (length <= 0).any():
        raise MeshInputError(
            f"{int((length <= 0).sum())} triangles of the body have no area"
        )
    normals = cross / length[:, None]

    left: Dict[Tuple[int, int], int] = {}
    for t, (a, b, c) in enumerate(faces):
        for edge in ((a, b), (b, c), (c, a)):
            if edge in left:
                raise MeshInputError(
                    "the body's surface is not a manifold (an edge is used twice the same way)"
                )
            left[(int(edge[0]), int(edge[1]))] = t
    parent = list(range(len(faces)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (a, b), t in left.items():
        other = left.get((b, a))
        if other is None:
            raise MeshInputError(
                "the body's surface is not closed (an edge has one triangle only)"
            )
        if (
            other > t
            and labels[t] == labels[other]
            and normals[t] @ normals[other] > 1.0 - _COPLANAR
        ):
            ra, rb = find(t), find(other)
            if ra != rb:
                parent[ra] = rb
    roots = np.array([find(i) for i in range(len(faces))])
    _, face_of = np.unique(roots, return_inverse=True)
    return face_of, left


def _loops(
    points: np.ndarray,
    normal: np.ndarray,
    edges: Sequence[Tuple[int, int]],
) -> List[List[int]]:
    """Chain the directed boundary edges of one flat face (interior on the
    left) into closed loops of vertex indices."""
    outgoing: Dict[int, List[int]] = {}
    for a, b in edges:
        outgoing.setdefault(a, []).append(b)
    helper = (
        np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    )
    u = np.cross(normal, helper)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)

    def angle(src: int, dst: int) -> float:
        d = points[dst] - points[src]
        return math.atan2(float(d @ v), float(d @ u))

    loops: List[List[int]] = []
    remaining = {(a, b) for a, b in edges}
    while remaining:
        start = next(iter(remaining))
        loop = [start[0]]
        prev, here = start
        remaining.discard(start)
        while here != loop[0]:
            loop.append(here)
            candidates = [n for n in outgoing[here] if (here, n) in remaining]
            if not candidates:
                raise MeshInputError("a flat face of the body has an open outline")
            if len(candidates) == 1:
                nxt = candidates[0]
            else:
                # Several outlines touch here: stay around the same piece of
                # the face, the first edge clockwise from the way back.
                back = angle(here, prev)
                nxt = min(
                    candidates,
                    key=lambda n: (back - angle(here, n)) % (2 * math.pi)
                    or 2 * math.pi,
                )
            remaining.discard((here, nxt))
            prev, here = here, nxt
        loops.append(loop)
    return loops


def _loop_area(points: np.ndarray, normal: np.ndarray, loop: Sequence[int]) -> float:
    p = points[list(loop)]
    return 0.5 * float(np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0) @ normal)


def mesh_body(
    body,
    size: float,
    *,
    sizes: Optional[Dict[str, float]] = None,
    curvature: Optional[float] = 3.0,
    scale: float = MM_TO_M,
    dag_hash: str = "",
    optimize: bool = True,
) -> TaggedMesh:
    """Mesh one body (a :class:`~..surfaces.BodyPatches`) with tetrahedra.

    ``size``: target edge length in the body's units (mm). ``sizes``: a
    smaller target on named patches (``{"bore": 0.8}``). ``curvature``: where
    the kernel swept a curve as short straight edges, elements are at most
    this many edge lengths long, so that they are not needles; None to switch
    that off (a short edge of any origin refines the mesh around it).
    Coordinates of the result are multiplied by ``scale`` (metres
    by default)."""
    try:
        import gmsh
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise GmshUnavailableError(
            "volume meshing needs Gmsh: install cadbuildr-analysis[mesh]"
        ) from exc

    triangles = np.asarray(body.triangles, dtype=float)
    if len(triangles) < 4:
        raise MeshInputError(f"'{body.part}' has no closed body to mesh")
    if size <= 0:
        raise ValueError("size must be positive")
    unknown = sorted(set(sizes or {}) - set(body.names))
    if unknown:
        raise KeyError(
            f"mesh size given for unknown patches {unknown} (patches: {', '.join(body.names)})"
        )
    diagonal = float(np.linalg.norm(np.ptp(triangles.reshape(-1, 3), axis=0)))
    points, faces = _weld(triangles, 1e-9 * diagonal)
    labels = np.asarray(body.labels)
    face_of, left = _flat_faces(points, faces, labels)
    count = int(face_of.max()) + 1

    p = points[faces]
    normals = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]

    # Outline edges of every flat face, and the faces on both sides of each.
    outline: List[List[Tuple[int, int]]] = [[] for _ in range(count)]
    for (a, b), t in left.items():
        if face_of[left[(b, a)]] != face_of[t]:
            outline[face_of[t]].append((a, b))

    # Target size at every outline vertex: the global size, a patch's own
    # size, and near short outline edges (a circle swept as a polygon) a few
    # edge lengths, so that elements along them are not needles.
    target = np.full(len(points), float(size))
    for f in range(count):
        patch = body.names[int(labels[np.nonzero(face_of == f)[0][0]])]
        patch_size = (sizes or {}).get(patch)
        for a, b in outline[f]:
            limit = float(size) if patch_size is None else float(patch_size)
            if curvature is not None:
                edge = float(np.linalg.norm(points[a] - points[b]))
                limit = min(limit, max(curvature * edge, size / 50.0))
            target[[a, b]] = np.minimum(target[[a, b]], limit)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(body.part)
        geo = gmsh.model.geo
        point_tag: Dict[int, int] = {}
        line_tag: Dict[Tuple[int, int], int] = {}

        def gpoint(i: int) -> int:
            if i not in point_tag:
                point_tag[i] = geo.addPoint(*points[i], float(target[i]))
            return point_tag[i]

        def gline(a: int, b: int) -> int:
            if (a, b) in line_tag:
                return line_tag[(a, b)]
            if (b, a) in line_tag:
                return -line_tag[(b, a)]
            line_tag[(a, b)] = geo.addLine(gpoint(a), gpoint(b))
            return line_tag[(a, b)]

        surface_of: List[int] = []
        for f in range(count):
            normal = normals[np.nonzero(face_of == f)[0][0]]
            loops = _loops(points, normal, outline[f])
            loops.sort(key=lambda loop: -_loop_area(points, normal, loop))
            tags = []
            for loop in loops:
                tags.append(
                    geo.addCurveLoop(
                        [gline(a, b) for a, b in zip(loop, loop[1:] + loop[:1])]
                    )
                )
            surface_of.append(geo.addPlaneSurface(tags))

        # Shells: flat faces connected over their outlines.
        shell = list(range(count))

        def find(i: int) -> int:
            while shell[i] != i:
                shell[i] = shell[shell[i]]
                i = shell[i]
            return i

        for (a, b), t in left.items():
            ra, rb = find(int(face_of[t])), find(int(face_of[left[(b, a)]]))
            if ra != rb:
                shell[ra] = rb
        shells: Dict[int, List[int]] = {}
        for f in range(count):
            shells.setdefault(find(f), []).append(f)

        def extent(members: List[int]) -> float:
            used = faces[np.isin(face_of, members)].reshape(-1)
            return float(np.prod(np.ptp(points[used], axis=0) + 1e-12))

        ordered = sorted(shells.values(), key=extent, reverse=True)
        loops3d = [
            geo.addSurfaceLoop([surface_of[f] for f in members]) for members in ordered
        ]
        volume = geo.addVolume(loops3d)
        geo.synchronize()

        for index, name in enumerate(body.names):
            members = [
                surface_of[f]
                for f in range(count)
                if labels[np.nonzero(face_of == f)[0][0]] == index
            ]
            if members:
                gmsh.model.addPhysicalGroup(2, members, index + 1, name)
        gmsh.model.addPhysicalGroup(3, [volume], 1, body.part)

        gmsh.option.setNumber("Mesh.MeshSizeMax", float(size))
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 1)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)
        gmsh.option.setNumber("Mesh.Optimize", 1 if optimize else 0)
        try:
            gmsh.model.mesh.generate(3)
        except Exception as exc:
            raise MeshInputError(f"Gmsh could not mesh '{body.part}': {exc}") from exc

        tags, coords, _ = gmsh.model.mesh.getNodes()
        index_of = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
        index_of[tags.astype(np.int64)] = np.arange(len(tags))
        nodes = np.asarray(coords, dtype=float).reshape(-1, 3)
        _, tet_nodes = gmsh.model.mesh.getElementsByType(4)
        tets = index_of[np.asarray(tet_nodes, dtype=np.int64).reshape(-1, 4)]
        facet_list, patch_list = [], []
        for index, name in enumerate(body.names):
            for surface in (
                gmsh.model.getEntitiesForPhysicalGroup(2, index + 1)
                if any(
                    labels[np.nonzero(face_of == f)[0][0]] == index
                    for f in range(count)
                )
                else []
            ):
                _, tri_nodes = gmsh.model.mesh.getElementsByType(2, int(surface))
                tris = index_of[np.asarray(tri_nodes, dtype=np.int64).reshape(-1, 3)]
                facet_list.append(tris)
                patch_list.append(np.full(len(tris), index, dtype=np.int64))
    finally:
        gmsh.finalize()

    facets = np.concatenate(facet_list)
    facet_patch = np.concatenate(patch_list)
    # Positive volumes, facets counter-clockwise from outside.
    q = nodes[tets]
    signed = np.einsum(
        "ij,ij->i", np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), q[:, 3] - q[:, 0]
    )
    tets[signed < 0] = tets[signed < 0][:, [0, 2, 1, 3]]
    used = np.unique(tets)
    renumber = np.full(len(nodes), -1, dtype=np.int64)
    renumber[used] = np.arange(len(used))
    mesh = TaggedMesh(
        region=body.part,
        points=nodes[used] * scale,
        tets=renumber[tets],
        facets=renumber[facets],
        facet_patch=facet_patch,
        patches=list(body.names),
        dag_hash=dag_hash,
    )
    _orient_facets(mesh)
    _check_against_body(mesh, body, scale)
    return mesh


def _orient_facets(mesh: TaggedMesh) -> None:
    elements, _ = mesh.facet_elements()
    p = mesh.points[mesh.facets]
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    inward = mesh.points[mesh.tets[elements]].mean(axis=1) - p.mean(axis=1)
    flip = np.einsum("ij,ij->i", normal, inward) > 0
    mesh.facets[flip] = mesh.facets[flip][:, ::-1]


def _check_against_body(mesh: TaggedMesh, body, scale: float) -> None:
    """The mesh must reproduce the kernel's body: same volume, same area on
    every patch. A mismatch means faces were lost or mislabelled."""
    t = np.asarray(body.triangles, dtype=float) * scale
    volume = float(
        np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0
    )
    if not math.isclose(mesh.volume, volume, rel_tol=1e-6):
        raise MeshInputError(
            f"mesh volume {mesh.volume:.6e} m3 differs from the body's {volume:.6e} m3"
        )
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    for index, name in enumerate(body.names):
        expected = float(areas[np.asarray(body.labels) == index].sum())
        if not math.isclose(
            mesh.patch_area(name), expected, rel_tol=1e-6, abs_tol=1e-18
        ):
            raise MeshInputError(
                f"patch '{name}': mesh area {mesh.patch_area(name):.6e} m2 differs from the body's {expected:.6e} m2"
            )
