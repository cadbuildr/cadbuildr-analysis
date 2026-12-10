"""Resolve the surface references of a design to faces of its built bodies.

An ``Interface`` may carry a ``surface``: a reference to faces by the feature
that makes them (a cap, the sides or every face of a feature). Resolution
answers, for one build of the design, "which triangles of the finished body
are that surface, and is it still whole?".

No kernel keeps a history of which feature made which face, so the answer is
found by geometry, from three things every kernel can give:

* the feature's own solid, before it is fused into or cut from the part: the
  part of its boundary the reference names (a cap, the sides, all of it);
* the body right after the feature: the faces lying on that boundary are what
  the feature left, the *reference* region (outline and area of the surface);
* the finished body: the faces lying on the reference region are what is left
  of it.

"Lying on" is tested facet by facet: a flat face is one facet, a curved face
is the strip of flat facets the kernel meshes it with. This is exact for a
kernel whose booleans keep the facets of their operands (IronStream).

Comparing the two gives the status reported for each surface (intact, trimmed,
split, cut out of a larger face, open, missing). Blocking statuses are errors
to raise before any mesher or solver runs (``SurfaceReport.check``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from .dag import DagView, dag_hash
from .geometry import BuiltGeometry, CastironGeometry

__all__ = [
    "BodyPatches",
    "ResolvedSurface",
    "SurfaceReport",
    "SurfaceStatus",
    "UnresolvedSurfacesError",
    "resolve_surfaces",
]

Point2 = Tuple[float, float]
Polygon = List[Point2]

# Lengths are compared within _TOL times the bounding-box diagonal.
_TOL = 1e-7
_FACING = 0.999  # cos of the largest angle between a triangle and a facet normal
_FULL = 1.0 - 1e-4  # share of a surface counted as "all of it"
_NONE = 1e-4
_SWEEP = np.array([0.5377, 0.6841, 0.4923])  # a direction no model edge follows


class SurfaceStatus(str, Enum):
    INTACT = "intact"  # the whole surface
    TRIMMED = "trimmed"  # part of it removed by later features
    SPLIT = "split"  # in more pieces than the feature left
    MERGED = "merged"  # lay in a larger face: cut out of it along its outline
    OPEN = "open"  # the cap of a cut that left no face: an opening in the body
    MISSING = "missing"  # nothing of it is left on the body
    UNSUPPORTED = "unsupported"  # a reference this resolver cannot follow yet

    @property
    def blocking(self) -> bool:
        return self in (SurfaceStatus.MISSING, SurfaceStatus.UNSUPPORTED)


@dataclass
class ResolvedSurface:
    name: str  # "<part path>.<interface name>": the patch name
    part: str
    interface: str
    interface_type: str
    reference: str  # e.g. "END cap of Extrusion"
    status: SurfaceStatus
    message: str
    expected_area: float = 0.0  # mm2, area the feature left when it was built
    area: float = 0.0  # mm2 found on the body
    pieces: int = 0
    normal: Optional[Tuple[float, float, float]] = None  # out of the body, if flat
    centroid: Optional[Tuple[float, float, float]] = None
    group: Optional[str] = None  # the interface's group, when it has one
    triangles: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))

    @property
    def coverage(self) -> float:
        return self.area / self.expected_area if self.expected_area > 0 else 0.0


@dataclass
class BodyPatches:
    """Every triangle of one part's body, assigned to exactly one patch."""

    part: str
    triangles: np.ndarray  # (n, 3, 3), world coordinates, mm
    labels: np.ndarray  # (n,) index into ``names``
    names: List[str]
    kinds: Dict[str, str] = field(default_factory=dict)  # patch -> what it is

    def patch(self, name: str) -> np.ndarray:
        return self.triangles[self.labels == self.names.index(name)]


class UnresolvedSurfacesError(ValueError):
    """Some surface references do not resolve to usable faces."""

    def __init__(self, errors: List[str]) -> None:
        self.errors = list(errors)
        super().__init__(
            f"{len(errors)} surface(s) cannot be handed to a solver:\n  - "
            + "\n  - ".join(errors)
        )


@dataclass
class SurfaceReport:
    dag_hash: str
    surfaces: List[ResolvedSurface]
    bodies: Dict[str, BodyPatches]
    conflicts: List[str] = field(default_factory=list)

    @property
    def errors(self) -> List[str]:
        return [s.message for s in self.surfaces if s.status.blocking] + list(
            self.conflicts
        )

    @property
    def notes(self) -> List[str]:
        return [
            s.message
            for s in self.surfaces
            if s.status is not SurfaceStatus.INTACT and not s.status.blocking
        ]

    @property
    def ok(self) -> bool:
        return not self.errors

    def surface(self, name: str) -> ResolvedSurface:
        for s in self.surfaces:
            if s.name == name:
                return s
        known = ", ".join(s.name for s in self.surfaces) or "<none>"
        raise KeyError(f"no surface named '{name}' (resolved: {known})")

    def check(self) -> "SurfaceReport":
        """Raise :class:`UnresolvedSurfacesError` unless every surface is usable."""
        if not self.ok:
            raise UnresolvedSurfacesError(self.errors)
        return self

    def summary(self) -> str:
        lines = [f"design {self.dag_hash[:12]}"]
        for s in self.surfaces:
            lines.append(
                f"  {s.name:<24} {s.status.value:<11} "
                f"{s.area:10.2f} / {s.expected_area:10.2f} mm2  pieces={s.pieces}"
            )
        lines.extend(f"  ! {c}" for c in self.conflicts)
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Triangle geometry
# --------------------------------------------------------------------------- #


def _cross(tris: np.ndarray) -> np.ndarray:
    return np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])


def _areas(tris: np.ndarray) -> np.ndarray:
    return 0.5 * np.linalg.norm(_cross(tris), axis=1)


def _unit(vectors: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, length, out=np.zeros_like(vectors), where=length > 0)


def _normals(tris: np.ndarray) -> np.ndarray:
    return _unit(_cross(tris))


def _on_plane(
    tris: np.ndarray,
    normals: np.ndarray,
    point: np.ndarray,
    outward: np.ndarray,
    tol: float,
) -> np.ndarray:
    """Triangles (with their unit ``normals``) lying on the plane through
    ``point`` and facing ``outward``."""
    mask = normals @ outward > _FACING
    mask[mask] = np.abs((tris[mask] - point) @ outward).max(axis=1) <= tol
    return mask


def _facets(tris: np.ndarray, tol: float) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Triangles grouped by the plane they lie on and the way they face: the
    flat faces of a boundary and the facets of its curved ones. Yields the
    outward normal and the triangles of each group."""
    normals = _normals(tris)
    left = np.linalg.norm(normals, axis=1) > 0
    while left.any():
        first = int(np.argmax(left))
        group = left & _on_plane(tris, normals, tris[first, 0], normals[first], tol)
        group[first] = True
        left &= ~group
        yield normals[first], tris[group]


def _plane_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    helper = (
        np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    )
    u = np.cross(normal, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(normal, u)


def _to_plane(tris: np.ndarray, point: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """``(n, 3, 2)`` coordinates in the plane, every triangle counter-clockwise."""
    u, v = _plane_basis(normal)
    flat = np.stack([(tris - point) @ u, (tris - point) @ v], axis=-1)
    a, b, c = flat[:, 0], flat[:, 1], flat[:, 2]
    signed = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
        c[:, 0] - a[:, 0]
    )
    flat[signed < 0] = flat[signed < 0][:, ::-1]
    return flat


def _from_plane(
    polygons: List[Polygon], point: np.ndarray, normal: np.ndarray, flip: bool
) -> np.ndarray:
    """Convex polygons of the plane as triangles in space, facing ``normal``
    (against it when ``flip``)."""
    u, v = _plane_basis(normal)
    out = []
    for poly in polygons:
        corners = [point + x * u + y * v for x, y in poly]
        for i in range(1, len(corners) - 1):
            fan = [corners[0], corners[i], corners[i + 1]]
            out.append(fan[::-1] if flip else fan)
    tris = np.array(out, dtype=float).reshape(-1, 3, 3)
    # A corner met twice by the cut fans into slivers of no area: leave them out.
    return tris[_areas(tris) > _NONE**2 * _areas(tris).max(initial=0.0)]


def _polygon_area(poly: Polygon) -> float:
    total = 0.0
    for i, (x0, y0) in enumerate(poly):
        x1, y1 = poly[(i + 1) % len(poly)]
        total += x0 * y1 - x1 * y0
    return 0.5 * abs(total)


def _left_of(poly: Polygon, a: Point2, b: Point2) -> Polygon:
    """The part of a convex polygon on the left of the line from a to b."""
    ex, ey = b[0] - a[0], b[1] - a[1]
    out: Polygon = []
    for j, (px, py) in enumerate(poly):
        qx, qy = poly[(j + 1) % len(poly)]
        side_p = ex * (py - a[1]) - ey * (px - a[0])
        side_q = ex * (qy - a[1]) - ey * (qx - a[0])
        if side_p >= 0:
            out.append((px, py))
        if (side_p >= 0) != (side_q >= 0):
            t = side_p / (side_p - side_q)
            out.append((px + t * (qx - px), py + t * (qy - py)))
    return out


def _split(subject: Polygon, clip: Polygon) -> Tuple[Polygon, List[Polygon]]:
    """A convex polygon cut by a counter-clockwise triangle: the part inside
    it, and the rest as convex pieces."""
    outside = []
    for i in range(3):
        a, b = clip[i], clip[(i + 1) % 3]
        outside.append(_left_of(subject, b, a))
        subject = _left_of(subject, a, b)
    return subject, outside


def _relate(
    tris: np.ndarray, reference: np.ndarray, tol: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Flat triangles against those of ``reference`` (both ``(n, 3, 2)``,
    counter-clockwise): which lie inside a single reference triangle (the
    usual case, settled without cutting anything), and which pairs can overlap
    (no edge of the reference triangle has the whole triangle on its far side)."""
    a = reference
    edge = np.roll(a, -1, axis=1) - a  # (r, 3, 2)
    slack = tol * np.linalg.norm(edge, axis=-1)
    whole = np.zeros(len(tris), dtype=bool)
    near = np.zeros((len(tris), len(reference)), dtype=bool)
    step = max(1, 200_000 // max(len(reference), 1))
    for lo in range(0, len(tris), step):
        to = tris[lo : lo + step, :, None, None, :] - a  # (c, 3, r, 3, 2)
        side = edge[..., 0] * to[..., 1] - edge[..., 1] * to[..., 0]
        whole[lo : lo + step] = (side >= -slack).all(axis=(1, 3)).any(axis=1)
        near[lo : lo + step] = ~(side <= slack).all(axis=1).any(axis=-1)
    return whole, near


def _pieces(tris: np.ndarray, tol: float) -> int:
    """Number of edge-connected pieces of a set of triangles.

    Two triangles are neighbours when two of their edges lie on the same line
    and overlap over a length (so meshes with T-junctions still connect, and
    two regions touching at a single point do not)."""
    count = len(tris)
    if count <= 1:
        return count
    start = tris.reshape(-1, 3)  # edge i of triangle t starts at vertex i
    end = np.roll(tris, -1, axis=1).reshape(-1, 3)
    owner = np.repeat(np.arange(count), 3)
    # Only edges whose spans along one (arbitrary) direction overlap can touch:
    # sorted by where their span begins, each edge is compared with the next few.
    span = np.sort(np.stack([start, end], axis=1) @ _SWEEP, axis=1)
    order = np.argsort(span[:, 0])
    order = order[np.linalg.norm(end - start, axis=1)[order] > tol]
    start, end, owner, span = start[order], end[order], owner[order], span[order]
    length = np.linalg.norm(end - start, axis=1)
    unit = (end - start) / length[:, None]
    last = np.searchsorted(span[:, 0], span[:, 1] + tol, side="right")
    parent = list(range(count))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    chunk = 512
    for lo in range(0, len(start), chunk):
        ahead = [
            np.arange(k + 1, last[k]) for k in range(lo, min(lo + chunk, len(start)))
        ]
        j = np.concatenate(ahead)
        i = np.repeat(np.arange(lo, lo + len(ahead)), [len(a) for a in ahead])
        # Both ends of edge j, along and off the line of edge i.
        to_start, to_end = start[j] - start[i], end[j] - start[i]
        along_start = (to_start * unit[i]).sum(axis=1)
        along_end = (to_end * unit[i]).sum(axis=1)
        off_start = np.linalg.norm(to_start - along_start[:, None] * unit[i], axis=1)
        off_end = np.linalg.norm(to_end - along_end[:, None] * unit[i], axis=1)
        shared = np.minimum(np.maximum(along_start, along_end), length[i]) - np.maximum(
            np.minimum(along_start, along_end), 0.0
        )
        touching = (off_start <= tol) & (off_end <= tol) & (shared > tol)
        for a, b in zip(owner[i[touching]], owner[j[touching]]):
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[ra] = rb
    return len({find(i) for i in range(count)})


@dataclass
class _Body:
    """A part's triangles and the patch each one is in (-1: none yet)."""

    triangles: np.ndarray
    labels: np.ndarray
    normals: np.ndarray

    @classmethod
    def of(cls, triangles: np.ndarray) -> "_Body":
        labels = np.full(len(triangles), -1, dtype=np.int64)
        return cls(triangles.copy(), labels, _normals(triangles))

    def replace(self, i: int, pieces: np.ndarray) -> np.ndarray:
        """Put ``pieces`` in the place of triangle ``i``; return where they are."""
        index = np.concatenate([[i], len(self.triangles) + np.arange(len(pieces) - 1)])
        self.triangles[i] = pieces[0]
        self.triangles = np.concatenate([self.triangles, pieces[1:]])
        self.normals = np.concatenate(
            [self.normals, np.tile(self.normals[i], (len(pieces) - 1, 1))]
        )
        self.labels = np.concatenate(
            [self.labels, np.full(len(pieces) - 1, self.labels[i])]
        )
        return index


@dataclass
class _Claim:
    index: np.ndarray  # triangles of the body lying on the region
    area: float = 0.0
    imprinted: int = 0  # triangles that crossed the region's outline


def _claim(
    body: _Body, region: np.ndarray, tol: float, *, against: bool = False
) -> _Claim:
    """The triangles of ``body`` lying on ``region`` (triangles of a boundary)
    and facing the same way; the other way with ``against``, as the faces a
    cutting feature leaves do. A triangle that crosses the outline of the
    region is cut along it first (imprinted), so the region always resolves to
    whole triangles."""
    found: List[np.ndarray] = []
    claim = _Claim(np.zeros(0, dtype=np.int64))
    for outward, reference in _facets(region, tol):
        point = reference[0, 0]
        facing = -outward if against else outward
        index = np.nonzero(_on_plane(body.triangles, body.normals, point, facing, tol))[
            0
        ]
        if len(index) == 0:
            continue
        flat = _to_plane(reference, point, outward)
        candidates = _to_plane(body.triangles[index], point, outward)
        whole, near = _relate(candidates, flat, tol)
        for k, i in enumerate(index):
            tri: Polygon = [(x, y) for x, y in candidates[k]]
            area = _polygon_area(tri)
            cuts = [] if whole[k] else [_split(tri, clip) for clip in flat[near[k]]]
            inside = [part for part, _ in cuts if len(part) > 2]
            share = 1.0 if whole[k] else sum(map(_polygon_area, inside)) / area
            if share <= _NONE:
                continue
            claim.area += share * area
            if share >= _FULL:
                found.append(np.array([i]))
                continue
            # The triangle crosses the outline of the region: cut it along it.
            outside = [tri]
            for clip in flat[near[k]]:
                outside = [rest for piece in outside for rest in _split(piece, clip)[1]]
                outside = [p for p in outside if len(p) > 2]
            mine = _from_plane(inside, point, outward, against)
            kept = _from_plane(outside, point, outward, against)
            claim.imprinted += 1
            found.append(body.replace(i, np.concatenate([kept, mine]))[len(kept) :])
    if found:
        claim.index = np.concatenate(found)
    return claim


# --------------------------------------------------------------------------- #
# References
# --------------------------------------------------------------------------- #


@dataclass
class _Match:
    status: SurfaceStatus
    detail: str
    reference: str
    expected_area: float = 0.0
    area: float = 0.0
    pieces: int = 0
    index: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    # Triangles of a surface that is no face of the body (an opening).
    loose: Optional[np.ndarray] = None


def _removes(dag: DagView, feature: Optional[str]) -> bool:
    """Whether a feature takes material off the body (a cut, a hole, a fillet,
    a pattern of one)."""
    while feature is not None:
        if dag.type(feature) in ("Fillet", "Chamfer"):
            return True
        if dag.dep(feature, "cut") is not None:
            return bool(dag.value(feature, "cut", False))
        feature = dag.dep(feature, "shape")  # a pattern: ask its seed
    return False


def _cap_plane(
    dag: DagView, geometry: BuiltGeometry, feature: str, end: str
) -> Tuple[np.ndarray, np.ndarray]:
    """A point on the ``end`` cap plane of an extrusion, and the direction out
    of the extruded solid there."""
    origin, normal = geometry.frame(dag.dep(feature, "sketch"))
    start, stop = float(dag.value(feature, "start", 0.0)), float(
        dag.value(feature, "end")
    )
    forward = 1.0 if stop >= start else -1.0
    offset, outward = (
        (stop, forward * normal) if end == "END" else (start, -forward * normal)
    )
    return origin + offset * normal, outward


def _cap(
    dag: DagView,
    geometry: BuiltGeometry,
    feature: str,
    end: str,
    solid: np.ndarray,
    tol: float,
) -> Any:
    """Which triangles of a feature's own solid are its ``end`` cap, or why
    that cannot be said. The cap plane of an extrusion is read off the solid
    the kernel built (its far or near end along the sketch normal), so every
    end condition resolves the same way."""
    source = feature
    while dag.dep(source, "sketch") is None and dag.dep(source, "shape") is not None:
        source = dag.dep(source, "shape")  # a pattern has the caps of its seed
    kind = dag.type(source)
    sketches = dag.deps(source, "sketch") or dag.deps(source, "sketchs")
    if kind == "Extrusion":
        origin, normal = geometry.frame(sketches[0])
        stop = float(dag.value(source, "end"))
        if str(dag.value(source, "end_condition", "BLIND")) == "BLIND":
            stop -= float(dag.value(source, "start", 0.0))
        far = (end == "END") == (stop >= 0)
        heights = (solid.reshape(-1, 3) - origin) @ normal
        origin = origin + (heights.max() if far else heights.min()) * normal
    elif kind == "Loft" or (kind in ("Sweep", "Lathe") and end == "START"):
        origin, normal = geometry.frame(sketches[0 if end == "START" else -1])
    else:
        return f"the {end} cap of a {kind} is not resolved yet"
    normals = _normals(solid)
    return _on_plane(solid, normals, origin, normal, tol) | _on_plane(
        solid, normals, origin, -normal, tol
    )


def _sides(
    dag: DagView,
    geometry: BuiltGeometry,
    ref_id: str,
    feature: str,
    solid: np.ndarray,
    tol: float,
) -> Any:
    caps = [_cap(dag, geometry, feature, end, solid, tol) for end in ("START", "END")]
    if isinstance(caps[0], str) or isinstance(caps[1], str):
        return "sides are resolved for features whose two caps are (Extrusion, Loft)"
    sides = ~(caps[0] | caps[1])
    element = dag.dep(ref_id, "element")
    if element is None:
        return sides
    sketch = dag.dep(feature, "sketch")
    if dag.type(feature) != "Extrusion" or float(dag.value(feature, "taper", 0.0)):
        return "the sides swept from one element are resolved for straight extrusions"
    points = geometry.element(element, sketch)
    if points is None or len(points) < 2:
        return "the kernel gave no points for this sketch element"
    # Dropped onto the sketch plane, the faces swept from the element lie on it.
    origin, normal = geometry.frame(sketch)
    dropped = solid - ((solid - origin) @ normal)[..., None] * normal
    a, b = points[:-1], points[1:]
    along = np.einsum("tvsk,sk->tvs", dropped[:, :, None, :] - a, b - a)
    along = np.clip(along / np.einsum("sk,sk->s", b - a, b - a), 0.0, 1.0)
    nearest = a + along[..., None] * (b - a)
    distance = np.linalg.norm(dropped[:, :, None, :] - nearest, axis=-1).min(axis=-1)
    return sides & (distance <= tol).all(axis=1)


def _on(
    dag: DagView, geometry: BuiltGeometry, ref_id: str, solid: np.ndarray, tol: float
) -> np.ndarray:
    """Every triangle of a feature's solid, or with ``plane`` only those lying
    on that plane (facing either way)."""
    plane = dag.dep(ref_id, "plane")
    if plane is None:
        return np.ones(len(solid), dtype=bool)
    origin, normal = geometry.frame(plane)
    normals = _normals(solid)
    return _on_plane(solid, normals, origin, normal, tol) | _on_plane(
        solid, normals, origin, -normal, tol
    )


def _match(
    dag: DagView,
    geometry: BuiltGeometry,
    ref_id: str,
    part_id: str,
    body: Optional[_Body],
) -> _Match:
    kind, feature = dag.type(ref_id), dag.dep(ref_id, "feature")
    end = str(dag.value(ref_id, "end", "END"))
    what = {"FeatureCapRef": f"{end} cap", "FeatureSideRef": "sides"}.get(kind, "faces")
    plane = dag.dep(ref_id, "plane") if kind == "FeatureFacesRef" else None
    if plane is not None:
        what = f"faces on plane '{dag.value(plane, 'name', '?')}'"
    reference = f"{what} of {dag.type(feature) if feature else 'nothing'}"
    operation = dag.operation_of(part_id, feature) if feature else None
    if operation is None:
        return _Match(
            SurfaceStatus.UNSUPPORTED,
            "the feature is not built into the part that carries the interface",
            reference,
        )
    solid = geometry.feature(feature)
    then = geometry.body(part_id, after=operation)
    if body is None or then is None:
        return _Match(SurfaceStatus.MISSING, "the part has no body", reference)
    corners = then.reshape(-1, 3)
    tol = _TOL * float(np.linalg.norm(corners.max(axis=0) - corners.min(axis=0)))
    built, removes = _Body.of(then), _removes(dag, feature)

    # What the feature left on the body when it was built: the reference.
    if solid is None and kind == "FeatureFacesRef" and operation == feature:
        # A feature that reshapes the body (a fillet) has no solid of its own:
        # its faces are those that were not on the body before it.
        operations = dag.deps(part_id, "operations")
        position = operations.index(operation)
        before = (
            geometry.body(part_id, after=operations[position - 1]) if position else None
        )
        if before is None:
            return _Match(
                SurfaceStatus.MISSING, "the part has no body before it", reference
            )
        index = np.setdiff1d(
            np.arange(len(built.triangles)), _claim(built, before, tol).index
        )
        region: Any = None
    elif solid is None or len(solid) == 0:
        return _Match(
            SurfaceStatus.UNSUPPORTED,
            "the kernel built no solid for this feature",
            reference,
        )
    else:
        if kind == "FeatureCapRef":
            region = _cap(dag, geometry, feature, end, solid, tol)
        elif kind == "FeatureSideRef":
            region = _sides(dag, geometry, ref_id, feature, solid, tol)
        else:
            region = _on(dag, geometry, ref_id, solid, tol)
        if isinstance(region, str) or not region.any():
            return _Match(
                SurfaceStatus.UNSUPPORTED,
                (
                    region
                    if isinstance(region, str)
                    else "the feature's own solid has no face there"
                ),
                reference,
            )
        index = _claim(built, solid[region], tol, against=removes).index
    left = built.triangles[index]
    match = _Match(SurfaceStatus.MISSING, "", reference, float(_areas(left).sum()))
    if len(left) == 0:
        # The cap of a cut with nothing of the body on it, facing either way.
        blocked = kind != "FeatureCapRef" or not removes
        for against in (False, True):
            blocked = blocked or bool(
                _claim(
                    _Body.of(body.triangles), solid[region], tol, against=against
                ).area
            )
        if blocked:
            match.detail = "the feature leaves no face of the body there"
        else:
            match.status, match.loose = SurfaceStatus.OPEN, solid[region]
            match.area = match.expected_area = float(_areas(match.loose).sum())
            match.detail = (
                "the cut leaves an opening there and no face of this body: it is "
                "reported with the outline of the cut and is in no patch"
            )
        return match

    claim = _claim(body, left, tol)
    match.area, match.index = claim.area, claim.index
    coverage = match.area / match.expected_area
    if coverage <= _NONE:
        match.detail = (
            "nothing of it is left on the body: a later feature removed or covered it. "
            "Point the interface at the feature that now forms this face"
        )
        return match
    match.pieces = _pieces(body.triangles[match.index], tol)
    share = f"{coverage:.0%} of its area is left"
    if claim.imprinted:
        match.status = SurfaceStatus.MERGED
        match.detail = (
            f"it lay in a larger face that spilled over its outline, and was cut out of "
            f"it along that outline ({share}, {match.pieces} piece(s))"
        )
    elif match.pieces > _pieces(left, tol):
        match.status = SurfaceStatus.SPLIT
        match.detail = (
            f"later features split it into {match.pieces} pieces ({share}); "
            "they are handed over as one patch"
        )
    elif coverage < _FULL:
        match.status = SurfaceStatus.TRIMMED
        match.detail = f"later features trimmed it: {share}"
    else:
        match.status = SurfaceStatus.INTACT
        match.detail = "whole"
    return match


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def _as_dag(design: Any) -> Dict[str, Any]:
    if isinstance(design, dict) and "DAG" in design:
        return design
    from cadbuildr.foundation.dag_utils import show_dag

    return show_dag(design)


def resolve_surfaces(
    design: Any,
    geometry: Optional[BuiltGeometry] = None,
    *,
    default_patch: str = "walls",
) -> SurfaceReport:
    """Resolve every interface surface of ``design`` (a Part, an Assembly or a
    serialized DAG) on the bodies ``geometry`` built for it (castiron when not
    given). Triangles no surface claims form each part's ``default_patch``."""
    data = _as_dag(design)
    dag = DagView(data)
    geometry = geometry or CastironGeometry(data)
    report = SurfaceReport(dag_hash=dag_hash(data), surfaces=[], bodies={})

    resolved = set()
    for path, part_id in dag.parts():
        triangles = geometry.body(part_id)
        body = None if triangles is None else _Body.of(triangles)
        names: List[str] = []
        for iface in dag.deps(part_id, "interfaces"):
            ref_id = dag.dep(iface, "surface")
            if ref_id is None:
                continue
            resolved.add(ref_id)
            interface = str(dag.value(dag.dep(iface, "anchor"), "name", "?"))
            name = f"{path}.{interface}"
            match = _match(dag, geometry, ref_id, part_id, body)
            found = (
                match.loose
                if match.loose is not None
                else (
                    np.zeros((0, 3, 3)) if body is None else body.triangles[match.index]
                )
            )
            if len(match.index):
                taken = body.labels[match.index] >= 0
                if taken.any():
                    other = names[int(body.labels[match.index][taken][0])]
                    report.conflicts.append(
                        f"{name} and {path}.{other} claim the same faces"
                    )
                names.append(interface)
                body.labels[match.index] = len(names) - 1
            # A flat surface has a normal: its triangles all face one way.
            normal = _cross(found).sum(axis=0) / max(2 * _areas(found).sum(), 1e-300)
            report.surfaces.append(
                ResolvedSurface(
                    name=name,
                    part=path,
                    interface=interface,
                    interface_type=str(dag.value(iface, "type", "")),
                    group=dag.value(iface, "group"),
                    reference=match.reference,
                    status=match.status,
                    message=f"{name} ({match.reference}): {match.detail}",
                    expected_area=match.expected_area,
                    area=match.area,
                    pieces=match.pieces,
                    normal=(
                        tuple(float(x) for x in _unit(normal))
                        if np.linalg.norm(normal) > _FACING
                        else None
                    ),
                    centroid=(
                        tuple(float(x) for x in found.reshape(-1, 3).mean(axis=0))
                        if len(found)
                        else None
                    ),
                    triangles=found,
                )
            )
        if body is not None and names:
            if default_patch in names:
                report.conflicts.append(
                    f"{path}: an interface is named '{default_patch}', the name of the patch "
                    "for all remaining faces"
                )
            elif (body.labels < 0).any():
                names.append(default_patch)
                body.labels[body.labels < 0] = len(names) - 1
            report.bodies[path] = BodyPatches(path, body.triangles, body.labels, names)

    # An assembly re-exports a part's interface with its surface (``expose``):
    # the same reference under another name, resolved once, on the part.
    for nid in dag.nodes:
        if dag.type(nid) == "AssemblyRoot":
            for iface in dag.deps(nid, "interfaces"):
                ref_id = dag.dep(iface, "surface")
                if ref_id is not None and ref_id not in resolved:
                    name = dag.value(dag.dep(iface, "anchor"), "name", "?")
                    report.conflicts.append(
                        f"assembly interface '{name}' carries a surface that no part "
                        "interface carries: surfaces are resolved on part interfaces"
                    )
    return report
