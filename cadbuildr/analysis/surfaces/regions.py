"""Regions and interfaces a solver needs and nobody draws, derived from one
build of the design.

* :func:`fluid_region`: the space the components leave free. Either the cavity
  of a part or assembly, closed at its openings (each closing cap takes the
  name of the interface that closes it), or a far-field box around it.
* :func:`contact_pairs`: the face pairs of components that touch or that a
  joint connects (``cpu|heatsink``).
* :func:`rotating_zones`: the axis of each ``RevoluteJoint`` and the envelope
  of the component it places.

Every patch is named by the DAG (interface names, component paths), never by a
face picked by hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .dag import DagView, dag_hash
from .geometry import BuiltGeometry, CastironGeometry
from .resolve import (
    _FULL,
    BodyPatches,
    ResolvedSurface,
    SurfaceReport,
    SurfaceStatus,
    _FACING,
    _areas,
    _as_dag,
    _cap_plane,
    _cross,
    _plane_basis,
    _to_plane,
)


# Flat-region helpers.


def _on_plane(
    tris: np.ndarray, point: np.ndarray, outward: np.ndarray, tol: float
) -> np.ndarray:
    """Triangles lying on the plane through ``point`` and facing ``outward``."""
    if len(tris) == 0:
        return np.zeros(0, dtype=bool)
    distance = np.abs((tris - point) @ outward).max(axis=1)
    cross = _cross(tris)
    length = np.linalg.norm(cross, axis=1)
    facing = np.zeros(len(tris), dtype=bool)
    solid = length > 0
    facing[solid] = (cross[solid] @ outward) / length[solid] > _FACING
    return (distance <= tol) & facing


def _polygon_area(poly: List[Tuple[float, float]]) -> float:
    total = 0.0
    for i, (x0, y0) in enumerate(poly):
        x1, y1 = poly[(i + 1) % len(poly)]
        total += x0 * y1 - x1 * y0
    return 0.5 * abs(total)


def _clip(
    subject: List[Tuple[float, float]], clip: np.ndarray
) -> List[Tuple[float, float]]:
    """Sutherland-Hodgman: ``subject`` clipped by a counter-clockwise triangle."""
    out = subject
    for i in range(3):
        if not out:
            break
        ax, ay = clip[i]
        bx, by = clip[(i + 1) % 3]
        ex, ey = bx - ax, by - ay
        src, out = out, []
        for j, (px, py) in enumerate(src):
            qx, qy = src[(j + 1) % len(src)]
            side_p = ex * (py - ay) - ey * (px - ax)
            side_q = ex * (qy - ay) - ey * (qx - ax)
            if side_p >= 0:
                out.append((px, py))
            if (side_p >= 0) != (side_q >= 0):
                t = side_p / (side_p - side_q)
                out.append((px + t * (qx - px), py + t * (qy - py)))
    return out


def _overlap_areas(candidates: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Area of each candidate triangle that lies inside the reference region
    (a set of triangles with disjoint interiors). Exact, by polygon clipping;
    quadratic in the triangle counts, which are those of one flat cap."""
    out = np.zeros(len(candidates))
    if len(candidates) == 0 or len(reference) == 0:
        return out
    ref_lo, ref_hi = reference.min(axis=1), reference.max(axis=1)
    for i, tri in enumerate(candidates):
        lo, hi = tri.min(axis=0), tri.max(axis=0)
        near = np.all((ref_lo <= hi) & (ref_hi >= lo), axis=1)
        subject = [tuple(p) for p in tri]
        total = 0.0
        for ref in reference[near]:
            piece = _clip(subject, ref)
            if len(piece) >= 3:
                total += _polygon_area(piece)
        out[i] = total
    return out


def _pieces(flat: np.ndarray, tol: float) -> int:
    """Number of edge-connected pieces of a set of coplanar triangles.

    Two triangles are neighbours when two of their edges lie on the same line
    and overlap over a length (so meshes with T-junctions still connect, and
    two regions touching at a single point do not)."""
    count = len(flat)
    if count <= 1:
        return count
    start = flat.reshape(-1, 2)  # edge i of triangle t starts at vertex i
    end = np.roll(flat, -1, axis=1).reshape(-1, 2)
    owner = np.repeat(np.arange(count), 3)
    direction = end - start
    length = np.linalg.norm(direction, axis=1)
    keep = length > tol
    start, end, owner, direction, length = (
        start[keep],
        end[keep],
        owner[keep],
        direction[keep],
        length[keep],
    )
    unit = direction / length[:, None]
    parent = list(range(count))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    chunk = 256
    for lo in range(0, len(start), chunk):
        hi = min(lo + chunk, len(start))
        # Offsets of every edge's two ends from the lines of edges lo..hi.
        to_start = start[None, :, :] - start[lo:hi, None, :]
        to_end = end[None, :, :] - start[lo:hi, None, :]
        ux, uy = unit[lo:hi, 0][:, None], unit[lo:hi, 1][:, None]
        off_start = ux * to_start[..., 1] - uy * to_start[..., 0]
        off_end = ux * to_end[..., 1] - uy * to_end[..., 0]
        along_start = ux * to_start[..., 0] + uy * to_start[..., 1]
        along_end = ux * to_end[..., 0] + uy * to_end[..., 1]
        shared = np.minimum(
            np.maximum(along_start, along_end), length[lo:hi, None]
        ) - np.maximum(np.minimum(along_start, along_end), 0.0)
        touching = (
            (np.abs(off_start) <= tol) & (np.abs(off_end) <= tol) & (shared > tol)
        )
        for a, b in zip(*np.nonzero(touching)):
            ra, rb = find(int(owner[lo + a])), find(int(owner[b]))
            if ra != rb:
                parent[ra] = rb
    return len({find(i) for i in range(count)})


__all__ = [
    "OPENING_TYPES",
    "ContactPair",
    "RotatingZone",
    "contact_pairs",
    "fluid_region",
    "rotating_zones",
]

# Interface types through which fluid leaves a cavity (analysis ``Opening``,
# stdlib ``Port``).
OPENING_TYPES = ("Opening", "Port")

# Relative to the bounding-box diagonal of the design.
_TOUCH = 1e-6  # two faces this close are in contact
_NEAR = 1e-3  # a face of the fluid this close to a component is its wall
_SINK = 1e-4  # how far a closing cap sits inside its opening
_PAD = 0.1  # margin of the box a cavity is carved from
_BARYCENTRIC_SLACK = 1e-6
_PAIRS_PER_CHUNK = 2_000_000


@dataclass
class ContactPair:
    name: str  # "<path a>|<path b>"
    a: str
    b: str
    joint: Optional[str]  # type of the joint connecting them, None when they only touch
    interfaces: Optional[Tuple[str, str]]  # the interfaces the joint connects
    area: float  # mm2 in contact (0 when a joint connects faces that do not touch)
    triangles_a: np.ndarray  # faces of ``a`` lying on ``b``
    triangles_b: np.ndarray


@dataclass
class RotatingZone:
    component: str  # path of the component the joint places
    origin: Tuple[float, float, float]  # a point on the axis
    axis: Tuple[float, float, float]  # unit vector
    radius: float  # of the cylinder about the axis that contains the component
    start: float  # extent of that cylinder along the axis, from ``origin``
    end: float


@dataclass
class _Opening:
    interface: str
    interface_type: str
    reference: str
    point: np.ndarray  # on the plane of the closing cap
    outward: np.ndarray  # out of the cavity
    plug: Optional[np.ndarray]  # closed mesh that blocks the opening


def _bodies(dag: DagView, geometry: BuiltGeometry) -> Dict[str, np.ndarray]:
    found = ((path, geometry.body(nid)) for path, nid in dag.parts())
    return {path: body for path, body in found if body is not None and len(body)}


def _under(bodies: Dict[str, np.ndarray], path: str) -> np.ndarray:
    """Triangles of the component at ``path``: a part, or every part of an assembly."""
    own = [b for p, b in bodies.items() if p == path or p.startswith(path + "/")]
    return np.concatenate(own) if own else np.zeros((0, 3, 3))


def _diagonal(bodies: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, float]:
    points = np.concatenate([b.reshape(-1, 3) for b in bodies.values()])
    lo, hi = points.min(axis=0), points.max(axis=0)
    return lo, hi, float(np.linalg.norm(hi - lo))


def _offsets(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Distance from each point to the triangle it projects into (inf if none)."""
    out = np.full(len(points), np.inf)
    corner = triangles[:, 0]
    e1, e2 = triangles[:, 1] - corner, triangles[:, 2] - corner
    normal = np.cross(e1, e2)
    square = (normal * normal).sum(axis=1)
    solid = square > 0
    corner, e1, e2, normal, square = (
        x[solid] for x in (corner, e1, e2, normal, square)
    )
    if not len(corner):
        return out
    step = max(1, _PAIRS_PER_CHUNK // len(corner))
    for lo in range(0, len(points), step):
        w = points[lo : lo + step, None, :] - corner[None]
        u = np.einsum("pti,ti->pt", np.cross(w, e2[None]), normal) / square
        v = np.einsum("pti,ti->pt", np.cross(e1[None], w), normal) / square
        inside = (
            (u >= -_BARYCENTRIC_SLACK)
            & (v >= -_BARYCENTRIC_SLACK)
            & (u + v <= 1 + _BARYCENTRIC_SLACK)
        )
        distance = np.abs(np.einsum("pti,ti->pt", w, normal)) / np.sqrt(square)
        out[lo : lo + step] = np.where(inside, distance, np.inf).min(axis=1)
    return out


def _lying_on(triangles: np.ndarray, other: np.ndarray, tol: float) -> np.ndarray:
    """Distance of each triangle's centroid to the surface ``other``; only
    triangles within ``tol`` of its bounding box are measured."""
    out = np.full(len(triangles), np.inf)
    if not len(triangles) or not len(other):
        return out
    centroids = triangles.mean(axis=1)
    points = other.reshape(-1, 3)
    near = np.all(
        (centroids >= points.min(axis=0) - tol)
        & (centroids <= points.max(axis=0) + tol),
        axis=1,
    )
    out[near] = _offsets(centroids[near], other)
    return out


def _signed_volume(triangles: np.ndarray) -> float:
    cross = np.cross(triangles[:, 1], triangles[:, 2])
    return float(np.einsum("ij,ij->", triangles[:, 0], cross)) / 6.0


def _encloses(shell: np.ndarray, point: np.ndarray) -> bool:
    """Winding number of a closed shell about ``point`` (solid angles)."""
    a, b, c = (shell[:, i] - point for i in range(3))
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    dot = lambda x, y: np.einsum("ij,ij->i", x, y)  # noqa: E731
    angle = np.arctan2(
        dot(a, np.cross(b, c)),
        la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb,
    )
    return abs(float(angle.sum())) > np.pi  # 2 pi inside, 0 outside


def _solids(triangles: np.ndarray, tol: float) -> np.ndarray:
    """Label of the solid each triangle bounds. Triangles that share vertices
    form a shell; a shell that bounds a hole (inverted) belongs to the
    smallest shell around it."""
    _, corner = np.unique(
        np.round(triangles.reshape(-1, 3) / tol), axis=0, return_inverse=True
    )
    corner = corner.reshape(-1, 3)
    parent = list(range(int(corner.max()) + 1))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in corner.tolist():
        parent[find(b)] = parent[find(c)] = find(a)
    label = np.array([find(a) for a in corner[:, 0].tolist()])
    volume = {int(i): _signed_volume(triangles[label == i]) for i in np.unique(label)}
    outer = sorted((i for i in volume if volume[i] > 0), key=volume.__getitem__)
    for hole in (i for i in volume if volume[i] <= 0):
        point = triangles[label == hole][0, 0]
        around = (i for i in outer if _encloses(triangles[label == i], point))
        label[label == hole] = next(around, hole)
    return label


def _prism(base: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Closed mesh of the polygon ``base`` (counter-clockwise seen from the
    tip of ``vector``) swept along ``vector``."""
    top = base + vector
    after = np.roll(np.arange(len(base)), -1)
    fan = np.arange(1, len(base) - 1)
    return np.concatenate(
        [
            np.stack([base[np.zeros_like(fan)], base[fan + 1], base[fan]], axis=1),
            np.stack([top[np.zeros_like(fan)], top[fan], top[fan + 1]], axis=1),
            np.stack([base, base[after], top[after]], axis=1),
            np.stack([base, top[after], top], axis=1),
        ]
    )


def _openings(
    dag: DagView,
    geometry: BuiltGeometry,
    types: Sequence[str],
    scale: float,
) -> Iterator[_Opening]:
    """One plug per opening interface. Where the interface names the cap of
    the cut that makes the opening, the plug is that cut's own solid moved out
    of the wall (the exact outline). Otherwise it is a plate around the anchor
    reaching 10% past the nearest edge of the face the anchor lies on (a bore
    centred on the anchor, as on a ``Port``)."""
    sink, tol = _SINK * scale, _TOUCH * scale
    for path, part in dag.parts():
        for iface in dag.deps(part, "interfaces"):
            kind = str(dag.value(iface, "type", ""))
            if kind not in types:
                continue
            anchor = dag.dep(iface, "anchor")
            name = str(dag.value(anchor, "name", "?"))
            ref = dag.dep(iface, "surface")
            feature = dag.dep(ref, "feature") if ref else None
            tool = (
                geometry.feature(feature)
                if feature and dag.type(feature) == "Extrusion"
                else None
            )
            if tool is not None:
                end = str(dag.value(ref, "end", "END"))
                point, outward = _cap_plane(dag, geometry, feature, end)
                depth = abs(
                    float(dag.value(feature, "end"))
                    - float(dag.value(feature, "start", 0.0))
                )
                reference = f"{end} cap of the cut in {path}"
                plug: Optional[np.ndarray] = tool + (depth - sink) * outward
            else:
                point, outward = geometry.frame(dag.dep(anchor, "frame"))
                reference = f"opening of {path}"
                body = geometry.body(part)
                face = (
                    np.zeros((0, 3, 3))
                    if body is None
                    else body[_on_plane(body, point, outward, tol)]
                )
                plug = None
                if len(face):
                    flat = _to_plane(face, point, outward)
                    a = flat.reshape(-1, 2)
                    edge = np.roll(flat, -1, axis=1).reshape(-1, 2) - a
                    t = np.clip(
                        -(a * edge).sum(axis=1) / (edge * edge).sum(axis=1), 0, 1
                    )
                    reach = 1.1 * float(
                        np.linalg.norm(a + t[:, None] * edge, axis=1).min()
                    )
                    u, v = _plane_basis(outward)
                    corners = np.array([u + v, v - u, -u - v, u - v]) * reach
                    plug = _prism(
                        point - sink * outward + corners, (sink + reach) * outward
                    )
            yield _Opening(name, kind, reference, point - sink * outward, outward, plug)


def fluid_region(
    design: Any,
    geometry: Optional[BuiltGeometry] = None,
    *,
    farfield: Any = None,
    symmetry: Optional[str] = None,
    name: str = "fluid",
    openings: Sequence[str] = OPENING_TYPES,
    default_patch: str = "walls",
) -> SurfaceReport:
    """The fluid around or inside ``design`` (a Part, an Assembly or a
    serialized DAG) as one body with named patches, in a report that
    :func:`~.patches.write_patches` exports like any other.

    Without ``farfield``: the cavity. Every interface whose type is in
    ``openings`` is closed, and the closing cap is a surface of the report
    under the interface's name (``fluid.inlet``). A design whose voids all
    reach the outside is an error of the report.

    With ``farfield`` (mm beyond the design: one distance, or ``[[-x, +x],
    [-y, +y], [-z, +z]]``): the box minus the components, openings left open.
    Its faces are the patches ``xmin`` ... ``zmax``. ``symmetry`` (``"xy"``,
    ``"xz"`` or ``"yz"``) cuts the box at that plane through the origin, keeps
    the positive side and names the cut ``symmetry``.

    Every other face is a wall of the component it lies on and goes to the
    patch named by that component's path."""
    data = _as_dag(design)
    dag = DagView(data)
    geometry = geometry or CastironGeometry(data)
    report = SurfaceReport(dag_hash=dag_hash(data), surfaces=[], bodies={})
    bodies = _bodies(dag, geometry)
    if not bodies:
        report.conflicts.append(f"{name}: the design has no body")
        return report
    lo, hi, scale = _diagonal(bodies)
    tol = _TOUCH * scale

    closed = farfield is None
    margin = np.broadcast_to(
        np.asarray(_PAD * scale if closed else farfield, dtype=float), (3, 2)
    )
    lo, hi = lo - margin[:, 0], hi + margin[:, 1]
    mirror = None
    if symmetry is not None:
        mirror = "xyz".index((set("xyz") - set(symmetry)).pop())
        lo[mirror] = 0.0
    plugs = list(_openings(dag, geometry, openings, scale)) if closed else []
    parts = [nid for path, nid in dag.parts() if path in bodies]
    space = geometry.space(lo, hi, parts, [o.plug for o in plugs if o.plug is not None])

    # The solid that reaches the box is the outside; the others are cavities.
    solid = _solids(space, tol)
    on_box = ((np.abs(space - lo) <= tol) | (np.abs(space - hi) <= tol)).any(
        axis=(1, 2)
    )
    outside = np.isin(solid, solid[on_box])
    region = space[~outside if closed else outside]
    if not len(region):
        report.conflicts.append(
            f"{name}: the design has no closed cavity, every void reaches the outside. "
            f"Give each opening an interface ({', '.join(openings)})"
        )
        return report

    names: List[str] = []
    kinds: Dict[str, str] = {}
    labels = np.full(len(region), -1, dtype=np.int64)

    def claim(patch: str, index: np.ndarray, kind: str) -> None:
        if patch in names:
            report.conflicts.append(f"{name}: two patches are named '{patch}'")
        names.append(patch)
        kinds[patch] = kind
        labels[index] = len(names) - 1

    for opening in plugs:
        index = np.zeros(0, dtype=np.int64)
        if opening.plug is not None:
            on_cap = np.nonzero(_on_plane(region, opening.point, opening.outward, tol))[
                0
            ]
            stopper = opening.plug[
                _on_plane(opening.plug, opening.point, -opening.outward, tol)
            ]
            covered = _overlap_areas(
                _to_plane(region[on_cap], opening.point, opening.outward),
                _to_plane(stopper, opening.point, opening.outward),
            )
            index = on_cap[covered >= _FULL * _areas(region[on_cap])]
        cap = region[index]
        pieces = _pieces(
            _to_plane(cap, opening.point, opening.outward), _TOUCH * 10 * scale
        )
        status, detail = SurfaceStatus.INTACT, "whole"
        if pieces == 0:
            status = SurfaceStatus.MISSING
            detail = (
                "it closes no cavity. Put its anchor at the centre of the opening, on "
                "the face it opens, or give it the cap of the cut that makes the opening"
            )
        elif pieces > 1:
            status = SurfaceStatus.SPLIT
            detail = (
                f"the opening has {pieces} pieces; they are handed over as one patch"
            )
        if pieces:
            claim(opening.interface, index, "interface")
        area = float(_areas(cap).sum())
        surface = f"{name}.{opening.interface}"
        report.surfaces.append(
            ResolvedSurface(
                name=surface,
                part=name,
                interface=opening.interface,
                interface_type=opening.interface_type,
                reference=opening.reference,
                status=status,
                message=f"{surface} ({opening.reference}): {detail}",
                expected_area=area,
                area=area,
                pieces=pieces,
                normal=tuple(float(x) for x in opening.outward),
                centroid=(
                    tuple(float(x) for x in cap.reshape(-1, 3).mean(axis=0))
                    if pieces
                    else None
                ),
                triangles=cap,
            )
        )

    if not closed:
        for axis in range(3):
            for bound, side in ((lo, "min"), (hi, "max")):
                on_face = np.nonzero(
                    np.all(np.abs(region[:, :, axis] - bound[axis]) <= tol, axis=1)
                )[0]
                cut = axis == mirror and side == "min"
                if len(on_face):
                    claim(
                        "symmetry" if cut else "xyz"[axis] + side,
                        on_face,
                        "symmetry" if cut else "far field",
                    )

    free = np.nonzero(labels < 0)[0]
    paths = list(bodies)
    distance = np.stack(
        [_lying_on(region[free], bodies[p], _NEAR * scale) for p in paths]
    )
    nearest = distance.argmin(axis=0)
    wall = distance.min(axis=0) <= _NEAR * scale
    for i, path in enumerate(paths):
        if (wall & (nearest == i)).any():
            claim(path, free[wall & (nearest == i)], "component")
    if (labels < 0).any():
        claim(default_patch, np.nonzero(labels < 0)[0], "remaining faces")
    report.bodies[name] = BodyPatches(name, region, labels, names, kinds)
    return report


def _owners(dag: DagView) -> Dict[str, str]:
    """Path of the component each anchor belongs to."""
    return {
        anchor: path
        for path, nid in dag.components()
        for anchor in dag.deps(nid, "anchors")
    }


def _joints(dag: DagView) -> Iterator[str]:
    for nid in dag.nodes:
        if dag.type(nid) == "AssemblyRoot":
            yield from dag.deps(nid, "joints")


def contact_pairs(
    design: Any, geometry: Optional[BuiltGeometry] = None
) -> List[ContactPair]:
    """The pairs of components that a joint connects or whose faces touch,
    with the faces of each lying on the other.

    Faces are not imprinted: a triangle counts when its centroid lies on the
    other component, and ``area`` is that of the side with the smaller area in
    contact (exact when one face lies wholly on the other)."""
    data = _as_dag(design)
    dag = DagView(data)
    geometry = geometry or CastironGeometry(data)
    bodies = _bodies(dag, geometry)
    if not bodies:
        return []
    tol = _TOUCH * _diagonal(bodies)[2]

    owner = _owners(dag)
    joined: Dict[Tuple[str, str], Tuple[str, Tuple[str, str]]] = {}
    for joint in _joints(dag):
        ends = [dag.dep(joint, key) for key in ("parent_anchor", "child_anchor")]
        if all(end in owner for end in ends) and owner[ends[0]] != owner[ends[1]]:
            joined[(owner[ends[0]], owner[ends[1]])] = (
                dag.type(joint),
                (str(dag.value(ends[0], "name")), str(dag.value(ends[1], "name"))),
            )

    paths = list(bodies)
    touching = [(a, b) for i, a in enumerate(paths) for b in paths[i + 1 :]]
    pairs = []
    for a, b in list(joined) + [
        p for p in touching if p not in joined and p[::-1] not in joined
    ]:
        body_a, body_b = _under(bodies, a), _under(bodies, b)
        on_b = body_a[_lying_on(body_a, body_b, tol) <= tol]
        on_a = body_b[_lying_on(body_b, body_a, tol) <= tol]
        areas = [x for x in (_areas(on_b).sum(), _areas(on_a).sum()) if x > 0]
        joint, interfaces = joined.get((a, b), (None, None))
        if joint or areas:
            pairs.append(
                ContactPair(
                    name=f"{a}|{b}",
                    a=a,
                    b=b,
                    joint=joint,
                    interfaces=interfaces,
                    area=float(min(areas, default=0.0)),
                    triangles_a=on_b,
                    triangles_b=on_a,
                )
            )
    return pairs


def rotating_zones(
    design: Any, geometry: Optional[BuiltGeometry] = None
) -> List[RotatingZone]:
    """One zone per ``RevoluteJoint``: its axis (+Z of the parent anchor) and
    the cylinder about that axis that contains the component it places."""
    data = _as_dag(design)
    dag = DagView(data)
    geometry = geometry or CastironGeometry(data)
    bodies = _bodies(dag, geometry)
    owner = _owners(dag)
    zones = []
    for joint in _joints(dag):
        component = owner.get(dag.dep(joint, "child_anchor") or "")
        if dag.type(joint) != "RevoluteJoint" or component is None:
            continue
        origin, axis = geometry.frame(dag.dep(dag.dep(joint, "parent_anchor"), "frame"))
        offset = _under(bodies, component).reshape(-1, 3) - origin
        if not len(offset):
            continue
        along = offset @ axis
        radial = np.linalg.norm(offset - np.outer(along, axis), axis=1)
        zones.append(
            RotatingZone(
                component=component,
                origin=tuple(float(x) for x in origin),
                axis=tuple(float(x) for x in axis),
                radius=float(radial.max()),
                start=float(along.min()),
                end=float(along.max()),
            )
        )
    return zones
