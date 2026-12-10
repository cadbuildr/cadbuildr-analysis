"""Connectivity passes: turn members drawn independently into one structure.

Domain components each create their own end nodes, so two members that meet
in space are NOT connected until their nodes are merged — and a member that
lands mid-span on another (a stud on a plate, a joist on a beam) needs the
host split at that point. These passes are geometry-agnostic: they only look
at node coordinates, never at part names or ids.

All tolerances are in model units (SI metres by convention).
"""

from __future__ import annotations

import math
from dataclasses import replace

from ..core.analysis_model import AnalysisModel
from ..core.conditions import SupportCondition
from ..core.geometry import Node
from ..core.loads import ElementLoad, LoadCase, NodalLoad

DEFAULT_TOLERANCE = 1e-6


def _key(node: Node, tol: float) -> tuple[int, int, int]:
    return (round(node.x / tol), round(node.y / tol), round(node.z / tol))


def merge_coincident_nodes(
    model: AnalysisModel, tol: float = DEFAULT_TOLERANCE
) -> dict[str, str]:
    """Merge nodes closer than ``tol`` (the first one by insertion order is kept).

    Rewrites every reference (beams, shells, solids, springs, tension-only elements,
    supports, nodal loads); supports landing on one node are unioned; springs
    / beams that collapse to a single node are dropped. Returns
    ``{removed id: kept id}``.
    """
    if tol <= 0:
        raise ValueError("merge_coincident_nodes: tol must be > 0")
    keep: dict[tuple[int, int, int], str] = {}
    remap: dict[str, str] = {}
    for node_id, node in model.nodes.items():
        k = _key(node, tol)
        target = None
        # look in the neighbouring cells so points straddling a cell edge merge too
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    cand = keep.get((k[0] + dx, k[1] + dy, k[2] + dz))
                    if cand is None:
                        continue
                    c = model.nodes[cand]
                    if math.dist((c.x, c.y, c.z), (node.x, node.y, node.z)) <= tol:
                        target = cand
                        break
                if target:
                    break
            if target:
                break
        if target is None:
            keep[k] = node_id
        else:
            remap[node_id] = target
    if not remap:
        return remap

    def m(nid: str) -> str:
        return remap.get(nid, nid)

    for nid in remap:
        del model.nodes[nid]
    collapsed = {
        b.id for b in model.beam_elements if m(b.start_node_id) == m(b.end_node_id)
    }
    model.beam_elements = [
        replace(b, start_node_id=m(b.start_node_id), end_node_id=m(b.end_node_id))
        for b in model.beam_elements
        if b.id not in collapsed
    ]
    if collapsed:
        _redistribute_element_loads(model, {bid: [] for bid in collapsed})
    model.shell_elements = [
        replace(s, node_ids=tuple(m(n) for n in s.node_ids))
        for s in model.shell_elements
    ]
    model.solid_elements = [
        replace(s, node_ids=tuple(m(n) for n in s.node_ids))
        for s in model.solid_elements
    ]
    model.spring_elements = [
        replace(s, node_a=m(s.node_a), node_b=m(s.node_b))
        for s in model.spring_elements
    ]
    model.tension_only_elements = [
        replace(t, node_a=m(t.node_a), node_b=m(t.node_b))
        for t in model.tension_only_elements
    ]
    supports: dict[str, SupportCondition] = {}
    for s in model.supports:
        s2 = replace(s, node_id=m(s.node_id))
        supports[s2.node_id] = (
            supports[s2.node_id].merged(s2) if s2.node_id in supports else s2
        )
    model.supports = list(supports.values())
    for case in model.load_cases.values():
        case.nodal_loads = [
            replace(load, node_id=m(load.node_id)) for load in case.nodal_loads
        ]
    return remap


def _redistribute_element_loads(
    model: AnalysisModel, pieces: dict[str, list[str]]
) -> None:
    """Element loads on a split beam move to each of its pieces (same w)."""
    if not pieces:
        return
    for case in model.load_cases.values():
        if not case.element_loads:
            continue
        out = []
        for eload in case.element_loads:
            for pid in pieces.get(eload.element_id, [eload.element_id]):
                out.append(replace(eload, element_id=pid))
        case.element_loads = out


def _interior_param(a: Node, b: Node, p: Node, tol: float) -> float | None:
    """Distance ratio t in (0, 1) when ``p`` lies on segment a-b (not at an end)."""
    ab = (b.x - a.x, b.y - a.y, b.z - a.z)
    ap = (p.x - a.x, p.y - a.y, p.z - a.z)
    length2 = ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2
    if length2 <= 0:
        return None
    t = (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / length2
    length = math.sqrt(length2)
    if t * length <= tol or (1 - t) * length <= tol:
        return None
    closest = (a.x + t * ab[0], a.y + t * ab[1], a.z + t * ab[2])
    if math.dist(closest, (p.x, p.y, p.z)) > tol:
        return None
    return t


def split_beams_at_nodes(model: AnalysisModel, tol: float = DEFAULT_TOLERANCE) -> int:
    """Split every beam at the nodes lying on its span (T-junctions).

    Pieces are named ``<id>__0``, ``<id>__1``…; material, section and
    orientation are kept. Returns the number of beams split.
    """
    out = []
    split = 0
    pieces: dict[str, list[str]] = {}
    nodes = list(model.nodes.values())
    for beam in model.beam_elements:
        a, b = model.nodes[beam.start_node_id], model.nodes[beam.end_node_id]
        inner = []
        for p in nodes:
            if p.id in (a.id, b.id):
                continue
            t = _interior_param(a, b, p, tol)
            if t is not None:
                inner.append((t, p.id))
        if not inner:
            out.append(beam)
            continue
        split += 1
        chain = [a.id] + [nid for _, nid in sorted(inner)] + [b.id]
        pieces[beam.id] = [f"{beam.id}__{k}" for k in range(len(chain) - 1)]
        last = len(chain) - 2
        for k in range(len(chain) - 1):
            out.append(
                replace(
                    beam,
                    id=f"{beam.id}__{k}",
                    start_node_id=chain[k],
                    end_node_id=chain[k + 1],
                    release_start=beam.release_start and k == 0,
                    release_end=beam.release_end and k == last,
                )
            )
    model.beam_elements = out
    _redistribute_element_loads(model, pieces)
    return split


def connect(model: AnalysisModel, tol: float = DEFAULT_TOLERANCE) -> AnalysisModel:
    """Merge coincident nodes, then split beams at the nodes on their span."""
    merge_coincident_nodes(model, tol)
    split_beams_at_nodes(model, tol)
    return model


def subdivide_beams(
    model: AnalysisModel, segments: int, element_ids: list[str] | None = None
) -> None:
    """Split beams into ``segments`` equal pieces (smoother deformed shapes,
    more result points; element loads follow the pieces). New nodes are
    ``<id>__n<k>``."""
    if segments < 1:
        raise ValueError("subdivide_beams: segments must be >= 1")
    if segments == 1:
        return
    wanted = set(element_ids) if element_ids is not None else None
    out = []
    pieces: dict[str, list[str]] = {}
    for beam in model.beam_elements:
        if wanted is not None and beam.id not in wanted:
            out.append(beam)
            continue
        a, b = model.nodes[beam.start_node_id], model.nodes[beam.end_node_id]
        chain = [a.id]
        for k in range(1, segments):
            t = k / segments
            nid = f"{beam.id}__n{k}"
            model.add_node(
                Node(
                    id=nid,
                    x=a.x + t * (b.x - a.x),
                    y=a.y + t * (b.y - a.y),
                    z=a.z + t * (b.z - a.z),
                )
            )
            chain.append(nid)
        chain.append(b.id)
        pieces[beam.id] = [f"{beam.id}__{k}" for k in range(segments)]
        for k in range(segments):
            out.append(
                replace(
                    beam,
                    id=f"{beam.id}__{k}",
                    start_node_id=chain[k],
                    end_node_id=chain[k + 1],
                    release_start=beam.release_start and k == 0,
                    release_end=beam.release_end and k == segments - 1,
                )
            )
    model.beam_elements = out
    _redistribute_element_loads(model, pieces)


def elements_of(model: AnalysisModel, member_id: str) -> list[str]:
    """Ids of the beam elements a member became (itself, or its split pieces)."""
    return [
        b.id
        for b in model.beam_elements
        if b.id == member_id or b.id.startswith(member_id + "__")
    ]


def add_line_load(
    model: AnalysisModel,
    load_case: str,
    element_ids: list[str],
    w: tuple[float, float, float],
    *,
    lumped: bool = False,
) -> None:
    """A uniform line load ``w`` (N/m, global x / y / z) on beams.

    By default an :class:`ElementLoad` the backend solves exactly (fixed-end
    forces included: deflections and member moments do not depend on the
    mesh). ``lumped=True`` instead puts ``w·L/2`` on each end node (no
    fixed-end moments; converges as ~1/n² with subdivision)."""
    case = model.load_cases.get(load_case)
    if case is None:
        case = LoadCase(name=load_case)
        model.add_load_case(case)
    by_id = {b.id: b for b in model.beam_elements}
    for eid in element_ids:
        if eid not in by_id:
            raise KeyError(f"add_line_load: unknown beam element '{eid}'")
        if not lumped:
            case.element_loads.append(
                ElementLoad(element_id=eid, wx=w[0], wy=w[1], wz=w[2])
            )
            continue
        beam = by_id[eid]
        a, b = model.nodes[beam.start_node_id], model.nodes[beam.end_node_id]
        half = math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) / 2.0
        for nid in (a.id, b.id):
            case.nodal_loads.append(
                NodalLoad(node_id=nid, fx=w[0] * half, fy=w[1] * half, fz=w[2] * half)
            )


def add_self_weight(
    model: AnalysisModel, load_case: str = "G", g: float = 9.81
) -> None:
    """Beam self weight (``ρ·A·g`` per metre, towards -Z) as element loads."""
    for beam in model.beam_elements:
        mat = model.materials[beam.material]
        sec = model.sections[beam.section]
        add_line_load(
            model, load_case, [beam.id], (0.0, 0.0, -mat.density * sec.area * g)
        )


def floating_nodes(model: AnalysisModel) -> list[str]:
    """Nodes with no element path to a support (why a solve goes singular)."""
    adj: dict[str, set[str]] = {nid: set() for nid in model.nodes}

    def link(a: str, b: str) -> None:
        if a in adj and b in adj and a != b:
            adj[a].add(b)
            adj[b].add(a)

    for b in model.beam_elements:
        link(b.start_node_id, b.end_node_id)
    for s in model.spring_elements:
        link(s.node_a, s.node_b)
    for t in model.tension_only_elements:
        link(t.node_a, t.node_b)
    for el in (*model.shell_elements, *model.solid_elements):
        for a, b in zip(el.node_ids, el.node_ids[1:]):
            link(a, b)
    seen = set()
    stack = [s.node_id for s in model.supports if s.node_id in adj]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack.extend(adj[n] - seen)
    return [nid for nid in model.nodes if nid not in seen]
