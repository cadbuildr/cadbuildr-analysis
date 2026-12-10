"""The analysis representation of a design: its DAG with features dropped.

Threads, engraved text, small fillets, chamfers and holes cost mesh and solve
time and rarely change a result. A feature tree can leave them out before the
kernel runs, where a classical chain removes them from the built geometry.
:func:`defeature` returns the same serialized DAG without the features a
:class:`DefeaturePolicy` names, and reports what it dropped.

Node ids are content hashes of the original design: a node whose inputs
changed keeps its id here, so use the ids as keys, not as hashes.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..surfaces.dag import DagView

__all__ = ["DefeaturePolicy", "Defeatured", "defeature"]

_TEXT = ("Text", "TextOnPath")


@dataclass(frozen=True)
class DefeaturePolicy:
    """Which features to drop. Sizes are in mm; 0 keeps every feature of that kind."""

    threads: bool = True
    text: bool = True
    fillets_below: float = 0.0  # radius
    chamfers_below: float = 0.0  # setback
    holes_below: float = 0.0  # diameter

    def reason(self, dag: DagView, nid: str) -> Optional[str]:
        """Why this node is dropped, or None to keep it."""
        kind = dag.type(nid)
        if kind == "Thread":
            return "thread" if self.threads else None
        profiles = [*dag.deps(nid, "shape"), *dag.deps(nid, "profile")]
        if self.text and any(dag.type(p) in _TEXT for p in profiles):
            return "text"
        for name, limit in (
            ("Fillet", self.fillets_below),
            ("Chamfer", self.chamfers_below),
        ):
            if kind == name and float(dag.value(nid, "radius")) < limit:
                return f"{name.lower()} below {limit:g} mm"
        cuts = kind == "SheetMetalCut" or (
            kind == "Extrusion" and dag.value(nid, "cut")
        )
        if (
            cuts
            and profiles
            and all(
                dag.type(p) == "Circle"
                and 2 * float(dag.value(p, "radius")) < self.holes_below
                for p in profiles
            )
        ):
            return f"hole below {self.holes_below:g} mm"
        return None


@dataclass
class Defeatured:
    dag: Dict[str, Any]
    dropped: List[Tuple[str, str]] = field(
        default_factory=list
    )  # (feature type, reason)
    lost_surfaces: List[str] = field(default_factory=list)  # interface names


def defeature(design: Any, policy: DefeaturePolicy = DefeaturePolicy()) -> Defeatured:
    """``design`` (a Part, an Assembly or a serialized DAG) without the features
    ``policy`` drops.

    A dropped modifier (a fillet, a sheet-metal cut) is replaced by the body it
    modified. A feature built on a dropped one (a pattern of small holes) goes
    with it. An interface whose surface was on a dropped feature keeps its
    anchor, loses the surface and is listed in ``lost_surfaces``.
    """
    from ..surfaces.resolve import _as_dag

    out = Defeatured(dag=copy.deepcopy(_as_dag(design)))
    dag = DagView(out.dag)
    # What takes a dropped node's place: the body it modified, or nothing.
    gone: Dict[str, Optional[str]] = {}
    for nid in dag.nodes:
        reason = policy.reason(dag, nid)
        if reason:
            out.dropped.append((dag.type(nid), reason))
            gone[nid] = dag.dep(nid, "solid") or dag.dep(nid, "body")

    def stand_in(ref: Optional[str]) -> Optional[str]:
        while ref in gone:
            ref = gone[ref]
        return ref

    changed = True
    while changed:
        changed = False
        for nid, node in dag.nodes.items():
            deps = node.get("deps") or {}
            for key, ref in list(deps.items() if nid not in gone else ()):
                if isinstance(ref, list):
                    kept = [stand_in(r) for r in ref]
                    deps[key] = list(dict.fromkeys(r for r in kept if r))
                elif stand_in(ref):
                    deps[key] = stand_in(ref)
                elif dag.type(nid) == "Interface":
                    del deps[key]
                    out.lost_surfaces.append(
                        str(dag.value(dag.dep(nid, "anchor"), "name"))
                    )
                else:  # built on a dropped feature: it goes too
                    gone[nid] = None
                    changed = True
    for nid in gone:
        del dag.nodes[nid]
    return out
