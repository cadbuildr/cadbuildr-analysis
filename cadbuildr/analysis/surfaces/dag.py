"""Read-only view of a serialized Foundation DAG.

Surface resolution works on the DAG a design serializes to (``show_dag``), not
on the Python objects that built it: the same DAG reaches every kernel and
every exporter, in any language.

    {"rootNodeId": id, "DAG": {id: {"type": int, "params": {...}, "deps": {...}}},
     "serializableNodes": {type name: int}}
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Tuple

__all__ = ["DagView", "dag_hash"]

_PART = "PartRoot"
_ASSEMBLY = "AssemblyRoot"


def dag_hash(dag: Dict[str, Any]) -> str:
    """Content hash of a serialized DAG: the key a geometry export is filed under."""
    canonical = json.dumps(dag, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


class DagView:
    def __init__(self, dag: Dict[str, Any]) -> None:
        self.data = dag
        self.root: str = dag["rootNodeId"]
        self.nodes: Dict[str, Dict[str, Any]] = dag["DAG"]
        names = {number: name for name, number in dag["serializableNodes"].items()}
        self._type = {nid: names[node["type"]] for nid, node in self.nodes.items()}

    def type(self, nid: str) -> str:
        return self._type[nid]

    def dep(self, nid: str, key: str) -> Optional[str]:
        ref = (self.nodes[nid].get("deps") or {}).get(key)
        return ref if isinstance(ref, str) else None

    def deps(self, nid: str, key: str) -> List[str]:
        ref = (self.nodes[nid].get("deps") or {}).get(key)
        if isinstance(ref, str):
            return [ref]
        return [r for r in (ref or []) if isinstance(r, str)]

    def param(self, nid: str, key: str, default: Any = None) -> Any:
        return (self.nodes[nid].get("params") or {}).get(key, default)

    def value(self, nid: str, key: str, default: Any = None) -> Any:
        """A field's plain value: the ``value`` of the parameter node it points
        to, or the field itself when it is stored inline (enums)."""
        ref = self.dep(nid, key)
        value = (
            self.param(ref, "value", default)
            if ref is not None
            else self.param(nid, key, default)
        )
        # An in-memory DAG holds enum members; a DAG read back from JSON, their names.
        return value.value if isinstance(value, Enum) else value

    def frame(self, nid: str) -> SimpleNamespace:
        """A ``Frame`` node as the object ``_frame_world_transform`` reads."""
        parent = self.dep(nid, "top_frame")
        return SimpleNamespace(
            position=self.param(nid, "position"),
            quaternion=self.param(nid, "quaternion"),
            top_frame=self.frame(parent) if parent else None,
        )

    def all_deps(self, nid: str) -> List[str]:
        out: List[str] = []
        for ref in (self.nodes[nid].get("deps") or {}).values():
            if isinstance(ref, str):
                out.append(ref)
            elif isinstance(ref, (list, tuple)):
                out.extend(r for r in ref if isinstance(r, str))
        return out

    def components(self) -> Iterator[Tuple[str, str]]:
        """``(path, node id)`` of every part and sub-assembly, depth first from
        the root.

        The path is the chain of component names below the root assembly
        (``enclosure/fan``); a root part is just its name. Siblings that share
        a name get ``#2``, ``#3``... in the order they were added."""

        def walk(nid: str, prefix: str) -> Iterator[Tuple[str, str]]:
            seen: Dict[str, int] = {}
            for child in self.deps(nid, "components"):
                name = str(self.value(child, "name", self.type(child)))
                seen[name] = seen.get(name, 0) + 1
                label = name if seen[name] == 1 else f"{name}#{seen[name]}"
                path = f"{prefix}/{label}" if prefix else label
                yield path, child
                if self.type(child) == _ASSEMBLY:
                    yield from walk(child, path)

        if self.type(self.root) == _PART:
            yield str(self.value(self.root, "name", "part")), self.root
        elif self.type(self.root) == _ASSEMBLY:
            yield from walk(self.root, "")

    def parts(self) -> Iterator[Tuple[str, str]]:
        """The parts among :meth:`components`."""
        return ((p, nid) for p, nid in self.components() if self.type(nid) == _PART)

    def closure(self, roots: List[str]) -> List[str]:
        """Ids of ``roots`` and of every node they are built from, not
        descending into other parts."""
        seen: List[str] = []
        marked = set()
        stack = list(reversed(roots))
        while stack:
            nid = stack.pop()
            if nid in marked or nid not in self.nodes:
                continue
            marked.add(nid)
            if self.type(nid) in (_PART, _ASSEMBLY):
                continue
            seen.append(nid)
            stack.extend(self.all_deps(nid))
        return seen

    def features_of(self, part_id: str) -> List[str]:
        """Ids of every node a part's operations are built from (the features
        themselves and their inputs), not descending into other parts."""
        return self.closure(self.deps(part_id, "operations"))

    def operation_of(self, part_id: str, feature: str) -> Optional[str]:
        """The operation of the part that brings ``feature`` into its body:
        the feature itself, or the one built from it (a pattern of it)."""
        for operation in self.deps(part_id, "operations"):
            if feature in self.closure([operation]):
                return operation
        return None
