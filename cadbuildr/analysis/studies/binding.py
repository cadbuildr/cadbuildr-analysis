"""Binding a study to one build of a design: the design-level gate."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from ..surfaces.dag import DagView
from ..surfaces.geometry import BuiltGeometry, CastironGeometry
from ..surfaces.resolve import ResolvedSurface, SurfaceReport, _as_dag, resolve_surfaces
from .study import Study, StudyError, _under

__all__ = ["StudyBinding", "Target", "bind"]


@dataclass
class Target:
    """One interface of the design a study key resolved to. ``surface`` is
    its resolved faces when the interface carries a surface reference."""

    part: str
    interface: str
    interface_type: str
    group: Optional[str]
    surface: Optional[ResolvedSurface]

    def named(self, key: str) -> bool:
        return key in (self.interface, self.group, f"{self.part}.{self.interface}")


@dataclass
class StudyBinding:
    study: Study
    surfaces: SurfaceReport
    interfaces: List[Target]
    materials: Dict[str, str]  # component path -> material name
    errors: List[str]

    def targets(self, key: str) -> List[Target]:
        return [t for t in self.interfaces if t.named(key)]

    def check(self) -> "StudyBinding":
        """Raise :class:`StudyError` unless the study can be meshed and solved."""
        if self.errors:
            raise StudyError(self.errors)
        return self

    # Cache keys. The geometry key is the hash of the whole design.
    @property
    def mesh_key(self) -> str:
        patches = {path: body.names for path, body in self.surfaces.bodies.items()}
        return _key(self.surfaces.dag_hash, patches, self.study.mesh)

    @property
    def result_key(self) -> str:
        return _key(self.mesh_key, self.study.to_dict())


def _key(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _open_edges(body: np.ndarray) -> int:
    """Edges of a triangle mesh not shared by exactly two triangles."""
    _, vertex = np.unique(body.reshape(-1, 3), axis=0, return_inverse=True)
    tri = vertex.reshape(-1, 3)
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]))
    return int((np.unique(edges, axis=0, return_counts=True)[1] != 2).sum())


def bind(
    study: Study, design: Any, geometry: Optional[BuiltGeometry] = None
) -> StudyBinding:
    """Bind ``study`` to ``design`` (a Part, an Assembly or a serialized DAG)
    as built by ``geometry`` (castiron when not given), and collect every
    reason it cannot run: surfaces that do not resolve, conditions and mesh
    controls naming nothing, required interfaces left without a condition,
    components without a material, bodies that are not closed."""
    data = _as_dag(design)
    dag = DagView(data)
    geometry = geometry or CastironGeometry(data)
    report = resolve_surfaces(data, geometry)
    resolved = {s.name: s for s in report.surfaces}
    kind = type(study).__name__
    errors = list(report.errors)
    parts = dict(dag.parts())

    interfaces: List[Target] = []
    for path, part_id in parts.items():
        for iface in dag.deps(part_id, "interfaces"):
            name = str(dag.value(dag.dep(iface, "anchor"), "name", "?"))
            interfaces.append(
                Target(
                    part=path,
                    interface=name,
                    interface_type=str(dag.value(iface, "type", "")),
                    group=dag.value(iface, "group"),
                    surface=resolved.get(f"{path}.{name}"),
                )
            )
    binding = StudyBinding(study, report, interfaces, {}, errors)
    known = ", ".join(sorted({t.interface for t in interfaces})) or "<none>"

    conditioned = [key for name in study.CONDITIONS for key in getattr(study, name)]
    for key in conditioned:
        if not binding.targets(key):
            errors.append(
                f"condition '{key}': no interface or group of that name (the design has: {known})"
            )
    for target in interfaces:
        if target.interface_type in study.REQUIRED and not any(
            target.named(key) for key in conditioned
        ):
            errors.append(
                f"{target.part}.{target.interface}: {target.interface_type} "
                f"with no condition in this {kind}"
            )

    for key in study.materials:
        if not any(_under(path, key) for path in parts):
            errors.append(f"materials '{key}': no component at that path")
    for key in study.mesh:
        if not binding.targets(key) and not any(_under(path, key) for path in parts):
            errors.append(
                f"mesh '{key}': no interface, group or component of that name"
            )

    for path, part_id in parts.items():
        material = dag.dep(part_id, "material")
        name = dag.value(material, "name", "default") if material else "default"
        # The longest matching study path wins over the component's own material.
        for key in sorted(study.materials, key=len):
            if _under(path, key):
                name = study.materials[key]
        if name == "default":
            errors.append(
                f"{path}: no material (set one on the component or in the study's materials)"
            )
        else:
            binding.materials[path] = name
        body = geometry.body(part_id)
        if body is None or len(body) == 0:
            errors.append(f"{path}: no body")
        elif open_edges := _open_edges(body):
            errors.append(f"{path}: the body is not closed ({open_edges} open edges)")
    return binding
