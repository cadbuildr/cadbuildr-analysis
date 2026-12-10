"""Write resolved surfaces as named patches a mesher or solver reads directly.

One file per part and per format, all carrying the same patch names:

- ``stl``: ASCII STL with one ``solid <patch>`` block per patch, the form
  OpenFOAM's snappyHexMesh (and cfMesh, Gmsh's STL reader...) takes as named
  regions of one closed surface;
- ``msh``: Gmsh volume mesh with one physical group per patch and one for the
  region (:mod:`.msh`);
- ``step``: a solid whose faces are named after their patch (:mod:`.step`).

Next to them, ``patches.json`` records what each patch is, how its surface
resolved and its mesh controls, keyed by the hash of the DAG it was built from.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .msh import write_msh
from .resolve import SurfaceReport
from .step import write_step

__all__ = ["MeshControl", "write_patches"]

MM_TO_M = 1e-3


@dataclass(frozen=True)
class MeshControl:
    """Mesh controls of one patch, or of a whole part. Lengths in mm."""

    size: Optional[float] = None  # target element size
    layers: int = 0  # boundary layers grown from the patch
    first_layer: Optional[float] = None  # thickness of the first one
    growth: float = 1.2  # thickness ratio of one layer to the previous


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_") or "patch"


def _stl_block(name: str, triangles: np.ndarray) -> List[str]:
    lines = [f"solid {name}"]
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    length = np.linalg.norm(cross, axis=1)
    normals = np.divide(
        cross, length[:, None], out=np.zeros_like(cross), where=length[:, None] > 0
    )
    for tri, n in zip(triangles, normals):
        lines.append(f" facet normal {n[0]:.9e} {n[1]:.9e} {n[2]:.9e}")
        lines.append("  outer loop")
        lines.extend(f"   vertex {p[0]:.9e} {p[1]:.9e} {p[2]:.9e}" for p in tri)
        lines.append("  endloop")
        lines.append(" endfacet")
    lines.append(f"endsolid {name}")
    return lines


def write_patches(
    report: SurfaceReport,
    out_dir: Any,
    *,
    scale: float = MM_TO_M,
    formats: Sequence[str] = ("stl",),
    controls: Optional[Mapping[str, MeshControl]] = None,
    step_prefix: str = "",
) -> Dict[str, Any]:
    """Write one ``<part>.<format>`` per part and format, and ``patches.json``,
    into ``out_dir``; return the manifest. Refuses a report with unresolved
    surfaces (:class:`~.resolve.UnresolvedSurfacesError`).

    ``stl`` and ``msh`` coordinates are times ``scale`` (metres by default);
    ``step`` declares millimetres. ``controls`` maps a patch (``"duct.inlet"``,
    ``"duct.walls"``) or a part (``"duct"``) to its :class:`MeshControl`. They
    are written with each patch; ``msh`` meshes to the sizes and leaves
    boundary layers to the solver's mesher. ``step_prefix`` goes before each
    face name (``"NS_"`` for SimScale)."""
    report.check()
    unknown = set(formats) - {"stl", "msh", "step"}
    if unknown:
        raise ValueError(f"unknown patch formats: {sorted(unknown)}")
    controls = controls or {}
    known = {
        key
        for path, body in report.bodies.items()
        for key in [path, *(f"{path}.{name}" for name in body.names)]
    }
    if set(controls) - known:
        raise ValueError(
            f"mesh controls for unknown patches or parts: {sorted(set(controls) - known)}"
        )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    by_name = {s.name: s for s in report.surfaces}
    manifest: Dict[str, Any] = {
        "dag_hash": report.dag_hash,
        "length_unit": "m" if scale == MM_TO_M else f"mm x {scale}",
        "notes": list(report.notes),
        "parts": [],
    }

    def control(key: str) -> MeshControl:
        return controls.get(key, MeshControl())

    def scaled(c: MeshControl) -> Dict[str, Any]:
        if c == MeshControl():
            return {}
        lengths = ("size", "first_layer")
        return {
            **asdict(c),
            **{k: getattr(c, k) * scale for k in lengths if getattr(c, k)},
        }

    for path, body in report.bodies.items():
        files = {fmt: f"{_safe(path)}.{fmt}" for fmt in formats}
        names = [_safe(name) for name in body.names]
        meshing = [control(f"{path}.{name}") for name in body.names]
        whole = control(path)
        lines: List[str] = []
        patches = []
        for name, safe, mesh in zip(body.names, names, meshing):
            triangles = body.patch(name) * scale
            lines.extend(_stl_block(safe, triangles))
            cross = np.cross(
                triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
            )
            entry: Dict[str, Any] = {
                "patch": safe,
                "triangles": int(len(triangles)),
                "area": float(0.5 * np.linalg.norm(cross, axis=1).sum()),
            }
            surface = by_name.get(f"{path}.{name}")
            if surface is None:
                entry["kind"] = body.kinds.get(name, "remaining faces")
            else:
                entry.update(
                    kind="interface",
                    interface=surface.interface,
                    interface_type=surface.interface_type,
                    group=surface.group,
                    reference=surface.reference,
                    status=surface.status.value,
                    coverage=round(surface.coverage, 6),
                    pieces=surface.pieces,
                    outward_normal=surface.normal,
                )
            if scaled(mesh):
                entry["mesh"] = scaled(mesh)
            patches.append(entry)
        if "stl" in files:
            (out / files["stl"]).write_text("\n".join(lines) + "\n")
        if "msh" in files:
            write_msh(
                out / files["msh"],
                _safe(path),
                body,
                names,
                [mesh.size for mesh in meshing],
                whole.size,
                scale,
            )
            layered = [n for n, mesh in zip(names, meshing) if mesh.layers]
            if layered:
                manifest["notes"].append(
                    f"{files['msh']}: no boundary layers on {', '.join(layered)} "
                    "(the Gmsh export meshes to sizes only)"
                )
        if "step" in files:
            write_step(
                out / files["step"],
                _safe(path),
                body,
                [step_prefix + name for name in names],
            )
        part: Dict[str, Any] = {"part": path, "files": files, "patches": patches}
        if scaled(whole):
            part["mesh"] = scaled(whole)
        manifest["parts"].append(part)
    (out / "patches.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
