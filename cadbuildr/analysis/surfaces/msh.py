"""Gmsh carrier: a tetrahedral mesh of one body with a physical group per
patch and one for the region (``.msh``, read by DOLFINx, scikit-fem, Elmer and
CalculiX converters).

The geometry is the body's own triangles, cut into smooth faces along their
sharp edges and patch outlines; Gmsh re-meshes those faces and fills the
volume, and nothing is drawn again. Sizes apply to surfaces and to the volume;
boundary layers are not grown here.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np

from .resolve import BodyPatches
from .topology import faces, weld

__all__ = ["write_msh"]

# Triangles meeting at less than this stay in one face: a tessellated cylinder
# is one face, a box corner is an edge.
SMOOTH = np.radians(40.0)


def write_msh(
    file: Path,
    region: str,
    body: BodyPatches,
    names: List[str],
    sizes: List[Optional[float]],
    size: Optional[float],
    scale: float,
) -> None:
    """Mesh ``body`` and write it to ``file``. ``names`` and ``sizes`` (mm,
    None for no local size) go by patch; ``size`` bounds the whole mesh.
    Coordinates are written times ``scale``."""
    try:
        import gmsh
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "the msh format meshes with Gmsh: install cadbuildr-analysis[gmsh]"
        ) from exc
    points, tris = weld(body.triangles)
    face = faces(points, tris, body.labels, SMOOTH)
    count = int(face.max()) + 1
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        mesh = gmsh.model.mesh
        for f in range(count):
            gmsh.model.addDiscreteEntity(2, f + 1)
            if f == 0:  # all nodes at once; the other faces index into them
                mesh.addNodes(2, 1, range(1, len(points) + 1), points.ravel())
            mesh.addElementsByType(f + 1, 2, [], (tris[face == f] + 1).ravel())
        mesh.createTopology()
        mesh.createGeometry()
        loop = gmsh.model.geo.addSurfaceLoop(range(1, count + 1))
        volume = gmsh.model.geo.addVolume([loop])
        gmsh.model.geo.synchronize()
        gmsh.model.addPhysicalGroup(3, [volume], name=region)
        local = []
        for i, name in enumerate(names):
            tags = (np.unique(face[body.labels == i]) + 1).tolist()
            gmsh.model.addPhysicalGroup(2, tags, name=name)
            if sizes[i] is not None:
                local.append(mesh.field.add("Constant"))
                mesh.field.setNumbers(local[-1], "SurfacesList", tags)
                mesh.field.setNumber(local[-1], "VIn", sizes[i])
                mesh.field.setNumber(local[-1], "VOut", 1e22)
        if local:
            smallest = mesh.field.add("Min")
            mesh.field.setNumbers(smallest, "FieldsList", local)
            mesh.field.setAsBackgroundMesh(smallest)
        if size is not None:
            gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        mesh.generate(3)
        gmsh.option.setNumber("Mesh.ScalingFactor", scale)
        gmsh.write(str(file))
    finally:
        gmsh.finalize()
