"""The tetrahedra of a case, read back from the library's Gmsh export
(``write_patches(..., formats=("msh",))``): one physical group per patch."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np

from cadbuildr.analysis.surfaces import MeshControl, write_patches


@dataclass
class TetMesh:
    points: np.ndarray  # (n, 3), m
    tets: np.ndarray  # (m, 4) indices into points
    facets: Dict[str, np.ndarray]  # patch name -> (k, 3) boundary triangles


def tet_mesh(report, size_mm: float) -> TetMesh:
    """Mesh the one body of ``report`` to ``size_mm``."""
    import gmsh

    (part,) = report.bodies
    with tempfile.TemporaryDirectory() as tmp:
        manifest = write_patches(
            report, tmp, formats=("msh",), controls={part: MeshControl(size=size_mm)}
        )
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.open(str(Path(tmp) / manifest["parts"][0]["files"]["msh"]))
            mesh = gmsh.model.mesh
            tags, coords, _ = mesh.getNodes()
            index = np.zeros(int(tags.max()) + 1, dtype=np.int64)
            index[tags.astype(np.int64)] = np.arange(len(tags))
            facets = {
                gmsh.model.getPhysicalName(2, group): index[
                    np.concatenate(
                        [
                            mesh.getElementsByType(2, entity)[1]
                            for entity in gmsh.model.getEntitiesForPhysicalGroup(
                                2, group
                            )
                        ]
                    ).astype(np.int64)
                ].reshape(-1, 3)
                for _, group in gmsh.model.getPhysicalGroups(2)
            }
            tets = index[mesh.getElementsByType(4)[1].astype(np.int64)].reshape(-1, 4)
        finally:
            gmsh.finalize()
    return TetMesh(coords.reshape(-1, 3), tets, facets)
