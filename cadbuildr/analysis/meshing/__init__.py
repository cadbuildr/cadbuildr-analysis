"""Volume meshes whose boundary facets keep the interface names of the design
(see README "Meshes with named boundaries")::

    report = resolve_surfaces(part).check()
    mesh = mesh_body(report.bodies["bracket"], size=3.0, dag_hash=report.dag_hash)
    write_mesh(mesh, "bracket.inp")        # also .msh, .su2, .bdf, .vtu
"""

from .formats import FORMATS, write_mesh
from .tagged import MeshInputError, TaggedMesh
from .volume import GmshUnavailableError, mesh_body

__all__ = [
    "FORMATS",
    "GmshUnavailableError",
    "MeshInputError",
    "TaggedMesh",
    "mesh_body",
    "write_mesh",
]
