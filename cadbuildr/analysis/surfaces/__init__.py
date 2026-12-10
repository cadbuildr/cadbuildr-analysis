"""Named surfaces of a design, resolved on its built bodies and exported as
patches (see README "Named surfaces")::

    report = resolve_surfaces(part).check()      # raises before any solver runs
    write_patches(report, "case/constant/triSurface")

Derived from the same build (README "Derived regions")::

    air = fluid_region(enclosure).check()        # the cavity, closed at its openings
    pairs = contact_pairs(enclosure)             # cpu|heatsink ...
"""

from .dag import DagView, dag_hash
from .geometry import BuiltGeometry, CastironGeometry, KernelUnavailableError
from .interfaces import (
    HeatSource,
    LoadFace,
    Opening,
    Support,
    SymmetryPlane,
    WettedFace,
    add_cap_interface,
)
from .patches import MeshControl, write_patches
from .regions import (
    OPENING_TYPES,
    ContactPair,
    RotatingZone,
    contact_pairs,
    fluid_region,
    rotating_zones,
)
from .resolve import (
    BodyPatches,
    ResolvedSurface,
    SurfaceReport,
    SurfaceStatus,
    UnresolvedSurfacesError,
    resolve_surfaces,
)

__all__ = [
    "BodyPatches",
    "BuiltGeometry",
    "CastironGeometry",
    "ContactPair",
    "DagView",
    "HeatSource",
    "KernelUnavailableError",
    "LoadFace",
    "MeshControl",
    "OPENING_TYPES",
    "Opening",
    "ResolvedSurface",
    "RotatingZone",
    "SurfaceReport",
    "Support",
    "SurfaceStatus",
    "SymmetryPlane",
    "UnresolvedSurfacesError",
    "WettedFace",
    "add_cap_interface",
    "contact_pairs",
    "dag_hash",
    "fluid_region",
    "resolve_surfaces",
    "rotating_zones",
    "write_patches",
]
