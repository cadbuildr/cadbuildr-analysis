from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class BeamElement:
    """A 3D elastic beam between two nodes.

    ``orientation`` is the section's depth direction (the vector the
    backend's local z / ``vecxz`` follows). ``SectionModel.iy`` resists
    bending in that direction (the strong axis of a beam on edge). ``None``
    keeps the historical choice: global +Z for non-vertical members, global
    +Y for vertical ones.

    ``release_start`` / ``release_end`` pin that end: both bending moments
    (``My``, ``Mz``) are released, axial / shear / torsion stay continuous —
    a simple (shear) connection such as a fin plate or a joist hanger.
    """

    id: str
    start_node_id: str
    end_node_id: str
    material: str
    section: str
    orientation: Optional[Vec3] = None
    release_start: bool = False
    release_end: bool = False


@dataclass(frozen=True)
class ShellElement:
    id: str
    node_ids: tuple[str, ...]
    material: str
    thickness: float


@dataclass(frozen=True)
class SolidElement:
    """An 8-node brick: bottom face then top face, both counter-clockwise."""

    id: str
    node_ids: tuple[str, ...]
    material: str


@dataclass(frozen=True)
class SpringElement:
    id: str
    node_a: str
    node_b: str
    kx: float = 0.0
    ky: float = 0.0
    kz: float = 0.0


@dataclass(frozen=True)
class TensionOnlyElement:
    id: str
    node_a: str
    node_b: str
    stiffness: float
    behavior: Literal["tension_only"] = "tension_only"
