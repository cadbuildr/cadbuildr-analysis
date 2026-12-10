from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SupportCondition:
    """Restrained degrees of freedom at one node (``True`` = fixed).

    Translations ``ux/uy/uz`` and rotations ``rx/ry/rz``. Rotations default to
    fixed, which is what the original backend always applied, so existing
    models keep their behaviour; use :meth:`pinned` for a hinge.
    """

    node_id: str
    ux: bool = True
    uy: bool = True
    uz: bool = True
    rx: bool = True
    ry: bool = True
    rz: bool = True

    @classmethod
    def fixed(cls, node_id: str) -> "SupportCondition":
        """All six degrees of freedom restrained (a moment / encastre base)."""
        return cls(node_id=node_id)

    @classmethod
    def pinned(cls, node_id: str, free: str = "xy") -> "SupportCondition":
        """Translations restrained, the rotations about the axes in ``free``
        released (a hinge).

        The default ``"xy"`` suits a column base: rotation about the vertical
        (the column's torsion) stays restrained so a single pinned column is
        not a mechanism about its own axis. A beam along X resting on a pin
        uses ``free="y"`` (its torsion ``rx`` held).
        """
        bad = set(free) - set("xyz")
        if bad:
            raise ValueError(f"pinned: free must only contain x, y, z (got {free!r})")
        return cls(
            node_id=node_id, rx="x" not in free, ry="y" not in free, rz="z" not in free
        )

    @property
    def fixity(self) -> tuple[int, int, int, int, int, int]:
        return (
            int(self.ux),
            int(self.uy),
            int(self.uz),
            int(self.rx),
            int(self.ry),
            int(self.rz),
        )

    def merged(self, other: "SupportCondition") -> "SupportCondition":
        """Union of two conditions on the same node (a DOF fixed by either)."""
        return SupportCondition(
            node_id=self.node_id,
            ux=self.ux or other.ux,
            uy=self.uy or other.uy,
            uz=self.uz or other.uz,
            rx=self.rx or other.rx,
            ry=self.ry or other.ry,
            rz=self.rz or other.rz,
        )
