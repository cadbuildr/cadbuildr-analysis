from __future__ import annotations

from dataclasses import dataclass, field

# Order of the 6 local end forces of a beam element, repeated for the start
# then the end node in ``StaticResult.element_forces_by_id``.
BEAM_FORCE_COMPONENTS = ("N", "Vy", "Vz", "T", "My", "Mz")


@dataclass
class StaticResult:
    """Linear static results in model units (SI: m, N, N·m).

    ``element_forces_by_id`` holds each beam's 12 local end forces
    ``(N, Vy, Vz, T, My, Mz)`` at the start then the end node, as the backend
    reports them (the forces the nodes apply to the element).
    """

    displacements_by_node: dict[str, tuple[float, float, float]] = field(
        default_factory=dict
    )
    reactions_by_node: dict[str, tuple[float, float, float]] = field(
        default_factory=dict
    )
    element_forces_by_id: dict[str, tuple[float, ...]] = field(default_factory=dict)
    load_case: str | None = None

    def max_displacement(self) -> tuple[str, float]:
        """``(node id, magnitude)`` of the largest translation."""
        if not self.displacements_by_node:
            raise ValueError("result has no displacements")
        node_id, (ux, uy, uz) = max(
            self.displacements_by_node.items(),
            key=lambda kv: kv[1][0] ** 2 + kv[1][1] ** 2 + kv[1][2] ** 2,
        )
        return node_id, (ux * ux + uy * uy + uz * uz) ** 0.5

    def max_abs_moment(self, element_id: str) -> float:
        """Largest ``|My|`` or ``|Mz|`` at either end of one beam element."""
        f = self.element_forces_by_id[element_id]
        return max(abs(f[4]), abs(f[5]), abs(f[10]), abs(f[11]))

    def max_abs_axial(self, element_id: str) -> float:
        f = self.element_forces_by_id[element_id]
        return max(abs(f[0]), abs(f[6]))
