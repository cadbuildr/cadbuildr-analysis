from __future__ import annotations

import math
from typing import Literal

from ..core.analysis_model import AnalysisModel
from ..core.results import StaticResult

Plane = Literal["xy", "xz", "yz"]


def build_deformed_node_map(
    model: AnalysisModel,
    result: StaticResult,
    *,
    scale: float = 1.0,
) -> dict[str, tuple[float, float, float]]:
    deformed: dict[str, tuple[float, float, float]] = {}
    for node_id, node in model.nodes.items():
        ux, uy, uz = result.displacements_by_node.get(node_id, (0.0, 0.0, 0.0))
        deformed[node_id] = (
            node.x + ux * scale,
            node.y + uy * scale,
            node.z + uz * scale,
        )
    return deformed


def displacement_magnitudes(result: StaticResult) -> dict[str, float]:
    return {
        node_id: math.sqrt(ux * ux + uy * uy + uz * uz)
        for node_id, (ux, uy, uz) in result.displacements_by_node.items()
    }


def plot_deformation_overlay_2d(
    model: AnalysisModel,
    result: StaticResult,
    *,
    scale: float = 1.0,
    plane: Plane = "xz",
    title: str = "Undeformed vs Deformed Shape",
):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for plotting. Install with viz extra."
        ) from exc

    deformed = build_deformed_node_map(model, result, scale=scale)
    axis_map = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
    a_idx, b_idx = axis_map[plane]

    def _pick(point: tuple[float, float, float]) -> tuple[float, float]:
        return (point[a_idx], point[b_idx])

    fig, ax = plt.subplots(figsize=(8, 4))

    for beam in model.beam_elements:
        n1 = model.nodes[beam.start_node_id]
        n2 = model.nodes[beam.end_node_id]
        u1 = _pick((n1.x, n1.y, n1.z))
        u2 = _pick((n2.x, n2.y, n2.z))
        d1 = _pick(deformed[beam.start_node_id])
        d2 = _pick(deformed[beam.end_node_id])
        ax.plot(
            [u1[0], u2[0]],
            [u1[1], u2[1]],
            "--",
            color="0.65",
            linewidth=1.5,
            label="undeformed",
        )
        ax.plot(
            [d1[0], d2[0]],
            [d1[1], d2[1]],
            "-",
            color="#1f77b4",
            linewidth=2.0,
            label="deformed",
        )

    ax.set_title(title)
    ax.set_xlabel(plane[0])
    ax.set_ylabel(plane[1])
    ax.axis("equal")

    # Keep unique legend entries only.
    handles, labels = ax.get_legend_handles_labels()
    dedup: dict[str, object] = {}
    for h, l in zip(handles, labels):
        dedup[l] = h
    ax.legend(dedup.values(), dedup.keys(), loc="best")

    return fig, ax
