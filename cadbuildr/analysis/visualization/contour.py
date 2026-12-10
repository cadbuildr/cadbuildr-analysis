from __future__ import annotations

import numpy as np


def plot_surface_deformation_contour(
    points_xyz: np.ndarray,
    triangles: np.ndarray,
    displacement_magnitude: np.ndarray,
    *,
    displacement_vector: np.ndarray | None = None,
    deformation_scale: float = 1.0,
    title: str = "Total Deformation",
):
    try:
        import matplotlib.pyplot as plt
        from matplotlib import cm
        from matplotlib.colors import Normalize
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for contour plotting. Install with viz extra."
        ) from exc

    points = np.asarray(points_xyz, dtype=float)
    tris = np.asarray(triangles, dtype=int)
    umag = np.asarray(displacement_magnitude, dtype=float)

    if displacement_vector is None:
        plot_points = points
    else:
        disp_vec = np.asarray(displacement_vector, dtype=float)
        plot_points = points + disp_vec * deformation_scale

    face_vertices = plot_points[tris]
    face_values = umag[tris].mean(axis=1)

    vmax = float(umag.max()) if float(umag.max()) > 0.0 else 1.0
    norm = Normalize(vmin=float(umag.min()), vmax=vmax)
    cmap = cm.get_cmap("turbo")
    face_colors = cmap(norm(face_values))

    fig = plt.figure(figsize=(11, 5.6))
    ax = fig.add_subplot(111, projection="3d")
    poly = Poly3DCollection(
        face_vertices,
        facecolors=face_colors,
        linewidths=0.05,
        edgecolors=(0.1, 0.1, 0.1, 0.15),
        alpha=0.98,
    )
    ax.add_collection3d(poly)

    mins = plot_points.min(axis=0)
    maxs = plot_points.max(axis=0)
    spans = np.maximum(maxs - mins, 1e-9)
    max_span = spans.max()
    centers = 0.5 * (mins + maxs)
    ax.set_xlim(centers[0] - max_span / 2.0, centers[0] + max_span / 2.0)
    ax.set_ylim(centers[1] - max_span / 2.0, centers[1] + max_span / 2.0)
    ax.set_zlim(centers[2] - max_span / 2.0, centers[2] + max_span / 2.0)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title)
    ax.view_init(elev=23, azim=-44)

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label("Total deformation magnitude")

    min_idx = int(np.argmin(umag))
    max_idx = int(np.argmax(umag))
    min_p = plot_points[min_idx]
    max_p = plot_points[max_idx]
    ax.text(min_p[0], min_p[1], min_p[2], "Min", color="white", fontsize=9)
    ax.text(max_p[0], max_p[1], max_p[2], "Max", color="white", fontsize=9)

    return fig, ax
