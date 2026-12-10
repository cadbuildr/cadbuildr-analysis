"""Draw a solver field in the CADbuildr viewer, as coloured bands.

The viewer shows one colour per mesh and has no colour maps yet, so a field
is shown as geometry: the field is sampled on a plane through the body, the
samples are grouped into bands, and each band becomes a part made of thin
rectangular slabs, painted with one step of the CADbuildr brand orange
scale. The output is a
Foundation script that runs with the published Foundation API.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from cadbuildr.analysis.meshing import TaggedMesh

# Brand orange scale, light to dark (orange 100 ... 900).
RAMP = [
    "#FFEDD5",
    "#FED7AA",
    "#FDBA74",
    "#FB923C",
    "#E87724",
    "#F97316",
    "#EA580C",
    "#C2410C",
    "#9C340A",
]


def sample(mesh: TaggedMesh, values: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Linear interpolation of a nodal field at ``points`` (m), NaN outside
    the body: each point is located in a tetrahedron by its barycentric
    coordinates."""
    from scipy.spatial import cKDTree

    corners = mesh.points[mesh.tets]
    tree = cKDTree(corners.mean(axis=1))
    out = np.full(len(points), np.nan)
    _, near = tree.query(points, k=min(24, len(mesh.tets)))
    for i, (p, candidates) in enumerate(zip(points, near)):
        for t in candidates:
            a, b, c, d = corners[t]
            m = np.column_stack([b - a, c - a, d - a])
            try:
                w = np.linalg.solve(m, p - a)
            except np.linalg.LinAlgError:
                continue
            weights = np.array([1 - w.sum(), *w])
            if weights.min() >= -1e-9:
                out[i] = weights @ values[mesh.tets[t]]
                break
    return out


def bands(
    mesh: TaggedMesh,
    values: np.ndarray,
    *,
    z: float,
    cell: float,
    levels: Sequence[float],
) -> List[List[Tuple[float, float, float, float]]]:
    """Rectangles ``(x0, y0, x1, y1)`` in mm per band on the plane ``z`` (m),
    from a grid of ``cell`` (m); band ``k`` holds values in
    ``[levels[k], levels[k+1])``. Runs of equal band along a row are merged."""
    lo, hi = mesh.points.min(axis=0), mesh.points.max(axis=0)
    xs = np.arange(lo[0] + cell / 2, hi[0], cell)
    ys = np.arange(lo[1] + cell / 2, hi[1], cell)
    grid = np.array([(x, y, z) for y in ys for x in xs])
    field = sample(mesh, values, grid).reshape(len(ys), len(xs))
    band = np.digitize(field, levels[1:-1])
    out: List[List[Tuple[float, float, float, float]]] = [
        [] for _ in range(len(levels) - 1)
    ]
    for j, y in enumerate(ys):
        i = 0
        while i < len(xs):
            if np.isnan(field[j, i]):
                i += 1
                continue
            k, start = band[j, i], i
            while i < len(xs) and not np.isnan(field[j, i]) and band[j, i] == k:
                i += 1
            out[k].append(
                (
                    1e3 * (xs[start] - cell / 2),
                    1e3 * (y - cell / 2),
                    1e3 * (xs[i - 1] + cell / 2),
                    1e3 * (y + cell / 2),
                )
            )
    return out


def script(
    title: str,
    rectangles: List[List[Tuple[float, float, float, float]]],
    legend: Sequence[str],
    thickness: float = 1.0,
) -> str:
    """A Foundation script that shows each band as one painted part."""
    colours = [
        RAMP[round(k * (len(RAMP) - 1) / max(len(rectangles) - 1, 1))]
        for k in range(len(rectangles))
    ]
    lines = [
        "from cadbuildr.foundation import *",
        "",
        f"# {title}",
        "# One part per band, light to dark:",
        *[f"#   {colour}  {text}" for colour, text in zip(colours, legend)],
        "",
        "BANDS = [",
    ]
    for colour, rects in zip(colours, rectangles):
        rounded = [tuple(float(round(float(v), 3)) for v in r) for r in rects]
        lines.append(f'    ("{colour}", {rounded!r}),')
    lines += [
        "]",
        "",
        "",
        "def band(colour, rectangles):",
        "    part = Part()",
        "    sketch = Sketch(part.xy())",
        "    for x0, y0, x1, y1 in rectangles:",
        "        centre = Point(sketch, (x0 + x1) / 2, (y0 + y1) / 2)",
        f"        part.add_operation(Extrusion(Rectangle.from_center_and_sides(centre, x1 - x0, y1 - y0), {thickness}))",
        "    part.paint(colour)",
        "    return part",
        "",
        "",
        "field = Assembly()",
        "for colour, rectangles in BANDS:",
        "    if rectangles:",
        "        field.add_component(band(colour, rectangles))",
        "show(field)",
        "",
    ]
    return "\n".join(lines)
