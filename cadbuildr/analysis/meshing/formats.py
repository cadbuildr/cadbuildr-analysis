"""Write a :class:`TaggedMesh` in the formats solvers read, keeping the patch
names the way each format carries boundary names.

| Format | Extension | Patch names become | Read by |
|---|---|---|---|
| Gmsh MSH 2.2 | ``.msh`` | physical surface names | Gmsh, DOLFINx, Elmer (ElmerGrid), OpenFOAM (gmshToFoam), code_aster, MOOSE |
| Abaqus input | ``.inp`` | ``*NSET`` and ``*SURFACE`` per patch | CalculiX, Abaqus, OpenRadioss |
| SU2 native | ``.su2`` | ``MARKER_TAG`` | SU2 |
| Nastran bulk | ``.bdf`` | one ``PSHELL`` id per patch, named in ``$`` comments | Nastran family, MYSTRAN, pyNastran |
| VTK unstructured | ``.vtu`` | integer cell data ``patch`` + names in a comment | ParaView, PyVista, meshio |
| OpenFOAM mesh | a ``polyMesh`` directory | boundary patch names | OpenFOAM (both forks), and what reads its cases |

Every writer puts the patch names in the file itself; ``patches.json`` (from
``write_patches``) stays the place for what each patch *is*.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

from .tagged import TET_FACES, MeshInputError, TaggedMesh

__all__ = ["FORMATS", "safe_name", "write_mesh"]


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_") or "patch"


def _write_msh(mesh: TaggedMesh, path: Path, **_: Any) -> None:
    lines = [
        "$MeshFormat",
        "2.2 0 8",
        "$EndMeshFormat",
        "$PhysicalNames",
        str(len(mesh.patches) + 1),
    ]
    lines += [f'2 {i + 1} "{safe_name(name)}"' for i, name in enumerate(mesh.patches)]
    volume_tag = len(mesh.patches) + 1
    lines += [
        f'3 {volume_tag} "{safe_name(mesh.region)}"',
        "$EndPhysicalNames",
        "$Nodes",
        str(len(mesh.points)),
    ]
    lines += [
        f"{i + 1} {x:.16g} {y:.16g} {z:.16g}" for i, (x, y, z) in enumerate(mesh.points)
    ]
    lines += ["$EndNodes", "$Elements", str(len(mesh.facets) + len(mesh.tets))]
    number = 0
    for facet, patch in zip(mesh.facets + 1, mesh.facet_patch + 1):
        number += 1
        lines.append(f"{number} 2 2 {patch} {patch} {facet[0]} {facet[1]} {facet[2]}")
    for tet in mesh.tets + 1:
        number += 1
        lines.append(
            f"{number} 4 2 {volume_tag} {volume_tag} {tet[0]} {tet[1]} {tet[2]} {tet[3]}"
        )
    lines.append("$EndElements")
    path.write_text("\n".join(lines) + "\n")


def _chunks(values: np.ndarray, per_line: int = 12):
    for start in range(0, len(values), per_line):
        yield ", ".join(str(int(v)) for v in values[start : start + per_line])


def quadratic_nodes(mesh: TaggedMesh):
    """Mid-edge nodes for ten-node tetrahedra with straight edges, in the
    Abaqus / CalculiX order (edges 1-2, 2-3, 1-3, 1-4, 2-4, 3-4). Returns
    ``(points, tets10)``; the first ``len(mesh.points)`` points are unchanged."""
    pairs = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))
    edges = np.sort(
        np.stack([mesh.tets[:, list(pair)] for pair in pairs], axis=1), axis=2
    )
    unique, inverse = np.unique(edges.reshape(-1, 2), axis=0, return_inverse=True)
    middles = 0.5 * (mesh.points[unique[:, 0]] + mesh.points[unique[:, 1]])
    tets10 = np.concatenate(
        [mesh.tets, inverse.reshape(-1, 6) + len(mesh.points)], axis=1
    )
    return np.concatenate([mesh.points, middles]), tets10


def _write_inp(mesh: TaggedMesh, path: Path, *, order: int = 2, **_: Any) -> None:
    if order == 2:
        points, tets = quadratic_nodes(mesh)
        element_type = "C3D10"
    elif order == 1:
        points, tets, element_type = mesh.points, mesh.tets, "C3D4"
    else:
        raise ValueError("order must be 1 or 2")
    region = safe_name(mesh.region).upper()
    lines = [
        f"** cadbuildr-analysis mesh of '{mesh.region}' (dag {mesh.dag_hash[:12]}), SI units",
        "*NODE, NSET=NALL",
    ]
    lines += [
        f"{i + 1}, {x:.12e}, {y:.12e}, {z:.12e}" for i, (x, y, z) in enumerate(points)
    ]
    lines.append(f"*ELEMENT, TYPE={element_type}, ELSET={region}")
    lines += [
        f"{i + 1}, " + ", ".join(str(int(n) + 1) for n in tet)
        for i, tet in enumerate(tets)
    ]
    elements, faces = mesh.facet_elements()
    for index, name in enumerate(mesh.patches):
        mask = mesh.facet_patch == index
        if not mask.any():
            continue
        label = safe_name(name).upper()
        nodes = np.unique(mesh.facets[mask])
        if order == 2:
            # Mid-edge nodes of the patch: those of its facets' edges.
            el, fc = elements[mask], faces[mask]
            edge_of = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (1, 3): 8, (2, 3): 9}
            extra = []
            for corners in range(4):
                sel = fc == corners
                a, b, c = TET_FACES[corners]
                for u, v in ((a, b), (b, c), (a, c)):
                    extra.append(tets[el[sel], edge_of[(min(u, v), max(u, v))]])
            nodes = np.unique(np.concatenate([nodes] + extra))
        lines.append(f"*NSET, NSET={label}")
        lines += list(_chunks(nodes + 1))
        lines.append(f"*SURFACE, NAME=S_{label}, TYPE=ELEMENT")
        lines += [
            f"{int(e) + 1}, S{int(f) + 1}" for e, f in zip(elements[mask], faces[mask])
        ]
    path.write_text("\n".join(lines) + "\n")


def _write_su2(mesh: TaggedMesh, path: Path, **_: Any) -> None:
    lines = ["NDIME= 3", f"NELEM= {len(mesh.tets)}"]
    lines += [f"10 {a} {b} {c} {d} {i}" for i, (a, b, c, d) in enumerate(mesh.tets)]
    lines.append(f"NPOIN= {len(mesh.points)}")
    lines += [
        f"{x:.16g} {y:.16g} {z:.16g} {i}" for i, (x, y, z) in enumerate(mesh.points)
    ]
    present = [i for i in range(len(mesh.patches)) if (mesh.facet_patch == i).any()]
    lines.append(f"NMARK= {len(present)}")
    for index in present:
        facets = mesh.facets[mesh.facet_patch == index]
        lines += [
            f"MARKER_TAG= {safe_name(mesh.patches[index])}",
            f"MARKER_ELEMS= {len(facets)}",
        ]
        lines += [f"5 {a} {b} {c}" for a, b, c in facets]
    path.write_text("\n".join(lines) + "\n")


def _bdf_real(value: float) -> str:
    text = (
        f"{value:.9E}".replace("E+0", "+")
        .replace("E-0", "-")
        .replace("E+", "+")
        .replace("E-", "-")
    )
    return text[:16].rjust(16)


def _write_bdf(mesh: TaggedMesh, path: Path, **_: Any) -> None:
    lines = [
        f"$ cadbuildr-analysis mesh of '{mesh.region}' (dag {mesh.dag_hash[:12]}), SI units",
        "BEGIN BULK",
    ]
    lines.append(f"$ REGION 1 {safe_name(mesh.region)}")
    for index, name in enumerate(mesh.patches):
        lines.append(f"$ PATCH {index + 2} {safe_name(name)}")
    for i, (x, y, z) in enumerate(mesh.points):
        lines.append(f"GRID*   {i + 1:16d}{'':16s}{_bdf_real(x)}{_bdf_real(y)}")
        lines.append(f"*       {_bdf_real(z)}")
    for i, tet in enumerate(mesh.tets + 1):
        lines.append("CTETRA  " + "".join(f"{v:8d}" for v in (i + 1, 1, *tet)))
    start = len(mesh.tets)
    for i, (facet, patch) in enumerate(zip(mesh.facets + 1, mesh.facet_patch)):
        lines.append(
            "CTRIA3  "
            + "".join(f"{v:8d}" for v in (start + i + 1, int(patch) + 2, *facet))
        )
    lines.append("ENDDATA")
    path.write_text("\n".join(lines) + "\n")


def _write_vtu(
    mesh: TaggedMesh,
    path: Path,
    *,
    point_data: Optional[Dict[str, np.ndarray]] = None,
    cell_data: Optional[Dict[str, np.ndarray]] = None,
    **_: Any,
) -> None:
    """Tetrahedra with optional nodal and per-tetrahedron fields. A second
    file ``<name>.boundary.vtu`` holds the boundary triangles with the integer
    cell field ``patch`` (index into the names listed in its header comment)."""

    def array(name: str, values: np.ndarray, kind: str) -> str:
        values = np.asarray(values)
        components = 1 if values.ndim == 1 else values.shape[1]
        body = "\n".join(
            " ".join(
                f"{v:.9g}" if kind.startswith("Float") else str(int(v))
                for v in np.atleast_1d(row)
            )
            for row in values
        )
        return f'<DataArray type="{kind}" Name="{name}" NumberOfComponents="{components}" format="ascii">\n{body}\n</DataArray>'

    def document(points, cells, vtk_type, pdata, cdata, comment):
        n = cells.shape[1]
        parts = [
            '<?xml version="1.0"?>',
            f"<!-- {comment} -->",
            '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">',
            "<UnstructuredGrid>",
            f'<Piece NumberOfPoints="{len(points)}" NumberOfCells="{len(cells)}">',
            "<PointData>",
            *[array(k, v, "Float64") for k, v in pdata.items()],
            "</PointData>",
            "<CellData>",
            *[
                array(
                    k,
                    v,
                    "Int32"
                    if np.issubdtype(np.asarray(v).dtype, np.integer)
                    else "Float64",
                )
                for k, v in cdata.items()
            ],
            "</CellData>",
            "<Points>",
            array("Points", points, "Float64"),
            "</Points>",
            "<Cells>",
            array("connectivity", cells, "Int64"),
            array("offsets", np.arange(1, len(cells) + 1) * n, "Int64"),
            array("types", np.full(len(cells), vtk_type), "UInt8").replace(
                'type="UInt8"', 'type="UInt8"'
            ),
            "</Cells>",
            "</Piece>",
            "</UnstructuredGrid>",
            "</VTKFile>",
        ]
        return "\n".join(parts) + "\n"

    names = "; ".join(f"{i}={safe_name(n)}" for i, n in enumerate(mesh.patches))
    path.write_text(
        document(
            mesh.points,
            mesh.tets,
            10,
            point_data or {},
            cell_data or {},
            f"region {mesh.region}",
        )
    )
    boundary = path.with_suffix(".boundary.vtu")
    boundary.write_text(
        document(
            mesh.points,
            mesh.facets,
            5,
            point_data or {},
            {"patch": mesh.facet_patch.astype(np.int32)},
            f"patches: {names}",
        )
    )


_FOAM_HEADER = """FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    location    "constant/polyMesh";
    object      {name};
}}
"""


def _write_foam(
    mesh: TaggedMesh, path: Path, *, types: Optional[Dict[str, str]] = None, **_: Any
) -> None:
    """An OpenFOAM ``polyMesh`` directory: every tetrahedron a cell, every
    patch a boundary patch of the same name. ``types`` gives the OpenFOAM
    patch type per patch name (``patch`` when absent; ``wall``, ``symmetry``)."""
    types = types or {}
    corners = mesh.tets[:, np.array(TET_FACES)]  # (cells, 4, 3)
    p = mesh.points[corners]
    normal = np.cross(p[:, :, 1] - p[:, :, 0], p[:, :, 2] - p[:, :, 0])
    outward = (
        np.einsum(
            "cfk,cfk->cf",
            normal,
            p.mean(axis=2) - mesh.points[mesh.tets].mean(axis=1)[:, None, :],
        )
        > 0
    )
    corners = np.where(outward[..., None], corners, corners[..., ::-1]).reshape(-1, 3)
    cell = np.repeat(np.arange(len(mesh.tets)), 4)
    key = np.sort(corners, axis=1)
    order = np.lexsort(key.T[::-1])
    same = np.all(key[order][1:] == key[order][:-1], axis=1)
    first, second = order[:-1][same], order[1:][same]
    paired = np.zeros(len(corners), dtype=bool)
    paired[first] = paired[second] = True
    # Internal faces point from the cell with the lower number (owner) to the
    # other (neighbour), sorted by owner then neighbour.
    low = np.where(cell[first] < cell[second], first, second)
    high = np.where(cell[first] < cell[second], second, first)
    inner = np.lexsort((cell[high], cell[low]))
    low, high = low[inner], high[inner]
    outer = np.flatnonzero(~paired)
    patch_of = {
        tuple(k): int(i) for k, i in zip(np.sort(mesh.facets, axis=1), mesh.facet_patch)
    }
    try:
        outer_patch = np.array([patch_of[tuple(k)] for k in key[outer]], dtype=np.int64)
    except KeyError:
        raise MeshInputError("a boundary face of the mesh is in no patch") from None
    if len(outer) != len(mesh.facets):
        raise MeshInputError("the mesh boundary and its patch facets differ")
    by_patch = np.argsort(outer_patch, kind="stable")
    outer, outer_patch = outer[by_patch], outer_patch[by_patch]
    faces = np.concatenate([corners[low], corners[outer]])
    owner = np.concatenate([cell[low], cell[outer]])
    neighbour = cell[high]

    def write(name: str, cls: str, rows: list, note: str = "") -> None:
        header = _FOAM_HEADER.format(cls=cls, name=name)
        if note:
            header = header.replace(
                "    location", f'    note        "{note}";\n    location'
            )
        (path / name).write_text(
            header + f"\n{len(rows)}\n(\n" + "\n".join(rows) + "\n)\n"
        )

    path.mkdir(parents=True, exist_ok=True)
    note = f"nPoints:{len(mesh.points)} nCells:{len(mesh.tets)} nFaces:{len(faces)} nInternalFaces:{len(low)}"
    write(
        "points",
        "vectorField",
        [f"({x:.12g} {y:.12g} {z:.12g})" for x, y, z in mesh.points],
    )
    write("faces", "faceList", [f"3({a} {b} {c})" for a, b, c in faces])
    write("owner", "labelList", [str(int(v)) for v in owner], note)
    write("neighbour", "labelList", [str(int(v)) for v in neighbour], note)
    entries = []
    start = len(low)
    for index, name in enumerate(mesh.patches):
        count = int((outer_patch == index).sum())
        if not count:
            continue
        kind = types.get(name, "patch")
        group = " inGroups 1(wall);" if kind == "wall" else ""
        entries.append(
            f"    {safe_name(name)} {{ type {kind};{group} nFaces {count}; startFace {start}; }}"
        )
        start += count
    write("boundary", "polyBoundaryMesh", entries)


FORMATS: Dict[str, Callable[..., None]] = {
    ".msh": _write_msh,
    ".inp": _write_inp,
    ".su2": _write_su2,
    ".bdf": _write_bdf,
    ".vtu": _write_vtu,
}


def write_mesh(mesh: TaggedMesh, path: Any, **options: Any) -> Path:
    """Write ``mesh`` in the format of ``path``'s extension (see ``FORMATS``).
    ``order=1`` writes four-node tetrahedra to ``.inp`` (ten-node by default);
    ``point_data`` / ``cell_data`` add fields to ``.vtu``; a path named
    ``polyMesh`` writes an OpenFOAM mesh directory (``types``: patch types)."""
    out = Path(path)
    writer = _write_foam if out.name == "polyMesh" else FORMATS.get(out.suffix.lower())
    if writer is None:
        known = ", ".join(sorted(FORMATS))
        raise ValueError(
            f"unknown mesh format '{out.suffix}' (known: {known}, or a directory named polyMesh)"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    writer(mesh, out, **options)
    return out
