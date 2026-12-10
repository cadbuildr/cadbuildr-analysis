"""Volume meshes of kernel bodies: the boundary facets keep the interface
names, the mesh reproduces the body, and every export format carries the
names the way its solver reads them."""

import math
import re

import numpy as np
import pytest

pytest.importorskip("castiron")
pytest.importorskip("gmsh")

from cadbuildr.foundation import (  # noqa: E402
    Circle,
    Extrusion,
    Hole,
    Part,
    Point,
    Rectangle,
    Sketch,
)

from cadbuildr.analysis.meshing import (  # noqa: E402
    MeshInputError,
    TaggedMesh,
    mesh_body,
    write_mesh,
)
from cadbuildr.analysis.meshing.formats import quadratic_nodes  # noqa: E402
from cadbuildr.analysis.surfaces import (  # noqa: E402
    BodyPatches,
    LoadFace,
    Support,
    add_cap_interface,
    resolve_surfaces,
)

W, D, T, R = 60.0, 40.0, 10.0, 6.0


def bracket():
    """A plate held by the wall of a hole and loaded on one end face."""
    part = Part()
    part.name.value = "bracket"
    sketch = Sketch(part.xy())
    outline = Rectangle.from_center_and_sides(sketch.origin, W, D)
    base = part.extrude(outline, T)
    hole = Hole(Point(sketch, -15.0, 0.0), R, T)
    part.add_operation(hole)
    part.add_interface(Support(), on=hole.faces(), name="bore")
    part.add_interface(LoadFace(), on=base.sides(outline.lines[1]), name="tip")
    return part


@pytest.fixture(scope="module")
def meshed():
    report = resolve_surfaces(bracket()).check()
    body = report.bodies["bracket"]
    return body, mesh_body(body, size=4.0, dag_hash=report.dag_hash)


def test_mesh_reproduces_the_body_and_keeps_the_names(meshed):
    body, mesh = meshed
    assert mesh.patches == ["bore", "tip", "walls"]
    polygon = 0.5 * 64 * R * R * math.sin(2 * math.pi / 64)
    assert mesh.volume == pytest.approx((W * D - polygon) * T * 1e-9, rel=1e-9)
    assert mesh.patch_area("tip") == pytest.approx(D * T * 1e-6, rel=1e-9)
    assert mesh.patch_area("bore") == pytest.approx(
        2 * 64 * R * math.sin(math.pi / 64) * T * 1e-6, rel=1e-9
    )
    # Every boundary facet is in exactly one patch and closes the volume.
    assert len(mesh.facet_patch) == len(mesh.facets)
    assert np.abs(sum(mesh.patch_normal_area(n) for n in mesh.patches)).max() < 1e-12
    # The tip faces +X: facets are oriented out of the body.
    assert mesh.patch_normal_area("tip") == pytest.approx(
        (D * T * 1e-6, 0, 0), abs=1e-12
    )
    assert (mesh.tet_volumes() > 0).all()


def test_mesh_size_follows_the_request(meshed):
    body, coarse = meshed
    fine = mesh_body(body, size=2.0)
    assert len(fine.tets) > 3 * len(coarse.tets)
    local = mesh_body(body, size=4.0, sizes={"tip": 1.0})
    tip = lambda m: int((m.facet_patch == m.patch_index("tip")).sum())  # noqa: E731
    assert tip(local) > 4 * tip(coarse)
    with pytest.raises(KeyError, match="unknown patches"):
        mesh_body(body, size=4.0, sizes={"nose": 1.0})


def test_elements_along_a_swept_circle_are_not_needles(meshed):
    _, mesh = meshed
    p = mesh.points[mesh.patch_facets("bore")]
    edges = np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2)
    assert (edges.max(axis=1) / edges.min(axis=1)).max() < 8.0


def test_open_surface_is_refused():
    report = resolve_surfaces(bracket()).check()
    body = report.bodies["bracket"]
    holed = BodyPatches(body.part, body.triangles[1:], body.labels[1:], body.names)
    with pytest.raises(MeshInputError, match="not closed"):
        mesh_body(holed, size=4.0)


def test_gmsh_file_names_the_physical_surfaces(meshed, tmp_path):
    _, mesh = meshed
    text = write_mesh(mesh, tmp_path / "bracket.msh").read_text()
    names = re.findall(r'^(\d) (\d+) "(\w+)"$', text, flags=re.M)
    assert names == [
        ("2", "1", "bore"),
        ("2", "2", "tip"),
        ("2", "3", "walls"),
        ("3", "4", "bracket"),
    ]
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(tmp_path / "bracket.msh"))
        groups = {
            gmsh.model.getPhysicalName(d, t): (d, t)
            for d, t in gmsh.model.getPhysicalGroups()
        }
        assert set(groups) == {"bore", "tip", "walls", "bracket"}
        _, tets = gmsh.model.mesh.getElementsByType(4)
        assert len(tets) // 4 == len(mesh.tets)
    finally:
        gmsh.finalize()


def test_abaqus_deck_has_node_sets_and_element_surfaces(meshed, tmp_path):
    _, mesh = meshed
    text = write_mesh(mesh, tmp_path / "bracket.inp").read_text()
    assert "*ELEMENT, TYPE=C3D10, ELSET=BRACKET" in text
    for name in ("BORE", "TIP", "WALLS"):
        assert f"*NSET, NSET={name}" in text
        assert f"*SURFACE, NAME=S_{name}, TYPE=ELEMENT" in text
    # Element faces listed for the tip are exactly its facets.
    block = text.split("*SURFACE, NAME=S_TIP, TYPE=ELEMENT\n")[1].split("*")[0]
    assert len(block.strip().splitlines()) == int(
        (mesh.facet_patch == mesh.patch_index("tip")).sum()
    )
    linear = write_mesh(mesh, tmp_path / "linear.inp", order=1).read_text()
    assert "TYPE=C3D4" in linear
    # Ten-node elements: mid-edge nodes sit in the middle of their edge.
    points, tets = quadratic_nodes(mesh)
    assert points[tets[:, 4]] == pytest.approx(
        0.5 * (points[tets[:, 0]] + points[tets[:, 1]])
    )
    assert points[tets[:, 9]] == pytest.approx(
        0.5 * (points[tets[:, 2]] + points[tets[:, 3]])
    )


def test_su2_file_has_named_markers(meshed, tmp_path):
    _, mesh = meshed
    text = write_mesh(mesh, tmp_path / "bracket.su2").read_text()
    assert re.findall(r"MARKER_TAG= (\w+)", text) == ["bore", "tip", "walls"]
    assert f"NELEM= {len(mesh.tets)}" in text
    counts = [int(n) for n in re.findall(r"MARKER_ELEMS= (\d+)", text)]
    assert sum(counts) == len(mesh.facets)


def test_nastran_and_vtk_files_keep_the_names(meshed, tmp_path):
    _, mesh = meshed
    bdf = write_mesh(mesh, tmp_path / "bracket.bdf").read_text()
    assert "$ PATCH 2 bore" in bdf and "$ PATCH 4 walls" in bdf
    assert bdf.count("CTETRA") == len(mesh.tets)
    assert bdf.count("CTRIA3") == len(mesh.facets)
    stress = np.linspace(0.0, 1.0, len(mesh.tets))
    write_mesh(mesh, tmp_path / "bracket.vtu", cell_data={"von_mises": stress})
    assert 'Name="von_mises"' in (tmp_path / "bracket.vtu").read_text()
    boundary = (tmp_path / "bracket.boundary.vtu").read_text()
    assert "patches: 0=bore; 1=tip; 2=walls" in boundary
    meshio = pytest.importorskip("meshio")
    read = meshio.read(tmp_path / "bracket.vtu")
    assert len(read.cells_dict["tetra"]) == len(mesh.tets)
    assert read.cell_data["von_mises"][0].ravel() == pytest.approx(stress)
    with pytest.raises(ValueError, match="unknown mesh format"):
        write_mesh(mesh, tmp_path / "bracket.xyz")
