"""Named surfaces: an explicitly modelled fluid volume with a named inlet and
outlet, resolved on the built body and exported as patches, through a
dimension change and through later features that trim, split, cover or remove
a cap; then sides, feature faces, cutting features, fillets and
curved faces on a bracket and a manifold."""

import json
import math
import re

import numpy as np
import pytest

pytest.importorskip("castiron")

from cadbuildr.foundation import (  # noqa: E402
    Anchor,
    Assembly,
    Axis,
    Circle,
    Extrusion,
    Hole,
    Lathe,
    Line,
    Loft,
    Part,
    Point,
    Rectangle,
    Sketch,
)
from cadbuildr.foundation.dag_utils import show_dag  # noqa: E402
from cadbuildr.foundation.gen.models import (  # noqa: E402
    CapEnd,
    EdgeFinder,
    ExtrudeEndCondition,
    FeatureCapRef,
    ParallelToAxisRule,
)
from cadbuildr.foundation.interfaces import PlaneFace  # noqa: E402

from cadbuildr.analysis.surfaces import (  # noqa: E402
    CastironGeometry,
    DagView,
    MeshControl,
    Opening,
    SurfaceStatus,
    UnresolvedSurfacesError,
    resolve_surfaces,
    write_patches,
)

W, H, L = 40.0, 20.0, 120.0


def fluid_duct(length=L, width=W, height=H, later=None):
    """The air inside a rectangular duct, modelled as a body: an extrusion
    along +Z whose two caps are the inlet and the outlet. ``later(part,
    sketch)`` adds features after the interfaces are declared."""
    duct = Part()
    duct.name.value = "duct"
    sketch = Sketch(duct.xy())
    volume = duct.extrude(
        Rectangle.from_center_and_sides(sketch.origin, width, height), length
    )
    duct.add_interface(Opening(medium="air"), on=volume.cap("start"), name="inlet")
    duct.add_interface(Opening(medium="air"), on=volume.cap(CapEnd.END), name="outlet")
    if later is not None:
        later(duct, sketch)
    return duct


def area(triangles):
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    return 0.5 * np.linalg.norm(cross, axis=1).sum()


def test_reference_is_a_typed_edge_of_the_dag():
    dag = DagView(show_dag(fluid_duct()))
    ((_, part),) = dag.parts()
    by_name = {
        dag.value(dag.dep(i, "anchor"), "name"): i for i in dag.deps(part, "interfaces")
    }
    assert set(by_name) == {"inlet", "outlet"}
    ref = dag.dep(by_name["outlet"], "surface")
    assert dag.type(ref) == "FeatureCapRef"
    assert dag.value(ref, "end") == "END"
    assert dag.value(dag.dep(by_name["inlet"], "surface"), "end") == "START"
    feature = dag.dep(ref, "feature")
    assert dag.type(feature) == "Extrusion"
    assert feature in dag.deps(part, "operations")
    assert dag.value(by_name["outlet"], "type") == "Opening"


def test_caps_resolve_to_named_patches():
    report = resolve_surfaces(fluid_duct()).check()
    inlet, outlet = report.surface("duct.inlet"), report.surface("duct.outlet")
    for cap in (inlet, outlet):
        assert cap.status is SurfaceStatus.INTACT
        assert cap.pieces == 1
        assert cap.area == pytest.approx(W * H)
        assert cap.expected_area == pytest.approx(W * H)
    # Out of the fluid: against the extrusion at the inlet, along it at the outlet.
    assert inlet.normal == pytest.approx((0, 0, -1))
    assert outlet.normal == pytest.approx((0, 0, 1))
    assert inlet.centroid[2] == pytest.approx(0.0)
    assert outlet.centroid[2] == pytest.approx(L)

    body = report.bodies["duct"]
    assert body.names == ["inlet", "outlet", "walls"]
    assert area(body.patch("walls")) == pytest.approx(2 * (W + H) * L)
    assert area(body.triangles) == pytest.approx(2 * W * H + 2 * (W + H) * L)


def test_export_writes_one_named_solid_per_patch(tmp_path):
    report = resolve_surfaces(fluid_duct())
    manifest = write_patches(report, tmp_path)
    text = (tmp_path / "duct.stl").read_text()
    assert [
        line.split()[1] for line in text.splitlines() if line.startswith("solid ")
    ] == [
        "inlet",
        "outlet",
        "walls",
    ]
    assert json.loads((tmp_path / "patches.json").read_text()) == json.loads(
        json.dumps(manifest)
    )
    assert manifest["dag_hash"] == report.dag_hash
    assert manifest["length_unit"] == "m"
    patches = {p["patch"]: p for p in manifest["parts"][0]["patches"]}
    assert patches["inlet"]["area"] == pytest.approx(W * H * 1e-6)  # m2
    assert patches["inlet"]["interface_type"] == "Opening"
    assert patches["outlet"]["status"] == "intact"
    assert patches["walls"]["kind"] == "remaining faces"
    # Every triangle of the closed body is in exactly one patch.
    assert sum(p["triangles"] for p in patches.values()) == len(
        report.bodies["duct"].triangles
    )
    vertices = [
        line.split()[1:]
        for line in text.splitlines()
        if line.strip().startswith("vertex")
    ]
    assert max(float(v[2]) for v in vertices) == pytest.approx(L * 1e-3)


def drilled_duct():
    """The duct with a round post standing in the outlet: a named face with a
    hole in it, and curved walls."""

    def post(duct, sketch):
        duct.add_operation(
            Extrusion(Circle(Point(sketch, 0, 0), 4.0), L + 5, L - 10, cut=True)
        )

    return fluid_duct(later=post)


def test_step_faces_carry_the_patch_names(tmp_path):
    report = resolve_surfaces(drilled_duct())
    manifest = write_patches(report, tmp_path, formats=["step"], step_prefix="NS_")
    assert manifest["parts"][0]["files"] == {"step": "duct.step"}
    text = (tmp_path / "duct.step").read_text()
    names = re.findall(r"ADVANCED_FACE\('([^']*)'", text)
    # One flat face per cap, and the walls as their flat pieces.
    assert names.count("NS_inlet") == names.count("NS_outlet") == 1
    assert set(names) == {"NS_inlet", "NS_outlet", "NS_walls"}
    # The outlet keeps the hole the post leaves in it.
    outlet = re.search(r"ADVANCED_FACE\('NS_outlet',\(([^)]*)\)", text).group(1)
    assert len(outlet.split(",")) == 2
    # A closed solid: every edge is run once in each direction.
    senses = {}
    for edge, sense in re.findall(r"ORIENTED_EDGE\('',\*,\*,(#\d+),\.([TF])\.\)", text):
        senses.setdefault(edge, []).append(sense)
    assert len(senses) == text.count("EDGE_CURVE(")
    assert all(sorted(pair) == ["F", "T"] for pair in senses.values())


def test_named_surfaces_read_back_from_msh_and_step(tmp_path):
    try:
        import gmsh
    except (ImportError, OSError):
        pytest.skip("Gmsh is not installed (cadbuildr-analysis[gmsh])")
    report = resolve_surfaces(drilled_duct())
    manifest = write_patches(
        report,
        tmp_path,
        formats=["msh", "step"],
        controls={
            "duct": MeshControl(size=6.0),
            "duct.inlet": MeshControl(size=2.0, layers=3, first_layer=0.1),
        },
    )
    (part,) = manifest["parts"]
    patches = {p["patch"]: p for p in part["patches"]}
    assert part["mesh"]["size"] == pytest.approx(6e-3)  # m, like the coordinates
    assert patches["inlet"]["mesh"] == pytest.approx(
        {"size": 2e-3, "layers": 3, "first_layer": 1e-4, "growth": 1.2}
    )
    assert "mesh" not in patches["outlet"]
    assert "no boundary layers on inlet" in manifest["notes"][-1]

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(tmp_path / "duct.msh"))
        groups = {
            (dim, gmsh.model.getPhysicalName(dim, tag)): tag
            for dim, tag in gmsh.model.getPhysicalGroups()
        }
        assert set(groups) == {(2, "inlet"), (2, "outlet"), (2, "walls"), (3, "duct")}

        def measure(dim, name, kind):
            total = 0.0
            for entity in gmsh.model.getEntitiesForPhysicalGroup(
                dim, groups[dim, name]
            ):
                _, (elements,), _ = gmsh.model.mesh.getElements(dim, entity)
                total += sum(gmsh.model.mesh.getElementQualities(elements, kind))
            return total, len(elements)

        inlet, fine = measure(2, "inlet", "volume")
        outlet, coarse = measure(2, "outlet", "volume")
        assert inlet == pytest.approx(W * H * 1e-6)
        assert outlet == pytest.approx(patches["outlet"]["area"], rel=0.02)
        assert fine > 3 * coarse  # the inlet is meshed to its own size
        volume, _ = measure(3, "duct", "volume")
        assert volume == pytest.approx((W * H * L - math.pi * 16 * 10) * 1e-9, rel=5e-3)

        gmsh.clear()
        gmsh.model.occ.importShapes(str(tmp_path / "duct.step"))
        gmsh.model.occ.synchronize()
        ((_, solid),) = gmsh.model.getEntities(3)
        # The solid is the body's own triangles, in millimetres.
        a, b, c = np.moveaxis(report.bodies["duct"].triangles, 1, 0)
        enclosed = (np.cross(a, b) * c).sum() / 6
        assert gmsh.model.occ.getMass(3, solid) == pytest.approx(enclosed)
        names = re.findall(
            r"ADVANCED_FACE\('([^']*)'", (tmp_path / "duct.step").read_text()
        )
        areas = {}
        for name, (_, face) in zip(names, gmsh.model.getEntities(2)):
            areas[name] = areas.get(name, 0.0) + gmsh.model.occ.getMass(2, face)
        assert areas == pytest.approx(
            {name: patch["area"] * 1e6 for name, patch in patches.items()}
        )
    finally:
        gmsh.finalize()


def test_mesh_control_for_an_unknown_patch_is_refused(tmp_path):
    report = resolve_surfaces(fluid_duct())
    with pytest.raises(ValueError, match="duct.intake"):
        write_patches(report, tmp_path, controls={"duct.intake": MeshControl(size=1)})
    with pytest.raises(ValueError, match="obj"):
        write_patches(report, tmp_path, formats=["obj"])
    assert not list(tmp_path.iterdir())


def test_dimension_change_keeps_names_while_every_id_changes():
    before, after = fluid_duct(), fluid_duct(length=200.0, width=50.0)
    dag_before, dag_after = DagView(show_dag(before)), DagView(show_dag(after))
    feature = lambda dag: next(
        n for n in dag.nodes if dag.type(n) == "Extrusion"
    )  # noqa: E731
    # Node ids are content hashes: nothing keyed on them survives the edit.
    assert feature(dag_before) != feature(dag_after)

    r_before, r_after = (
        resolve_surfaces(before).check(),
        resolve_surfaces(after).check(),
    )
    assert r_before.dag_hash != r_after.dag_hash
    assert [s.name for s in r_before.surfaces] == [s.name for s in r_after.surfaces]
    outlet = r_after.surface("duct.outlet")
    assert outlet.status is SurfaceStatus.INTACT
    assert outlet.area == pytest.approx(50.0 * H)
    assert outlet.centroid[2] == pytest.approx(200.0)
    assert r_after.surface("duct.inlet").area == pytest.approx(50.0 * H)


def test_later_feature_trims_the_cap():
    def post(duct, sketch):  # a round post standing in the outlet
        duct.add_operation(
            Extrusion(Circle(Point(sketch, 0, 0), 4.0), L + 5, L - 10, cut=True)
        )

    report = resolve_surfaces(fluid_duct(later=post)).check()
    outlet = report.surface("duct.outlet")
    assert outlet.status is SurfaceStatus.TRIMMED
    assert outlet.pieces == 1
    assert outlet.coverage == pytest.approx(1 - math.pi * 16 / (W * H), abs=2e-3)
    assert report.surface("duct.inlet").status is SurfaceStatus.INTACT
    assert report.notes == [outlet.message]


def test_later_feature_splits_the_cap_into_one_patch():
    def vane(duct, sketch):  # a 2 mm splitter vane across the outlet
        blade = Rectangle.from_center_and_sides(Point(sketch, 0, 0), 2.0, H + 2.0)
        duct.add_operation(Extrusion(blade, L + 5, L - 30, cut=True))

    report = resolve_surfaces(fluid_duct(later=vane)).check()
    outlet = report.surface("duct.outlet")
    assert outlet.status is SurfaceStatus.SPLIT
    assert outlet.pieces == 2
    assert outlet.area == pytest.approx((W - 2.0) * H)
    assert outlet.coverage == pytest.approx((W - 2.0) / W)
    assert "2 pieces" in outlet.message
    body = report.bodies["duct"]
    assert area(body.patch("outlet")) == pytest.approx((W - 2.0) * H)
    # The faces the vane left in the fluid are walls, not outlet: the duct
    # walls less the slot it cuts in two of them, plus its two sides and its nose.
    slot = 30.0
    assert area(body.patch("walls")) == pytest.approx(
        2 * (W + H) * L - 2 * slot * 2.0 + 2 * slot * H + 2.0 * H
    )


def test_later_feature_removes_the_cap(tmp_path):
    def shorten(duct, sketch):  # saw the last 20 mm off
        block = Rectangle.from_center_and_sides(Point(sketch, 0, 0), W + 10, H + 10)
        duct.add_operation(Extrusion(block, L + 5, L - 20, cut=True))

    report = resolve_surfaces(fluid_duct(later=shorten))
    outlet = report.surface("duct.outlet")
    assert outlet.status is SurfaceStatus.MISSING
    assert outlet.area == 0.0 and outlet.expected_area == pytest.approx(W * H)
    assert report.surface("duct.inlet").status is SurfaceStatus.INTACT
    assert not report.ok
    with pytest.raises(UnresolvedSurfacesError) as error:
        report.check()
    assert "duct.outlet (END cap of Extrusion)" in str(error.value)
    assert "removed or covered" in str(error.value)
    with pytest.raises(UnresolvedSurfacesError):
        write_patches(report, tmp_path)
    assert not list(tmp_path.iterdir())  # nothing is written for a solver to pick up


def test_later_feature_covers_the_cap():
    def extend(duct, sketch):  # a second length of duct fused onto the outlet
        duct.add_operation(
            Extrusion(
                Rectangle.from_center_and_sides(Point(sketch, 0, 0), W, H), L + 40, L
            )
        )

    report = resolve_surfaces(fluid_duct(later=extend))
    assert report.surface("duct.outlet").status is SurfaceStatus.MISSING
    assert report.surface("duct.inlet").status is SurfaceStatus.INTACT


def test_cap_merged_with_a_flush_neighbour_is_cut_out_along_its_outline():
    def chamber(duct, sketch):  # a side chamber whose top is flush with the outlet
        side = Rectangle.from_center_and_sides(Point(sketch, W / 2 + 10, 0), 20.0, H)
        duct.add_operation(Extrusion(side, L, L - 20))

    # IronStream 0.4.0 returns one flat face across the cap and the chamber top,
    # with no edge at the cap outline. The outline is known from the feature,
    # so the cap is cut out of the larger face (imprinted).
    report = resolve_surfaces(fluid_duct(later=chamber)).check()
    outlet = report.surface("duct.outlet")
    assert outlet.status is SurfaceStatus.MERGED
    assert "cut out of it along that outline" in outlet.message
    assert report.notes == [outlet.message]
    body = report.bodies["duct"]
    assert body.names == ["inlet", "outlet", "walls"]
    assert area(body.patch("outlet")) == pytest.approx(W * H)
    assert np.all(body.patch("outlet")[:, :, 0] <= W / 2 + 1e-9)
    # Imprinting moves no face: the body keeps its area.
    assert area(body.triangles) == pytest.approx(
        2 * W * H + 2 * (W + H) * L + 2 * 20 * H + 2 * 20 * 20
    )


def test_neighbour_that_leaves_the_outline_keeps_the_cap():
    def chamber(duct, sketch):  # half as high: the cap outline survives as an edge
        side = Rectangle.from_center_and_sides(
            Point(sketch, W / 2 + 10, 0), 20.0, H / 2
        )
        duct.add_operation(Extrusion(side, L, L - 20))

    report = resolve_surfaces(fluid_duct(later=chamber)).check()
    outlet = report.surface("duct.outlet")
    assert outlet.status is SurfaceStatus.INTACT
    assert area(report.bodies["duct"].patch("outlet")) == pytest.approx(W * H)


class _SpillingBody(CastironGeometry):
    """The real build, but the body is one flat sheet twice as wide as the
    cap: a merged face, whatever the kernel's own triangulation does."""

    def body(self, part_id, after=None):
        if after is not None:
            return super().body(part_id, after)
        z = L
        a, b, c, d = (-W, -H / 2, z), (W, -H / 2, z), (W, H / 2, z), (-W, H / 2, z)
        return np.array([[a, b, c], [a, c, d]], dtype=float)


def test_cap_is_cut_out_of_any_larger_face():
    dag = show_dag(fluid_duct())
    outlet = resolve_surfaces(dag, _SpillingBody(dag)).surface("duct.outlet")
    assert outlet.status is SurfaceStatus.MERGED
    assert outlet.area == pytest.approx(W * H)
    assert area(outlet.triangles) == pytest.approx(W * H)


def test_references_the_resolver_cannot_follow_are_reported():
    duct = fluid_duct()
    sketch = Sketch(duct.xy())
    ring = Lathe(
        Circle(Point(sketch, 60, 0), 3.0),
        Axis(Line(Point(sketch, 0, 0), Point(sketch, 0, 1))),
    )
    duct.add_operation(ring)
    duct.add_interface(Opening(), on=ring.cap("end"), name="seam")
    report = resolve_surfaces(duct)
    seam = report.surface("duct.seam")
    assert seam.status is SurfaceStatus.UNSUPPORTED
    assert "END cap of a Lathe is not resolved yet" in seam.message
    assert [s.status for s in report.surfaces[:2]] == [SurfaceStatus.INTACT] * 2
    assert not report.ok


def test_reference_to_a_feature_of_another_part_is_reported():
    other = Part()
    stray = other.extrude(
        Rectangle.from_center_and_sides(Sketch(other.xy()).origin, 5, 5), 5
    )
    duct = fluid_duct()
    anchor = Anchor.from_plane(duct.xy(), "stray")
    duct.add_interface(
        Opening(), anchor, surface=FeatureCapRef(feature=stray, end=CapEnd.END)
    )
    report = resolve_surfaces(duct)
    assert report.surface("duct.stray").status is SurfaceStatus.UNSUPPORTED
    assert "not built into the part" in report.surface("duct.stray").message


# --------------------------------------------------------------------------- #
# Sides, feature faces, cutting features, curved faces
# --------------------------------------------------------------------------- #

T, R = 8.0, 4.0  # plate thickness, bore radius


def ring(radius, height, segments=64):
    """Area of a round wall as the kernel facets it."""
    return segments * 2 * radius * math.sin(math.pi / segments) * height


def disc(radius, segments=64):
    return segments / 2 * radius**2 * math.sin(2 * math.pi / segments)


def bored_plate(later=None):
    """A plate with one through bore whose wall (a curved face) is named."""
    plate = Part()
    plate.name.value = "plate"
    sketch = Sketch(plate.xy())
    plate.extrude(Rectangle.from_center_and_sides(sketch.origin, 60, 40), T)
    bore = Hole(Point(sketch, 0, 0), R, T)
    plate.add_operation(bore)
    plate.add_interface(PlaneFace(), on=bore.faces(), name="bore")
    if later is not None:
        later(plate, sketch)
    return resolve_surfaces(plate)


def test_curved_face_resolves_whole():
    report = bored_plate().check()
    bore = report.surface("plate.bore")
    assert bore.status is SurfaceStatus.INTACT and bore.pieces == 1
    assert bore.area == pytest.approx(ring(R, T))
    assert bore.normal is None  # not flat
    assert bore.centroid == pytest.approx((0, 0, T / 2), abs=1e-6)
    assert area(report.bodies["plate"].patch("bore")) == pytest.approx(ring(R, T))


def test_curved_face_trimmed_by_a_counterbore():
    def counterbore(plate, sketch):
        plate.add_operation(
            Extrusion(Circle(Point(sketch, 0, 0), 6.0), T, 5.0, cut=True)
        )

    bore = bored_plate(counterbore).check().surface("plate.bore")
    assert bore.status is SurfaceStatus.TRIMMED and bore.pieces == 1
    assert bore.coverage == pytest.approx(5.0 / T)


def test_curved_face_split_by_a_groove():
    def groove(plate, sketch):  # a 2 mm cavity across the middle of the bore
        slot = Rectangle.from_center_and_sides(
            Point(Sketch(plate.xz()), 0, T / 2), 20, 2
        )
        plate.add_operation(Extrusion(slot, 10, -10, cut=True))

    bore = bored_plate(groove).check().surface("plate.bore")
    assert bore.status is SurfaceStatus.SPLIT and bore.pieces == 2
    assert bore.coverage == pytest.approx((T - 2) / T)


def test_curved_face_removed_by_a_larger_bore():
    report = bored_plate(
        lambda plate, sketch: plate.add_operation(Hole(Point(sketch, 0, 0), 6.0, T))
    )
    assert report.surface("plate.bore").status is SurfaceStatus.MISSING
    with pytest.raises(
        UnresolvedSurfacesError, match="plate.bore .faces of Extrusion."
    ):
        report.check()


def test_curved_face_merged_with_a_coaxial_bore_is_cut_out():
    plate = Part()
    plate.name.value = "plate"
    sketch = Sketch(plate.xy())
    plate.extrude(Rectangle.from_center_and_sides(sketch.origin, 60, 40), T)
    blind = Extrusion(Circle(Point(sketch, 0, 0), R), T, T / 2, cut=True)
    plate.add_operation(blind)
    plate.add_interface(PlaneFace(), on=blind.faces(), name="blind")
    # The same bore drilled through: the kernel returns each facet of the wall
    # as one face over the whole thickness, with no edge where the blind bore ended.
    plate.add_operation(Hole(Point(sketch, 0, 0), R, T))
    report = resolve_surfaces(plate).check()
    wall = report.surface("plate.blind")
    assert wall.status is SurfaceStatus.MERGED and wall.pieces == 1
    assert wall.expected_area == pytest.approx(
        ring(R, T / 2) + disc(R)
    )  # wall and floor
    assert wall.area == pytest.approx(ring(R, T / 2))  # the floor is gone
    assert wall.triangles[:, :, 2].min() == pytest.approx(T / 2)


def test_caps_of_cutting_features_are_floors_and_openings():
    plate = Part()
    plate.name.value = "plate"
    sketch = Sketch(plate.xy())
    plate.extrude(Rectangle.from_center_and_sides(sketch.origin, 60, 40), T)
    pocket = Extrusion(
        Rectangle.from_center_and_sides(Point(sketch, -15, 0), 10, 10), T, 5, cut=True
    )
    vent = Extrusion(Circle(Point(sketch, 15, 0), 3.0), T, 0, cut=True)
    plate.add_operations([pocket, vent])
    plate.add_interface(PlaneFace(), on=pocket.cap("start"), name="floor")
    plate.add_interface(PlaneFace(), on=pocket.sides(), name="pocket_walls")
    plate.add_interface(Opening(), on=vent.cap("end"), name="vent")
    report = resolve_surfaces(plate).check()

    floor = report.surface("plate.floor")
    assert floor.status is SurfaceStatus.INTACT
    assert floor.area == pytest.approx(100.0)
    assert floor.normal == pytest.approx((0, 0, 1))  # out of the body, into the pocket
    assert report.surface("plate.pocket_walls").area == pytest.approx(4 * 10 * (T - 5))

    # A through cut leaves no face at its cap: an opening, reported with the
    # outline of the cut and belonging to no patch of this body.
    opening = report.surface("plate.vent")
    assert opening.status is SurfaceStatus.OPEN
    assert opening.area == pytest.approx(disc(3.0))
    assert opening.centroid == pytest.approx((15, 0, T), abs=1e-6)
    assert report.bodies["plate"].names == ["floor", "pocket_walls", "walls"]
    assert opening.message in report.notes


def test_sides_all_or_swept_from_one_sketch_element():
    duct = Part()
    duct.name.value = "duct"
    section = Rectangle.from_center_and_sides(Sketch(duct.xy()).origin, W, H)
    volume = duct.extrude(section, L)
    duct.add_interface(PlaneFace(), on=volume.sides(section.lines[0]), name="floor")
    duct.add_interface(PlaneFace(), on=volume.sides(), name="walls_")
    report = resolve_surfaces(duct)
    floor = report.surface("duct.floor")
    assert floor.status is SurfaceStatus.INTACT
    assert floor.area == pytest.approx(W * L)
    assert floor.normal == pytest.approx((0, -1, 0))
    assert report.surface("duct.walls_").area == pytest.approx(2 * (W + H) * L)
    assert report.conflicts == ["duct.walls_ and duct.floor claim the same faces"]


def test_caps_are_read_off_the_solid_the_kernel_built():
    part = Part()
    part.name.value = "block"
    # castiron 0.4.0 builds a SYMMETRIC extrusion from 0 to its depth; wherever
    # the kernel puts the solid, its two ends along the sketch normal are the caps.
    block = Extrusion(
        Rectangle.from_center_and_sides(Sketch(part.xy()).origin, 10, 10),
        6,
        end_condition=ExtrudeEndCondition.SYMMETRIC,
    )
    part.add_operation(block)
    part.add_interface(PlaneFace(), on=block.cap("start"), name="bottom")
    part.add_interface(PlaneFace(), on=block.cap("end"), name="top")
    report = resolve_surfaces(part).check()
    bottom, top = report.surface("block.bottom"), report.surface("block.top")
    assert [bottom.status, top.status] == [SurfaceStatus.INTACT] * 2
    assert bottom.normal == pytest.approx((0, 0, -1))
    assert top.normal == pytest.approx((0, 0, 1))
    assert top.centroid[2] - bottom.centroid[2] == pytest.approx(6.0)


def test_caps_and_sides_of_a_loft():
    part = Part()
    part.name.value = "nozzle"
    wide = Rectangle.from_center_and_sides(Sketch(part.xy()).origin, 20, 20)
    narrow = Rectangle.from_center_and_sides(
        Sketch(part.xy().get_parallel_plane(30)).origin, 10, 10
    )
    nozzle = Loft([wide, narrow])
    part.add_operation(nozzle)
    part.add_interface(Opening(), on=nozzle.cap("start"), name="inlet")
    part.add_interface(Opening(), on=nozzle.cap("end"), name="outlet")
    part.add_interface(PlaneFace(), on=nozzle.sides(), name="skin")
    report = resolve_surfaces(part).check()
    assert report.surface("nozzle.inlet").area == pytest.approx(400.0)
    assert report.surface("nozzle.outlet").area == pytest.approx(100.0)
    assert report.surface("nozzle.outlet").normal == pytest.approx((0, 0, 1))
    assert report.bodies["nozzle"].names == [
        "inlet",
        "outlet",
        "skin",
    ]  # nothing is left


def bracket(holes=((-30, -12), (30, -12), (30, 12), (-30, 12))):
    """A bolted bracket: base plate, loaded pad, bolt holes, rounded corners."""
    part = Part()
    part.name.value = "bracket"
    sketch = Sketch(part.xy())
    base = part.extrude(Rectangle.from_center_and_sides(sketch.origin, 80, 40), T)
    pad = part.extrude(
        Rectangle.from_center_and_sides(Sketch(base.end_face_plane()).origin, 16, 16), 6
    )
    for number, (x, y) in enumerate(holes):
        hole = Hole(Point(sketch, x, y), 2.75, T)
        part.add_operation(hole)
        part.add_interface(
            PlaneFace(), on=hole.faces(), name=f"mount_{number}", group="mount"
        )
    corners = part.fillet_edges(2.0, edges=EdgeFinder(ParallelToAxisRule("Z")))
    part.add_interface(PlaneFace(), on=pad.cap("end"), name="seat")
    part.add_interface(PlaneFace(), on=corners.faces(), name="corners")
    return part


def test_bracket_resolves_every_named_surface():
    report = resolve_surfaces(bracket()).check()
    assert not report.conflicts
    for number in range(4):
        mount = report.surface(f"bracket.mount_{number}")
        assert mount.status is SurfaceStatus.INTACT
        assert mount.area == pytest.approx(ring(2.75, T))
    # The rounded corners of the pad trim its top; the seat stays one valid patch.
    seat = report.surface("bracket.seat")
    assert seat.status is SurfaceStatus.TRIMMED and seat.pieces == 1
    assert seat.normal == pytest.approx((0, 0, 1))
    assert seat.area == pytest.approx(16 * 16 - 4 * (4 - disc(2.0) / 4))
    # Eight rounded edges (four on the base, four on the pad), all of them found.
    corners = report.surface("bracket.corners")
    assert not corners.status.blocking and corners.pieces == 8
    assert corners.coverage == pytest.approx(1.0)
    # Every face of the body is in exactly one patch; "walls" is what is left.
    body = report.bodies["bracket"]
    assert body.names == [*(f"mount_{n}" for n in range(4)), "seat", "corners", "walls"]
    assert sum(area(body.patch(name)) for name in body.names) == pytest.approx(
        area(body.triangles)
    )


def test_bracket_with_more_holes_keeps_its_names():
    more = (*bracket.__defaults__[0], (0, -16), (0, 16))
    report = resolve_surfaces(bracket(more)).check()
    mounts = [s for s in report.surfaces if s.interface.startswith("mount_")]
    assert len(mounts) == 6
    assert all(s.status is SurfaceStatus.INTACT for s in mounts)
    assert report.surface("bracket.seat").status is SurfaceStatus.TRIMMED


def manifold(outlets=4):
    """The fluid in a manifold: a header and round outlets made by a pattern."""
    part = Part()
    part.name.value = "manifold"
    header = part.extrude(
        Rectangle.from_center_and_sides(Sketch(part.xy()).origin, W, H), L
    )
    stub = Extrusion(Circle(Point(Sketch(part.xz()), 0, 20), 5.0), 25)
    stubs = part.linear_pattern(stub, [0, 0, 1], outlets, 25)
    part.add_interface(Opening(), on=header.cap("start"), name="inlet")
    part.add_interface(Opening(), on=stubs.cap("end"), name="outlets")
    return part


@pytest.mark.parametrize("outlets", [3, 4])
def test_manifold_resolves_the_outlets_of_a_pattern(outlets, tmp_path):
    report = resolve_surfaces(manifold(outlets)).check()
    assert report.surface("manifold.inlet").status is SurfaceStatus.INTACT
    out = report.surface("manifold.outlets")
    # One round face per copy, as the pattern left them: whole, not "split".
    assert out.status is SurfaceStatus.INTACT and out.pieces == outlets
    assert out.area == pytest.approx(outlets * disc(5.0))
    assert out.normal == pytest.approx((0, -1, 0))
    body = report.bodies["manifold"]
    assert body.names == ["inlet", "outlets", "walls"]
    assert area(body.patch("walls")) == pytest.approx(
        area(body.triangles) - W * H - outlets * disc(5.0)
    )
    manifest = write_patches(report, tmp_path)
    assert [p["patch"] for p in manifest["parts"][0]["patches"]] == body.names


def test_exposed_interface_keeps_its_surface():
    duct = fluid_duct()
    system = Assembly()
    system.add_component(duct)
    exposed = system.expose(duct.interface("outlet"), as_="exhaust")
    assert exposed.surface is duct.interface("outlet").surface
    report = resolve_surfaces(system).check()  # the same reference, resolved once
    assert [s.name for s in report.surfaces] == ["duct.inlet", "duct.outlet"]
