"""Reference kinds beyond the cap of an adding extrusion: sides (all, or one
sketch element's), every face of a feature (holes, pockets, bosses, revolved
walls), faces of a feature on a plane, and caps of cutting extrusions."""

import math

import numpy as np
import pytest

pytest.importorskip("castiron")

from cadbuildr.foundation import (  # noqa: E402
    Assembly,
    Axis,
    Circle,
    Extrusion,
    Hole,
    Lathe,
    Line,
    Part,
    Point,
    Polygon,
    Rectangle,
    Sketch,
)

from cadbuildr.analysis.surfaces import (  # noqa: E402
    LoadFace,
    Opening,
    Support,
    SurfaceStatus,
    WettedFace,
    add_cap_interface,
    resolve_surfaces,
)

W, D, T = 60.0, 40.0, 10.0  # plate
SEGMENTS = 64  # castiron sweeps a circle as a 64-gon


def polygon_area(radius, n=SEGMENTS):
    return 0.5 * n * radius * radius * math.sin(2 * math.pi / n)


def polygon_perimeter(radius, n=SEGMENTS):
    return 2 * n * radius * math.sin(math.pi / n)


def plate():
    part = Part()
    part.name.value = "plate"
    sketch = Sketch(part.xy())
    outline = Rectangle.from_center_and_sides(sketch.origin, W, D)
    base = part.extrude(outline, T)
    return part, sketch, outline, base


def normals(triangles):
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    return cross / np.linalg.norm(cross, axis=1)[:, None]


def test_all_sides_of_an_extrusion():
    part, _, _, base = plate()
    part.add_interface(Support(), on=base.sides(), name="rim")
    rim = resolve_surfaces(part).check().surface("plate.rim")
    assert rim.status is SurfaceStatus.INTACT
    assert rim.area == pytest.approx(2 * (W + D) * T)
    assert rim.expected_area == pytest.approx(2 * (W + D) * T)
    assert rim.pieces == 1
    assert rim.normal is None  # four directions: no single outward normal


def test_side_swept_from_one_line_of_the_profile():
    part, _, outline, base = plate()
    part.add_interface(Support(), on=base.sides(outline.lines[0]), name="front")
    part.add_interface(LoadFace(), on=base.sides(outline.lines[2]), name="back")
    report = resolve_surfaces(part).check()
    front, back = report.surface("plate.front"), report.surface("plate.back")
    for face in (front, back):
        assert face.status is SurfaceStatus.INTACT
        assert face.area == pytest.approx(W * T)
    # lines[0] runs along the -Y edge of the rectangle, lines[2] along +Y.
    assert front.normal == pytest.approx((0, -1, 0), abs=1e-9)
    assert back.normal == pytest.approx((0, 1, 0), abs=1e-9)
    assert report.bodies["plate"].names == ["front", "back", "walls"]


def test_side_swept_from_a_circle_among_other_shapes():
    part = Part()
    part.name.value = "lug"
    sketch = Sketch(part.xy())
    boss = Circle(Point(sketch, 0.0, 0.0), 12.0)
    body = part.extrude(
        Rectangle.from_center_and_sides(Point(sketch, 20.0, 0.0), 40.0, 24.0), 8.0
    )
    pin = part.extrude(boss, 20.0)
    part.add_interface(LoadFace(), on=pin.sides(boss), name="journal")
    part.add_interface(Support(), on=body.sides(), name="flanks")
    report = resolve_surfaces(part).check()
    journal = report.surface("lug.journal")
    # The lower 8 mm of the pin is inside the body, which was built first: the
    # pin left 12 of its 20 mm, plus the part of the lower wall that sticks out
    # of the rectangle, and nothing later trims that.
    assert journal.status is SurfaceStatus.INTACT
    assert journal.area > polygon_perimeter(12.0) * 12.0 - 1e-6
    assert journal.area < polygon_perimeter(12.0) * 20.0
    radial = np.linalg.norm(journal.triangles.reshape(-1, 3)[:, :2], axis=1)
    assert radial == pytest.approx(12.0)


def test_every_face_of_a_through_hole():
    part, sketch, _, _ = plate()
    hole = Hole(Point(sketch, 10.0, 0.0), 6.0, T)
    part.add_operation(hole)
    part.add_interface(Support(), on=hole.faces(), name="bore")
    report = resolve_surfaces(part).check()
    bore = report.surface("plate.bore")
    assert bore.status is SurfaceStatus.INTACT
    assert bore.area == pytest.approx(polygon_perimeter(6.0) * T)
    assert bore.expected_area == pytest.approx(bore.area)
    # The wall of a hole faces its axis.
    centre = np.array([10.0, 0.0, 0.0])
    to_axis = centre - bore.triangles.mean(axis=1)
    to_axis[:, 2] = 0.0
    assert (np.einsum("ij,ij->i", normals(bore.triangles), to_axis) > 0).all()
    assert bore.message.startswith("plate.bore (faces of Extrusion)")


def test_pocket_floor_and_walls():
    part, sketch, _, _ = plate()
    pocket = Extrusion(
        Rectangle.from_center_and_sides(Point(sketch, 0.0, 0.0), 20.0, 10.0),
        T,
        T - 4.0,
        cut=True,
    )
    part.add_operation(pocket)
    add_cap_interface(part, "floor", pocket, "start", LoadFace())
    part.add_interface(WettedFace(), on=pocket.sides(), name="pocket_walls")
    report = resolve_surfaces(part).check()
    floor = report.surface("plate.floor")
    assert floor.status is SurfaceStatus.INTACT
    assert floor.area == pytest.approx(20.0 * 10.0)
    assert floor.normal == pytest.approx((0, 0, 1))  # up, out of the plate
    assert floor.centroid[2] == pytest.approx(T - 4.0)
    walls = report.surface("plate.pocket_walls")
    assert walls.area == pytest.approx(2 * (20.0 + 10.0) * 4.0)
    # The far cap of the tool is flush with the top of the plate: no face of
    # the body there, only the opening the cut leaves.
    part2, sketch2, _, _ = plate()
    pocket2 = Extrusion(
        Rectangle.from_center_and_sides(Point(sketch2, 0.0, 0.0), 20.0, 10.0),
        T,
        T - 4.0,
        cut=True,
    )
    part2.add_operation(pocket2)
    add_cap_interface(part2, "nothing", pocket2, "end", LoadFace())
    report2 = resolve_surfaces(part2)
    assert report2.surface("plate.nothing").status is SurfaceStatus.OPEN


def test_every_face_of_a_boss():
    part, sketch, _, _ = plate()
    boss = Extrusion(Circle(Point(sketch, -15.0, 5.0), 5.0), T + 6.0, T)
    part.add_operation(boss)
    part.add_interface(LoadFace(), on=boss.faces(), name="boss")
    report = resolve_surfaces(part).check()
    surface = report.surface("plate.boss")
    # The wall and the top; the cap sitting on the plate leaves nothing.
    assert surface.area == pytest.approx(
        polygon_perimeter(5.0) * 6.0 + polygon_area(5.0)
    )
    assert surface.pieces == 1
    assert report.notes == []


def test_face_of_a_feature_inside_a_larger_face_is_cut_out_of_it():
    part, sketch, _, _ = plate()
    # Sketched on the same plane as the plate: the boss starts at z = 0, so its
    # lower cap lies inside the underside of the plate, one flat face. The
    # resolver cuts the disc out of that face along the boss outline.
    boss = part.extrude(Circle(Point(sketch, -15.0, 5.0), 5.0), T + 6.0)
    part.add_interface(LoadFace(), on=boss.faces(), name="boss")
    report = resolve_surfaces(part).check()
    surface = report.surface("plate.boss")
    assert surface.status is SurfaceStatus.MERGED
    assert surface.area == pytest.approx(
        polygon_perimeter(5.0) * 6.0 + 2 * polygon_area(5.0)
    )
    assert "cut out of it along that outline" in report.notes[0]
    # Asked for on its own plane, the same face cannot be delimited: an error.
    part2, sketch2, _, _ = plate()
    boss2 = part2.extrude(Circle(Point(sketch2, -15.0, 5.0), 5.0), T + 6.0)
    part2.add_interface(Support(), on=boss2.faces(part2.xy()), name="foot")
    foot = resolve_surfaces(part2).surface("plate.foot")
    assert foot.status is SurfaceStatus.MERGED


def revolved_nozzle():
    """The gas inside a converging-diverging nozzle: a profile in the XZ plane
    revolved about Z. Inlet at z = 0, throat at z = 30, exit at z = 80."""
    part = Part()
    part.name.value = "gas"
    sketch = Sketch(part.xz())
    profile = Polygon.from_points(
        sketch, [(0.0, 0.0), (20.0, 0.0), (8.0, 30.0), (16.0, 80.0), (0.0, 80.0)]
    )
    gas = Lathe(profile, Axis(Line(Point(sketch, 0.0, 0.0), Point(sketch, 0.0, 1.0))))
    part.add_operation(gas)
    return part, gas


def test_faces_of_a_revolved_body_on_a_plane():
    part, gas = revolved_nozzle()
    exit_plane = part.xy().get_parallel_plane(80.0, "exit_plane")
    part.add_interface(Opening(), on=gas.faces(part.xy()), name="inlet")
    part.add_interface(Opening(), on=gas.faces(exit_plane), name="exit")
    report = resolve_surfaces(part).check()
    inlet, exit_ = report.surface("gas.inlet"), report.surface("gas.exit")
    assert inlet.area == pytest.approx(polygon_area(20.0), rel=1e-6)
    assert exit_.area == pytest.approx(polygon_area(16.0), rel=1e-6)
    assert inlet.normal == pytest.approx((0, 0, -1), abs=1e-6)
    assert exit_.normal == pytest.approx((0, 0, 1), abs=1e-6)
    assert report.bodies["gas"].names == ["inlet", "exit", "walls"]
    assert "faces on plane 'exit_plane' of Lathe" in exit_.message


def test_element_of_a_tapered_extrusion_is_reported():
    part = Part()
    part.name.value = "wedge"
    sketch = Sketch(part.xy())
    outline = Rectangle.from_center_and_sides(sketch.origin, 20.0, 20.0)
    body = Extrusion(outline, 10.0, taper=0.5)
    part.add_operation(body)
    part.add_interface(Support(), on=body.sides(outline.lines[0]), name="face")
    part.add_interface(Support(), on=body.sides(), name="all")
    report = resolve_surfaces(part)
    assert report.surface("wedge.face").status is SurfaceStatus.UNSUPPORTED
    assert "straight extrusions" in report.surface("wedge.face").message
    assert report.surface("wedge.all").status is SurfaceStatus.INTACT
