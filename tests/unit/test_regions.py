"""Derived regions: the air of an enclosure closed at its vents, a pipe closed
at its ports, a far-field box, contact pairs and rotating zones, all named by
the DAG."""

import json
import math

import numpy as np
import pytest

pytest.importorskip("castiron")

from cadbuildr.foundation import (  # noqa: E402
    Anchor,
    Assembly,
    Circle,
    Extrusion,
    Part,
    Sketch,
)
from cadbuildr.foundation.gen.models import RevoluteJoint  # noqa: E402
from cadbuildr.foundation.interfaces import Interface  # noqa: E402

from cadbuildr.analysis.surfaces import (  # noqa: E402
    SurfaceStatus,
    UnresolvedSurfacesError,
    contact_pairs,
    fluid_region,
    rotating_zones,
    write_patches,
)

from cadbuildr.analysis.examples import enclosure_regions as example  # noqa: E402

SINK = 1e-4  # of the design's diagonal: how far a cap sits inside its opening


class Port(Interface):
    """Stands for the stdlib ``Port``: openings are recognised by type name."""

    PARAMS = ("kind", "size")


def area(triangles):
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    return 0.5 * np.linalg.norm(cross, axis=1).sum()


def volume(triangles):
    cross = np.cross(triangles[:, 1], triangles[:, 2])
    return np.einsum("ij,ij->", triangles[:, 0], cross) / 6.0


def pipe(outer=10.0, bore=8.0, length=50.0, ports=("inlet", "outlet")):
    part = Part()
    part.name.value = "pipe"
    sketch = Sketch(part.xy())
    tube = part.extrude(Circle(sketch.origin, outer), length)
    part.add_operation(Extrusion(Circle(sketch.origin, bore), length, cut=True))
    ends = {
        "inlet": Anchor.from_plane(part.xy(), "inlet").flipped(""),
        "outlet": Anchor.from_plane(tube.end_face_plane(), "outlet"),
    }
    for name in ports:
        ends[name].name.value = name
        part.add_interface(Port(kind="tube", size="16x1"), ends[name])
    return part


def test_enclosure_air_is_closed_at_its_vents():
    w, d, h = example.CASE
    t = example.WALL
    report = fluid_region(example.enclosure(), name="air").check()
    air = report.bodies["air"]
    assert air.names == ["vent_in", "fan", "case", "pcb", "cpu", "heatsink"]

    vent, fan = report.surface("air.vent_in"), report.surface("air.fan")
    assert vent.status is fan.status is SurfaceStatus.INTACT
    assert vent.interface_type == "Opening"
    assert vent.area == pytest.approx(example.VENT[0] * example.VENT[1])
    assert fan.area == pytest.approx(math.pi * example.FAN_RADIUS**2, rel=0.01)
    # Out of the air, a hair inside the outer face of each wall.
    assert vent.normal == pytest.approx((1, 0, 0))
    assert fan.normal == pytest.approx((-1, 0, 0))
    assert vent.centroid == pytest.approx((w / 2, 0, h / 2), abs=0.05)
    assert fan.centroid == pytest.approx((-w / 2, 0, h / 2), abs=0.05)

    blocks = (example.PCB, example.CPU, example.HEATSINK)
    inside = (w - 2 * t) * (d - 2 * t) * (h - 2 * t) - sum(
        a * b * c for a, b, c in blocks
    )
    openings = t * (vent.area + fan.area)
    assert volume(air.triangles) == pytest.approx(inside + openings, rel=1e-3)
    # Solid-to-air interfaces: the heatsink is wet everywhere but on the cpu.
    hx, hy, hz = example.HEATSINK
    cpu_top = example.CPU[0] * example.CPU[1]
    assert area(air.patch("heatsink")) == pytest.approx(
        2 * hx * hy + 2 * (hx + hy) * hz - cpu_top
    )


def test_air_exports_as_named_patches(tmp_path):
    manifest = write_patches(fluid_region(example.enclosure(), name="air"), tmp_path)
    text = (tmp_path / "air.stl").read_text()
    solids = [l.split()[1] for l in text.splitlines() if l.startswith("solid ")]
    assert solids == ["vent_in", "fan", "case", "pcb", "cpu", "heatsink"]
    (part,) = json.loads((tmp_path / "patches.json").read_text())["parts"]
    kinds = {p["patch"]: p["kind"] for p in part["patches"]}
    assert kinds["fan"] == "interface" and kinds["pcb"] == "component"
    assert manifest["parts"][0]["patches"][0]["interface_type"] == "Opening"


def test_pipe_is_closed_at_its_ports():
    report = fluid_region(pipe()).check()
    fluid = report.bodies["fluid"]
    assert fluid.names == ["inlet", "outlet", "pipe"]
    inlet, outlet = report.surface("fluid.inlet"), report.surface("fluid.outlet")
    assert inlet.interface_type == "Port"
    assert inlet.normal == pytest.approx((0, 0, -1))
    assert outlet.normal == pytest.approx((0, 0, 1))
    assert outlet.area == pytest.approx(math.pi * 8.0**2, rel=0.01)
    assert volume(fluid.triangles) == pytest.approx(math.pi * 8.0**2 * 50.0, rel=0.01)

    longer = fluid_region(pipe(length=80.0)).check()
    assert longer.bodies["fluid"].names == fluid.names
    assert longer.surface("fluid.outlet").centroid[2] == pytest.approx(80.0, abs=0.05)


def test_an_open_cavity_stops_before_the_solver():
    report = fluid_region(pipe(ports=("inlet",)))
    assert not report.ok and "no closed cavity" in report.errors[-1]
    with pytest.raises(UnresolvedSurfacesError):
        write_patches(report, "unused")


def test_an_opening_that_closes_nothing_is_missing():
    part = pipe()
    part.add_interface(Port(), Anchor.from_plane(part.xz(), "side"))
    report = fluid_region(part)
    assert report.surface("fluid.side").status is SurfaceStatus.MISSING
    assert report.bodies["fluid"].names == ["inlet", "outlet", "pipe"]
    assert not report.ok


def test_farfield_box_with_a_symmetry_plane():
    w, d, h = example.CASE
    report = fluid_region(
        example.enclosure(),
        farfield=[[100, 200], [50, 50], [50, 50]],
        symmetry="xz",
        name="air",
    ).check()
    air = report.bodies["air"]
    assert air.names[:6] == ["xmin", "xmax", "symmetry", "ymax", "zmin", "zmax"]
    assert set(air.names[6:]) == {"case", "pcb", "cpu", "heatsink"}
    assert air.kinds["symmetry"] == "symmetry" and air.kinds["xmin"] == "far field"
    assert area(air.patch("xmin")) == pytest.approx((d / 2 + 50) * (h + 100))
    points = air.triangles.reshape(-1, 3)
    assert points.min(axis=0) == pytest.approx((-w / 2 - 100, 0, -50))
    assert points.max(axis=0) == pytest.approx((w / 2 + 200, d / 2 + 50, h + 50))
    # Openings stay open: the air inside is part of the domain.
    assert not report.surfaces


def test_contact_pairs_from_joints_and_touching_faces():
    pairs = {p.name: p for p in contact_pairs(example.enclosure())}
    assert set(pairs) == {"case|pcb", "pcb|cpu", "cpu|heatsink"}
    pair = pairs["cpu|heatsink"]
    assert pair.joint == "RigidJoint"
    assert pair.interfaces[0] == "top"
    assert pair.area == pytest.approx(example.CPU[0] * example.CPU[1])
    assert area(pair.triangles_a) == pytest.approx(pair.area)
    assert pairs["case|pcb"].area == pytest.approx(example.PCB[0] * example.PCB[1])

    # Touching without a joint is still a pair; apart, it is none.
    stack = Assembly()
    lower, upper = example.block("lower", (20, 20, 5)), example.block(
        "upper", (10, 10, 5)
    )
    upper.translate_z(5.0)
    stack.add_component(lower)
    stack.add_component(upper)
    (pair,) = contact_pairs(stack)
    assert (pair.name, pair.joint, pair.area) == (
        "lower|upper",
        None,
        pytest.approx(100.0),
    )
    upper.translate_z(1.0)
    assert contact_pairs(stack) == []


def test_rotating_zone_from_a_revolute_joint():
    pump = Assembly()
    housing = example.block("housing", (60, 60, 10))
    impeller = Part()
    impeller.name.value = "impeller"
    impeller.extrude(Circle(Sketch(impeller.xy()).origin, 12.0), 6.0)
    seat = Anchor.from_plane(impeller.xy(), "seat")
    impeller.add_anchor(seat)
    pump.add_component(housing)
    pump.add_joint(
        RevoluteJoint(
            parent_anchor=housing.interface("top").anchor, child_anchor=seat, flip=False
        )
    )
    (zone,) = rotating_zones(pump)
    assert zone.component == "impeller"
    assert zone.origin == pytest.approx((0, 0, 10))
    assert zone.axis == pytest.approx((0, 0, 1))
    assert zone.radius == pytest.approx(12.0)
    assert (zone.start, zone.end) == pytest.approx((0.0, 6.0))
