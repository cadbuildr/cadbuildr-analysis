"""Mass properties of kernel bodies against closed forms."""

import numpy as np
import pytest

pytest.importorskip("castiron")

from cadbuildr.foundation import Circle, Part, Point, Rectangle, Sketch  # noqa: E402

from cadbuildr.analysis.mass import (  # noqa: E402
    bodies,
    combine,
    point_mass,
    solid_properties,
)


def body_of(part):
    part.name.value = "body"
    return bodies(part)["body"]


def test_block_mass_centre_and_inertia():
    part = Part()
    sketch = Sketch(part.xy())
    part.extrude(
        Rectangle.from_center_and_sides(Point(sketch, 10.0, 0.0), 20.0, 30.0), 50.0
    )
    props = solid_properties(body_of(part), 2700.0)
    a, b, c = 0.02, 0.03, 0.05
    mass = 2700.0 * a * b * c
    assert props.mass == pytest.approx(mass, rel=1e-12)
    assert props.centre == pytest.approx((0.01, 0.0, 0.025), abs=1e-12)
    expected = mass / 12 * np.diag([b**2 + c**2, a**2 + c**2, a**2 + b**2])
    assert props.inertia == pytest.approx(expected, rel=1e-10, abs=1e-15)
    # About a corner edge, by the parallel-axis theorem.
    assert props.about((0.0, 0.0, 0.0))[2, 2] == pytest.approx(
        expected[2, 2] + mass * 0.01**2, rel=1e-10
    )


def test_cylinder_inertia_within_the_polygon_the_kernel_sweeps():
    part = Part()
    part.extrude(Circle(Sketch(part.xy()).origin, 15.0), 80.0)
    props = solid_properties(body_of(part), 1000.0)
    r, h = 0.015, 0.08
    mass = 1000.0 * np.pi * r**2 * h
    # The kernel sweeps a 64-gon: 0.16 % less area than the circle.
    assert props.mass == pytest.approx(mass, rel=2e-3)
    assert props.inertia[2, 2] == pytest.approx(0.5 * mass * r**2, rel=4e-3)
    assert props.inertia[0, 0] == pytest.approx(
        mass * (3 * r**2 + h**2) / 12, rel=3e-3
    )
    assert props.principal()[0][0] == pytest.approx(props.inertia[2, 2], rel=1e-9)


def test_lumped_masses_move_the_centre():
    part = Part()
    part.extrude(
        Rectangle.from_center_and_sides(Sketch(part.xy()).origin, 10.0, 10.0), 100.0
    )
    tube = solid_properties(body_of(part), 1000.0)  # 10 g, centre at z = 50 mm
    both = combine([tube, point_mass(0.01, (0.0, 0.0, 0.1))])
    assert both.mass == pytest.approx(0.02)
    assert both.centre[2] == pytest.approx(0.075)
    slender = tube.inertia[0, 0] + 0.01 * 0.025**2 + 0.01 * 0.025**2
    assert both.inertia[0, 0] == pytest.approx(slender, rel=1e-10)
