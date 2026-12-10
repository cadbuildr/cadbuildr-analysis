"""An airframe designed in Foundation, its mass properties taken from the
kernel bodies and flown in RocketPy. The check that does not refer to the
model: with no drag and constant gravity, apogee has a closed form."""

import math
import os

import pytest

pytestmark = [
    pytest.mark.solver,
    pytest.mark.skipif(
        os.environ.get("CADBUILDR_RUN_SOLVERS") != "1",
        reason="set CADBUILDR_RUN_SOLVERS=1",
    ),
]
pytest.importorskip("rocketpy")

from cadbuildr.foundation import (  # noqa: E402
    Axis,
    Circle,
    Extrusion,
    Hole,
    Lathe,
    Line,
    Part,
    Point,
    Polygon,
    Sketch,
)

from cadbuildr.analysis.mass import (
    bodies,
    combine,
    point_mass,
    solid_properties,
)  # noqa: E402
from cadbuildr.analysis.backends.rocketpy_flight import (
    FlightStudy,
    Motor,
    fly,
)  # noqa: E402

R_OUT, R_IN, TUBE = 40.0, 37.0, 800.0  # mm
NOSE = 200.0


def airframe():
    part = Part()
    part.name.value = "airframe"
    base = Sketch(part.xy())
    part.extrude(Circle(base.origin, R_OUT), TUBE)
    part.add_operation(Hole(base.origin, R_IN, TUBE))
    side = Sketch(part.xz())
    nose = Polygon.from_points(side, [(0.0, TUBE), (R_OUT, TUBE), (0.0, TUBE + NOSE)])
    part.add_operation(
        Lathe(nose, Axis(Line(Point(side, 0.0, 0.0), Point(side, 0.0, 1.0))))
    )
    for sketch in (side, Sketch(part.yz())):
        for sign in (1.0, -1.0):
            fin = Polygon.from_points(
                sketch,
                [
                    (sign * R_IN, 0.0),
                    (sign * 110.0, 40.0),
                    (sign * 110.0, 100.0),
                    (sign * R_IN, 160.0),
                ],
            )
            part.add_operation(Extrusion(fin, 1.5, -1.5))
    return part


def test_airframe_flies_to_the_closed_form_apogee():
    body = bodies(airframe())["airframe"]
    structure = solid_properties(body, 2700.0)
    avionics = point_mass(0.4, (0.0, 0.0, 0.6))
    dry = combine([structure, avionics])
    radius = R_OUT * 1e-3  # the body tube: the reference for the drag coefficient
    thrust, burn, propellant = 300.0, 3.0, 1.0
    motor = Motor(
        thrust=[(0.0, thrust), (burn, thrust)],
        propellant_mass=propellant,
        position=0.15,
        chamber_radius=0.03,
        chamber_height=0.25,
        nozzle_radius=0.015,
    )
    study = FlightStudy(
        "drag-free check", motor, drag=0.0, rail_length=2.0, gravity=9.80665
    )
    result = fly(dry, radius, study)

    assert result.rocketpy_mass == pytest.approx(dry.mass, rel=1e-12)
    m0, m1, g = dry.mass + propellant, dry.mass, 9.80665
    ve = thrust * burn / propellant
    v_burnout = ve * math.log(m0 / m1) - g * burn
    h_burnout = (
        ve * burn - ve * burn * m1 / (m0 - m1) * math.log(m0 / m1) - 0.5 * g * burn**2
    )
    apogee = h_burnout + v_burnout**2 / (2 * g)
    assert result.burnout_speed == pytest.approx(v_burnout, rel=5e-3)
    assert result.apogee == pytest.approx(apogee, rel=5e-3)
