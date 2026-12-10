"""A small rocket airframe: mass properties from the Foundation bodies, flown
in RocketPy. Nothing about the mass is typed by hand: change the tube length
or the fin size and the centre of mass and the inertia follow.

    python rocket_flight.py

Needs RocketPy (``pip install rocketpy``).
"""

from __future__ import annotations

from cadbuildr.foundation import (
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

from cadbuildr.analysis.mass import bodies, combine, point_mass, solid_properties
from cadbuildr.analysis.backends.rocketpy_flight import FlightStudy, Motor, fly

R_OUT, R_IN, TUBE, NOSE, SPAN = 40.0, 37.0, 800.0, 200.0, 110.0  # mm
ALUMINIUM = 2700.0  # kg/m3


def airframe() -> Part:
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
                    (sign * SPAN, 40.0),
                    (sign * SPAN, 100.0),
                    (sign * R_IN, 160.0),
                ],
            )
            part.add_operation(Extrusion(fin, 1.5, -1.5))
    return part


def main() -> None:
    body = bodies(airframe())["airframe"]
    structure = solid_properties(body, ALUMINIUM)
    dry = combine([structure, point_mass(0.4, (0.0, 0.0, 0.6))])  # avionics bay
    print(
        f"airframe {structure.mass:.3f} kg, dry {dry.mass:.3f} kg, CG at z = {dry.centre[2] * 1e3:.1f} mm"
    )
    print("inertia about the CG (kg m2):", dry.inertia.diagonal().round(5))
    motor = Motor(
        thrust=[(0.0, 300.0), (3.0, 300.0)],
        propellant_mass=1.0,
        position=0.15,
        chamber_radius=0.03,
        chamber_height=0.25,
        nozzle_radius=0.015,
    )
    fins = {
        "n": 4,
        "root_chord": 0.16,
        "tip_chord": 0.06,
        "span": (SPAN - R_OUT) * 1e-3,
        "position": 0.16,
        "sweep_length": 0.04,
    }
    nose = {"length": NOSE * 1e-3, "kind": "conical", "position": (TUBE + NOSE) * 1e-3}
    study = FlightStudy(
        "first flight", motor, drag=0.45, rail_length=2.0, fins=fins, nose=nose
    )
    result = fly(dry, R_OUT * 1e-3, study)
    print(
        f"apogee {result.apogee:.0f} m at {result.apogee_time:.1f} s, max speed {result.max_speed:.0f} m/s"
    )
    print(f"rail exit speed {result.rail_exit_speed:.1f} m/s")


if __name__ == "__main__":
    main()
