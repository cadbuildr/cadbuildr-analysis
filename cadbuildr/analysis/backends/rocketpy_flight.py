"""RocketPy adapter: a flight simulation whose mass, centre of mass and
inertia come from the design's bodies.

What the design gives (exact, from the kernel bodies, see :mod:`..mass`): the
dry mass, its centre and its inertia tensor. What the study gives, because the geometry
does not carry it: the reference radius, the motor (thrust curve, propellant mass and its position),
the drag curve, aerodynamic surfaces and the launch rail. The adapter refuses
inputs it would otherwise have to guess.

Subset: one rigid airframe flying along the design's +Z axis, a solid motor
modelled as RocketPy's ``GenericMotor``, standard atmosphere, no wind.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..mass import MassProperties

__all__ = ["FlightResult", "FlightStudy", "Motor", "RocketPyUnavailableError", "fly"]


class RocketPyUnavailableError(RuntimeError):
    """RocketPy is not installed (``pip install rocketpy``)."""


@dataclass(frozen=True)
class Motor:
    """A solid motor: ``thrust`` as ``[(t s, N), ...]``, propellant ``mass``
    (kg) burnt evenly over the curve, its centre at ``position`` (m along +Z,
    design coordinates)."""

    thrust: Sequence[Tuple[float, float]]
    propellant_mass: float
    position: float
    chamber_radius: float
    chamber_height: float
    nozzle_radius: float

    @property
    def burn_time(self) -> float:
        return float(self.thrust[-1][0])


@dataclass
class FlightStudy:
    name: str
    motor: Motor
    drag: Any = 0.0  # Cd, a constant or [(Mach, Cd), ...]
    rail_length: float = 1.0  # m
    inclination: float = 90.0  # degrees from horizontal
    elevation: float = 0.0  # m above sea level
    gravity: Optional[
        float
    ] = None  # m/s2, constant; None: RocketPy's model (varies with height)
    fins: Optional[
        Dict[str, Any]
    ] = None  # RocketPy add_trapezoidal_fins arguments (positions in m, +Z design axis)
    nose: Optional[Dict[str, Any]] = None  # RocketPy add_nose arguments

    def problems(self) -> List[str]:
        errors = []
        if not self.motor.thrust or self.motor.thrust[0][0] != 0.0:
            errors.append("the thrust curve must start at t = 0")
        if self.motor.propellant_mass <= 0:
            errors.append("the motor has no propellant mass")
        if not 0 < self.inclination <= 90:
            errors.append("inclination must be in (0, 90] degrees")
        return errors


@dataclass
class FlightResult:
    apogee: float  # m above the launch site
    apogee_time: float  # s
    max_speed: float  # m/s
    burnout_speed: float  # m/s
    rail_exit_speed: float  # m/s
    dry: MassProperties
    rocketpy_mass: float  # kg, RocketPy's dry mass (must equal ours)
    rocketpy_inertia: Tuple[float, float, float]  # kg m2, about the dry centre of mass
    trajectory: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 4))
    )  # t, x, y, z


def fly(
    dry: MassProperties, radius: float, study: FlightStudy, *, max_time: float = 600.0
) -> FlightResult:
    """Simulate the flight. ``dry``: mass properties of everything but the
    propellant (bodies and lumped masses, see :func:`..mass.combine`);
    ``radius``: the aerodynamic reference radius (m), usually the body tube's."""
    try:
        from rocketpy import Environment, Flight, GenericMotor, Rocket
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RocketPyUnavailableError(
            "flight simulation needs RocketPy: pip install rocketpy"
        ) from exc
    errors = study.problems()
    if errors:
        raise ValueError(
            f"flight study '{study.name}' cannot run:\n  - " + "\n  - ".join(errors)
        )
    motor = study.motor
    env = Environment(
        latitude=0.0, longitude=0.0, elevation=study.elevation, gravity=study.gravity
    )
    env.set_atmospheric_model(type="standard_atmosphere")
    generic = GenericMotor(
        thrust_source=[list(row) for row in motor.thrust],
        burn_time=motor.burn_time,
        chamber_radius=motor.chamber_radius,
        chamber_height=motor.chamber_height,
        chamber_position=0.0,
        propellant_initial_mass=motor.propellant_mass,
        nozzle_radius=motor.nozzle_radius,
        dry_mass=0.0,
        center_of_dry_mass_position=0.0,
        dry_inertia=(0.0, 0.0, 0.0),
        nozzle_position=-0.5 * motor.chamber_height,
        coordinate_system_orientation="nozzle_to_combustion_chamber",
    )
    ixx, iyy, izz = np.diag(dry.inertia)
    rocket = Rocket(
        radius=radius,
        mass=dry.mass,
        inertia=(float(ixx), float(iyy), float(izz)),
        power_off_drag=study.drag,
        power_on_drag=study.drag,
        center_of_mass_without_motor=float(dry.centre[2]),
        coordinate_system_orientation="tail_to_nose",
    )
    rocket.add_motor(generic, position=motor.position)
    if study.nose:
        rocket.add_nose(**study.nose)
    if study.fins:
        rocket.add_trapezoidal_fins(**study.fins)
    flight = Flight(
        rocket=rocket,
        environment=env,
        rail_length=study.rail_length,
        inclination=study.inclination,
        heading=0.0,
        max_time=max_time,
        terminate_on_apogee=True,
    )
    burnout = float(flight.speed(motor.burn_time))
    trajectory = np.array(
        [
            [t, flight.x(t), flight.y(t), flight.z(t) - env.elevation]
            for t in np.linspace(0, flight.apogee_time, 200)
        ]
    )
    return FlightResult(
        apogee=float(flight.apogee - env.elevation),
        apogee_time=float(flight.apogee_time),
        max_speed=float(flight.max_speed),
        burnout_speed=burnout,
        rail_exit_speed=float(flight.out_of_rail_velocity),
        dry=dry,
        rocketpy_mass=float(rocket.mass),
        rocketpy_inertia=(
            float(rocket.dry_I_11),
            float(rocket.dry_I_22),
            float(rocket.dry_I_33),
        ),
        trajectory=trajectory,
    )
