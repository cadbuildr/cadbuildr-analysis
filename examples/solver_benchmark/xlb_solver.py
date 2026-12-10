"""XLB (Apache-2.0, lattice Boltzmann on Warp / JAX) on the duct case.

No body mesh: the fluid body is cut into cubic cells and each boundary cell
takes the condition of the named patch it touches. Scope of this adapter:
bodies that fill their bounding box, with flat openings (the duct). A body of
any shape needs an inside test per cell, which is the voxel generation the
plan keeps next to the kernels.
"""

from __future__ import annotations

import numpy as np

NAME, LICENCE = "XLB", "Apache-2.0"


def version() -> str:
    from importlib.metadata import version as installed

    return installed("xlb")


def solve_duct(
    report,
    *,
    velocity,
    viscosity,
    cell_mm,
    lattice_speed=0.02,
    flow_throughs=6.0,
    backend="WARP",
):
    """Steady laminar flow through the one body of ``report`` from its
    ``inlet`` to its ``outlet``. Returns the kinematic pressure gradient
    (m/s2) over the downstream half, the two flow rates (m3/s) and sizes.

    ``lattice_speed`` is the mean velocity in lattice units. The method is
    weakly compressible: the density drop along the duct grows with its
    square, the number of steps with its inverse."""
    import xlb
    from xlb.compute_backend import ComputeBackend
    from xlb.grid import grid_factory
    from xlb.operator.boundary_condition import HalfwayBounceBackBC, RegularizedBC
    from xlb.operator.stepper import IncompressibleNavierStokesStepper
    from xlb.precision_policy import PrecisionPolicy

    (body,) = report.bodies.values()
    corners = body.triangles.reshape(-1, 3)
    low = corners.min(axis=0)
    shape = tuple(int(n) for n in np.round((corners.max(axis=0) - low) / cell_mm))
    cells = np.indices(shape).reshape(3, -1)
    centres = low[:, None] + (cells + 0.5) * cell_mm
    edge = ((cells == 0) | (cells == np.array(shape)[:, None] - 1)).sum(axis=0)

    def touching_plane(name: str) -> np.ndarray:
        surface = report.surface(f"{body.part}.{name}")
        gap = (np.array(surface.centroid)[:, None] - centres).T @ np.array(
            surface.normal
        )
        return gap < cell_mm

    # Cells on an edge of the body belong to the walls.
    inlet, outlet = (touching_plane(name) & (edge == 1) for name in ("inlet", "outlet"))
    walls = (edge > 0) & ~inlet & ~outlet
    # The inlet cells carry the whole flow rate (edge cells are wall cells).
    inflow = -np.array(report.surface(f"{body.part}.inlet").normal) * (
        lattice_speed * touching_plane("inlet").sum() / inlet.sum()
    )

    compute = ComputeBackend[backend]
    precision = PrecisionPolicy.FP32FP32
    lattice = xlb.velocity_set.D3Q19(
        precision_policy=precision, compute_backend=compute
    )
    xlb.init(
        velocity_set=lattice,
        default_backend=compute,
        default_precision_policy=precision,
    )
    grid = grid_factory(shape, compute_backend=compute)
    index = lambda mask: [list(map(int, row)) for row in cells[:, mask]]  # noqa: E731
    stepper = IncompressibleNavierStokesStepper(
        grid=grid,
        boundary_conditions=[
            HalfwayBounceBackBC(indices=index(walls)),
            RegularizedBC(
                "velocity", prescribed_value=tuple(inflow), indices=index(inlet)
            ),
            RegularizedBC("pressure", prescribed_value=1.0, indices=index(outlet)),
        ],
        collision_type="BGK",
    )
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
    # Same Reynolds number on the lattice: length in cells, velocity lattice_speed.
    lattice_viscosity = viscosity * (lattice_speed / velocity) / (cell_mm * 1e-3)
    omega = 1.0 / (3.0 * lattice_viscosity + 0.5)
    axis = int(np.argmax(np.abs(inflow)))
    steps = int(flow_throughs * shape[axis] / lattice_speed)
    for step in range(steps):
        f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, omega, step)
        f_0, f_1 = f_1, f_0

    f = f_0.numpy() if hasattr(f_0, "numpy") else np.asarray(f_0)
    rho = f.sum(axis=0)
    u = np.tensordot(lattice._c, f, axes=1) / rho
    to_si = velocity / lattice_speed
    along = [i for i in range(3) if i != axis]
    pressure = (rho.mean(axis=tuple(along)) - 1.0) / 3.0 * to_si**2  # cs2 = 1/3
    station = (np.arange(shape[axis]) + 0.5) * cell_mm * 1e-3
    developed = (station > 0.5 * station[-1]) & (station < 0.9 * station[-1])
    # Mass flux over the reference density: what a compressible method conserves.
    flow = (
        (rho * u[axis] * np.sign(inflow[axis])).sum(axis=tuple(along))
        * to_si
        * (cell_mm * 1e-3) ** 2
    )
    return {
        "pressure_gradient": float(
            -np.polyfit(station[developed], pressure[developed], 1)[0]
        ),
        "flow_in": float(flow[1]),
        "flow_out": float(flow[-2]),
        "cells": int(np.prod(shape)),
        "steps": steps,
        "relaxation_time": 1.0 / omega,
        "density_drop": float(rho.max() - rho.min()),
    }
