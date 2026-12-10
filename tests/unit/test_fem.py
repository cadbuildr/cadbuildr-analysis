"""Studies solved in-process on meshes with named patches, against closed
forms and against balances that do not refer to the model (reactions against
loads, heat in against heat out)."""

import math

import numpy as np
import pytest

pytest.importorskip("castiron")
pytest.importorskip("gmsh")
pytest.importorskip("skfem")

from cadbuildr.foundation import (  # noqa: E402
    Circle,
    Extrusion,
    Hole,
    Part,
    Point,
    Rectangle,
    Sketch,
)

from cadbuildr.analysis.meshing import mesh_body  # noqa: E402
from cadbuildr.analysis.backends.fem import (  # noqa: E402
    solve_modal,
    solve_structural,
    solve_thermal,
)
from cadbuildr.foundation.materials import find_material
from cadbuildr.analysis.studies import (  # noqa: E402
    Convection,
    Fixed,
    Force,
    HeatPower,
    ModalStudy,
    Pressure,
    StructuralStudy,
    StudyError,
    Symmetry,
    Temperature,
    ThermalStudy,
)
from cadbuildr.analysis.surfaces import (  # noqa: E402
    LoadFace,
    Support,
    SymmetryPlane,
    WettedFace,
    add_cap_interface,
    resolve_surfaces,
)

STEEL = find_material("s235")
B, H, L = 10.0, 20.0, 200.0  # mm


def beam(length=L):
    part = Part()
    part.name.value = "beam"
    sketch = Sketch(part.xy())
    body = part.extrude(Rectangle.from_center_and_sides(sketch.origin, B, H), length)
    add_cap_interface(part, "root", body, "start", Support())
    add_cap_interface(part, "tip", body, "end", LoadFace())
    return part


def meshed(part, name, size):
    report = resolve_surfaces(part).check()
    return mesh_body(report.bodies[name], size=size, dag_hash=report.dag_hash)


@pytest.fixture(scope="module")
def beam_mesh():
    return meshed(beam(), "beam", 5.0)


TIP_LOAD = StructuralStudy(
    supports={"root": Fixed()},
    loads={"tip": Force((0.0, -100.0, 0.0))},
    materials={"beam": STEEL.key},
    name="tip load",
)


def test_cantilever_deflection_and_equilibrium(beam_mesh):
    result = solve_structural(beam_mesh, TIP_LOAD).check_equilibrium()
    inertia = B * H**3 / 12 * 1e-12
    bending = 100.0 * (L * 1e-3) ** 3 / (3 * STEEL.young_modulus * inertia)
    shear_modulus = STEEL.young_modulus / (2 * (1 + STEEL.poisson_ratio))
    shear = 1.2 * 100.0 * L * 1e-3 / (shear_modulus * B * H * 1e-6)
    # Between Euler-Bernoulli and Timoshenko (the clamp stiffens the root a little).
    assert -(bending + shear) < result.patch_displacement("tip")[1] < -bending
    assert result.reactions["root"] == pytest.approx((0.0, 100.0, 0.0), abs=1e-6)
    assert result.applied["tip"] == pytest.approx((0.0, -100.0, 0.0), abs=1e-9)
    assert result.strain_energy == pytest.approx(
        0.5 * 100.0 * -result.patch_displacement("tip")[1], rel=1e-3
    )
    # Bending stress at the root, M c / I = 30 MPa, within the mesh's reach.
    assert 0.8 * 30e6 < result.max_von_mises < 1.3 * 30e6


def test_study_reruns_unchanged_after_a_dimension_edit():
    longer = meshed(beam(length=300.0), "beam", 6.0)
    result = solve_structural(longer, TIP_LOAD).check_equilibrium()
    inertia = B * H**3 / 12 * 1e-12
    bending = 100.0 * 0.3**3 / (3 * STEEL.young_modulus * inertia)
    assert result.patch_displacement("tip")[1] == pytest.approx(-bending, rel=0.02)


def test_study_naming_a_missing_surface_is_refused_before_solving(beam_mesh):
    study = StructuralStudy(
        supports={"root": Fixed()},
        loads={"tipp": Pressure(1e5)},
        materials={"beam": STEEL.key},
        name="typo",
    )
    with pytest.raises(StudyError, match="'tipp': the mesh has no such patch"):
        solve_structural(beam_mesh, study)


def test_acceleration_load_balances_the_weight(beam_mesh):
    study = StructuralStudy(
        supports={"root": Fixed()},
        materials={"beam": STEEL.key},
        acceleration=(0.0, -9.81, 0.0),
        name="own weight",
    )
    result = solve_structural(beam_mesh, study).check_equilibrium()
    weight = STEEL.density * beam_mesh.volume * 9.81
    assert result.reactions["root"][1] == pytest.approx(weight, rel=1e-9)


def test_cantilever_and_free_frequencies(beam_mesh):
    area, length = B * H * 1e-6, L * 1e-3

    def bernoulli(root, inertia):
        return (
            root**2
            / (2 * math.pi * length**2)
            * math.sqrt(STEEL.young_modulus * inertia / (STEEL.density * area))
        )

    weak, strong = H * B**3 / 12 * 1e-12, B * H**3 / 12 * 1e-12
    held = solve_modal(
        beam_mesh,
        ModalStudy(
            supports={"root": Fixed()},
            materials={"beam": STEEL.key},
            modes=2,
            name="cantilever",
        ),
    )
    assert held.frequencies == pytest.approx(
        [bernoulli(1.875104, weak), bernoulli(1.875104, strong)], rel=0.01
    )
    assert not held.free
    free = solve_modal(
        beam_mesh, ModalStudy(materials={"beam": STEEL.key}, modes=1, name="in flight")
    )
    assert free.free
    # First free-free bending; a short beam sits a little under Euler-Bernoulli.
    assert free.frequencies[0] == pytest.approx(bernoulli(4.730041, weak), rel=0.02)
    assert np.linalg.norm(held.shapes[0], axis=1).max() == pytest.approx(1.0)


def test_conduction_with_convection_and_heat_balance(beam_mesh):
    k, length, area = STEEL.thermal_conductivity, L * 1e-3, B * H * 1e-6
    study = ThermalStudy(
        boundaries={"root": Temperature(100.0), "tip": Convection(50.0, 20.0)},
        materials={"beam": STEEL.key},
        name="bar",
    )
    result = solve_thermal(beam_mesh, study).check_balance()
    tip = (100.0 * k / length + 50.0 * 20.0) / (k / length + 50.0)
    assert result.patch_temperature("tip") == pytest.approx(tip, rel=1e-9)
    assert result.heat_flow["root"] == pytest.approx(
        50.0 * (tip - 20.0) * area, rel=1e-9
    )
    assert result.heat_flow["tip"] == pytest.approx(-result.heat_flow["root"], rel=1e-9)
    powered = ThermalStudy(
        sources={"root": HeatPower(2.0)},
        boundaries={"tip": Temperature(20.0)},
        materials={"beam": STEEL.key},
        name="heater",
    )
    hot = solve_thermal(beam_mesh, powered).check_balance()
    assert hot.patch_temperature("root") == pytest.approx(
        20.0 + 2.0 * length / (k * area), rel=1e-9
    )


RI, RO, DEPTH = 20.0, 30.0, 8.0


def quarter_tube():
    """A quarter of a thick-walled tube, cut out of the full tube by two
    blocks: the faces those cuts leave are its symmetry planes."""
    part = Part()
    part.name.value = "tube"
    sketch = Sketch(part.xy())
    wall = part.extrude(Circle(sketch.origin, RO), DEPTH)
    bore = Hole(sketch.origin, RI, DEPTH)
    part.add_operation(bore)
    left = Extrusion(
        Rectangle.from_center_and_sides(Point(sketch, -RO, 0.0), 2 * RO, 4 * RO),
        DEPTH,
        cut=True,
    )
    below = Extrusion(
        Rectangle.from_center_and_sides(Point(sketch, 0.0, -RO), 4 * RO, 2 * RO),
        DEPTH,
        cut=True,
    )
    part.add_operation(left)
    part.add_operation(below)
    part.add_interface(WettedFace(), on=bore.faces(), name="bore")
    part.add_interface(SymmetryPlane(), on=left.faces(), name="cut_x")
    part.add_interface(SymmetryPlane(), on=below.faces(), name="cut_y")
    add_cap_interface(part, "front", wall, "start", SymmetryPlane())
    add_cap_interface(part, "back", wall, "end", SymmetryPlane())
    return part


def test_thick_walled_tube_under_pressure_matches_lame():
    mesh = meshed(quarter_tube(), "tube", 2.5)
    pressure = 10e6
    study = StructuralStudy(
        loads={"bore": Pressure(pressure)},
        supports={
            "cut_x": Symmetry(),
            "cut_y": Symmetry(),
            "front": Symmetry(),
            "back": Symmetry(),
        },
        materials={"tube": STEEL.key},
        name="proof pressure",
    )
    result = solve_structural(mesh, study).check_equilibrium()
    ri, ro, e, nu = RI * 1e-3, RO * 1e-3, STEEL.young_modulus, STEEL.poisson_ratio
    # Lame, plane strain: radial displacement of the bore.
    expected = (
        (1 + nu)
        * pressure
        * ri
        / (e * (ro**2 - ri**2))
        * ((1 - 2 * nu) * ri**2 + ro**2)
    )
    nodes = mesh.patch_nodes("bore")
    radial = np.einsum(
        "ij,ij->i",
        result.displacement[nodes, :2],
        mesh.points[nodes, :2]
        / np.linalg.norm(mesh.points[nodes, :2], axis=1)[:, None],
    )
    assert radial.mean() == pytest.approx(expected, rel=0.01)
    # The pressure on a quarter bore pushes with p * ri * depth along X and Y
    # (on the 64-gon the kernel sweeps, a little less than on the circle).
    assert result.applied["bore"][:2] == pytest.approx(
        [pressure * ri * DEPTH * 1e-3] * 2, rel=2e-3
    )
    assert result.reactions["cut_x"][0] == pytest.approx(
        -result.applied["bore"][0], rel=1e-6
    )
