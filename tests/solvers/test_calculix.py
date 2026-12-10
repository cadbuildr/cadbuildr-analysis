"""The same studies in CalculiX: every number is compared with the in-process
solver and with the closed form. Needs ``ccx`` (``CADBUILDR_CCX``); run with
``CADBUILDR_RUN_SOLVERS=1 pytest -m solver``."""

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = [
    pytest.mark.solver,
    pytest.mark.skipif(
        os.environ.get("CADBUILDR_RUN_SOLVERS") != "1",
        reason="set CADBUILDR_RUN_SOLVERS=1",
    ),
]

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "unit"))

from test_fem import B, H, L, STEEL, TIP_LOAD, beam, meshed, quarter_tube  # noqa: E402

from cadbuildr.analysis.backends import calculix  # noqa: E402
from cadbuildr.analysis.backends.fem import (
    solve_modal,
    solve_structural,
    solve_thermal,
)  # noqa: E402
from cadbuildr.analysis.studies import (  # noqa: E402
    Convection,
    Fixed,
    Force,
    ModalStudy,
    Pressure,
    StructuralStudy,
    Symmetry,
    Temperature,
    ThermalStudy,
)


@pytest.fixture(scope="module")
def beam_mesh():
    return meshed(beam(), "beam", 5.0)


def solved(mesh, study, directory, **options):
    case = calculix.write_case(mesh, study, directory, **options)
    calculix.run_case(case)
    return case


def test_cantilever_matches_the_in_process_solver(beam_mesh, tmp_path):
    result = calculix.read_structural(
        solved(beam_mesh, TIP_LOAD, tmp_path)
    ).check_equilibrium(1e-6)
    ours = solve_structural(beam_mesh, TIP_LOAD)
    assert result.patch_displacement("tip") == pytest.approx(
        ours.patch_displacement("tip"), rel=2e-3, abs=1e-9
    )
    assert result.reactions["root"] == pytest.approx((0.0, 100.0, 0.0), abs=1e-5)
    assert result.max_displacement == pytest.approx(ours.max_displacement, rel=2e-3)
    assert 0.8 * 30e6 < result.max_von_mises < 1.4 * 30e6


def test_own_weight_reaction(beam_mesh, tmp_path):
    study = StructuralStudy(
        supports={"root": Fixed()},
        materials={"beam": STEEL.key},
        acceleration=(0.0, -9.81, 0.0),
        name="own weight",
    )
    result = calculix.read_structural(
        solved(beam_mesh, study, tmp_path)
    ).check_equilibrium(1e-5)
    assert result.reactions["root"][1] == pytest.approx(
        STEEL.density * beam_mesh.volume * 9.81, rel=1e-5
    )


def test_frequencies(beam_mesh, tmp_path):
    study = ModalStudy(
        supports={"root": Fixed()},
        materials={"beam": STEEL.key},
        modes=2,
        name="cantilever",
    )
    theirs = calculix.read_modal(solved(beam_mesh, study, tmp_path / "held"))
    ours = solve_modal(beam_mesh, study)
    assert theirs.frequencies == pytest.approx(ours.frequencies, rel=5e-3)
    flying = ModalStudy(materials={"beam": STEEL.key}, modes=1, name="in flight")
    free = calculix.read_modal(solved(beam_mesh, flying, tmp_path / "free"))
    assert free.frequencies[0] == pytest.approx(
        solve_modal(beam_mesh, flying).frequencies[0], rel=5e-3
    )


def test_conduction_with_convection(beam_mesh, tmp_path):
    k, length, area = STEEL.thermal_conductivity, L * 1e-3, B * H * 1e-6
    study = ThermalStudy(
        boundaries={"root": Temperature(100.0), "tip": Convection(50.0, 20.0)},
        materials={"beam": STEEL.key},
        name="bar",
    )
    result = calculix.read_thermal(solved(beam_mesh, study, tmp_path))
    tip = (100.0 * k / length + 50.0 * 20.0) / (k / length + 50.0)
    assert result.patch_temperature("tip") == pytest.approx(tip, rel=1e-6)
    assert result.heat_flow["root"] == pytest.approx(
        50.0 * (tip - 20.0) * area, rel=1e-5
    )
    assert result.patch_temperature("tip") == pytest.approx(
        solve_thermal(beam_mesh, study).patch_temperature("tip"), rel=1e-6
    )


def test_pressurised_tube_matches_lame(tmp_path):
    from test_fem import RI, RO

    mesh = meshed(quarter_tube(), "tube", 2.5)
    pressure = 10e6
    sides = {name: Symmetry() for name in ("cut_x", "cut_y", "front", "back")}
    study = StructuralStudy(
        loads={"bore": Pressure(pressure)},
        supports={**sides},
        materials={"tube": STEEL.key},
        name="proof pressure",
    )
    result = calculix.read_structural(solved(mesh, study, tmp_path)).check_equilibrium(
        1e-5
    )
    ri, ro, e, nu = RI * 1e-3, RO * 1e-3, STEEL.young_modulus, STEEL.poisson_ratio
    expected = (
        (1 + nu)
        * pressure
        * ri
        / (e * (ro**2 - ri**2))
        * ((1 - 2 * nu) * ri**2 + ro**2)
    )
    nodes = mesh.patch_nodes("bore")
    outward = (
        mesh.points[nodes, :2] / np.linalg.norm(mesh.points[nodes, :2], axis=1)[:, None]
    )
    assert np.einsum(
        "ij,ij->i", result.displacement[nodes, :2], outward
    ).mean() == pytest.approx(expected, rel=0.01)


def test_column_buckling_matches_euler(tmp_path):
    slender = meshed(beam(length=400.0), "beam", 5.0)
    study = StructuralStudy(
        supports={"root": Fixed()},
        loads={"tip": Force((0.0, 0.0, -1.0))},
        materials={"beam": STEEL.key},
        name="axial load",
    )
    factors = calculix.read_buckling(solved(slender, study, tmp_path, buckling_modes=1))
    weak = H * B**3 / 12 * 1e-12
    euler = (
        math.pi**2 * STEEL.young_modulus * weak / (2 * 0.4) ** 2
    )  # fixed-free column, 1 N applied
    assert factors[0] == pytest.approx(euler, rel=0.02)
