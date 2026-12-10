"""A flow study bound to interface names, written as an OpenFOAM case and read
back by interface name. The design is the manifold example:
one inlet, N outlets made in a loop in the group ``outlets``."""

import json
import shutil
import subprocess
import tempfile

import pytest

pytest.importorskip("castiron")

from cadbuildr.analysis.backends import openfoam  # noqa: E402
from cadbuildr.analysis.core.errors import UnsupportedModelError  # noqa: E402
from cadbuildr.analysis.examples import manifold_flow_openfoam as example  # noqa: E402
from cadbuildr.analysis.studies import (  # noqa: E402
    AIR_20C,
    FlowStudy,
    PressureOutlet,
    StudyError,
    VelocityInlet,
)


def test_case_carries_interface_names_and_conditions(tmp_path):
    setup = openfoam.write_case(example.STUDY, example.manifold(3), tmp_path)
    names = ["inlet", "outlet_1", "outlet_2", "outlet_3"]
    assert list(setup["openings"]) == names and setup["walls"] == ["walls"]
    snappy = (tmp_path / "system" / "snappyHexMeshDict").read_text()
    for name in names:
        assert f"{name} {{ level (0 0); patchInfo {{ type patch; }} }}" in snappy
    assert "walls { level (0 0); patchInfo { type wall; } }" in snappy
    velocity = (tmp_path / "0" / "U").read_text()
    assert "inlet { type fixedValue; value uniform (0 0 0.1); }" in velocity
    assert "walls { type noSlip; }" in velocity
    pressure = (tmp_path / "0" / "p").read_text()
    assert pressure.count("type fixedValue; value uniform 0;") == 3
    assert "laminar" in (tmp_path / "constant" / "turbulenceProperties").read_text()
    assert not (tmp_path / "0" / "k").exists()


def test_same_study_after_the_outlet_count_changes(tmp_path):
    for count in (2, 5):
        setup = openfoam.write_case(
            example.STUDY, example.manifold(count), tmp_path / str(count)
        )
        assert len(setup["openings"]) == count + 1


def test_k_omega_sst_fields(tmp_path):
    study = FlowStudy(
        AIR_20C,
        {"inlet": VelocityInlet(10.0), "outlets": PressureOutlet(50.0)},
        turbulence="kOmegaSST",
    )
    openfoam.write_case(study, example.manifold(2), tmp_path)
    assert "kOmegaSST" in (tmp_path / "constant" / "turbulenceProperties").read_text()
    assert "walls { type omegaWallFunction;" in (tmp_path / "0" / "omega").read_text()
    assert "walls { type nutkWallFunction;" in (tmp_path / "0" / "nut").read_text()
    # Pressure is written kinematic: Pa over density.
    assert (
        f"uniform {50.0 / AIR_20C.density:.9g};" in (tmp_path / "0" / "p").read_text()
    )


def test_study_problems_are_reported_together_before_any_solver_file(tmp_path):
    study = FlowStudy(
        AIR_20C, {"inlet": VelocityInlet(1.0), "exhaust": PressureOutlet()}
    )
    with pytest.raises(StudyError) as raised:
        openfoam.write_case(study, example.manifold(2), tmp_path)
    assert len(raised.value.errors) == 3
    assert "opening 'outlet_1' of manifold has no condition" in raised.value.errors
    assert "condition 'exhaust' names no interface or group" in raised.value.errors[2]
    assert not (tmp_path / "system").exists()


def test_scope_is_stated(tmp_path):
    conditions = {"inlet": VelocityInlet(1.0), "outlets": PressureOutlet()}
    with pytest.raises(UnsupportedModelError, match="kEpsilon"):
        openfoam.write_case(
            FlowStudy(AIR_20C, conditions, turbulence="kEpsilon"), None, tmp_path
        )
    with pytest.raises(UnsupportedModelError, match="PressureOutlet"):
        only_inlets = {"inlet": VelocityInlet(1.0), "outlets": VelocityInlet(1.0)}
        openfoam.write_case(
            FlowStudy(AIR_20C, only_inlets), example.manifold(2), tmp_path
        )


def _solved(case, flows, iterations=120):
    """A case directory as the solver leaves it, without running one."""
    setup = {
        "dag_hash": "abc",
        "medium": {"name": "oil", "density": 870.0, "viscosity": 1e-4},
        "max_iterations": 2000,
        "openings": {name: name for name in flows},
        "walls": ["walls"],
    }
    case.mkdir(parents=True, exist_ok=True)
    (case / "setup.json").write_text(json.dumps(setup))

    def report(function, file, row):
        path = case / "postProcessing" / function / "0" / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# Time\tvalue\n{iterations}\t{row}\n")

    for name, flow in flows.items():
        report(f"flow_{name}", "surfaceFieldValue.dat", flow)
        report(f"pressure_{name}", "surfaceFieldValue.dat", 0.1 if flow < 0 else 0.0)
    report("force_walls", "force.dat", "1e-3 0 2e-3 1e-3 0 1e-3 0 0 1e-3")
    return case


def test_results_by_interface_name(tmp_path):
    flows = {"inlet": -4e-5, "outlet_1": 3e-5, "outlet_2": 1e-5}
    result = openfoam.read_results(_solved(tmp_path, flows))
    assert result.iterations == 120 and result.flow_rate == flows
    assert result.pressure["inlet"] == pytest.approx(87.0)  # 0.1 m2/s2 of oil
    assert result.force == {"walls": (1e-3, 0.0, 2e-3)}
    assert result.outflow_share() == pytest.approx({"outlet_1": 0.75, "outlet_2": 0.25})
    assert json.loads((tmp_path / "result.json").read_text())["dag_hash"] == "abc"


def test_unconverged_or_unbalanced_results_raise(tmp_path):
    balanced = {"inlet": -4e-5, "outlet_1": 4e-5}
    with pytest.raises(openfoam.SolverRunError, match="not converged"):
        openfoam.read_results(_solved(tmp_path / "a", balanced, iterations=2000))
    with pytest.raises(openfoam.SolverRunError, match="do not balance"):
        openfoam.read_results(_solved(tmp_path / "b", {**balanced, "outlet_1": 3e-5}))


def test_missing_container_runtime_fails_loudly(tmp_path):
    with pytest.raises(openfoam.SolverRunError, match="not installed"):
        openfoam.run_case(tmp_path, runtime="no-such-container-runtime")


def _solver_runs() -> bool:
    """Docker, the OpenFOAM image, and a bind mount of a temp folder all work.

    Some CI runners have the image but a Docker daemon that cannot see the
    runner's temp folders ("mounts denied"), so checking the image alone is not
    enough to run a case."""
    if shutil.which("docker") is None:
        return False
    inspect = ["docker", "image", "inspect", openfoam.IMAGE]
    if subprocess.run(inspect, capture_output=True).returncode != 0:
        return False
    with tempfile.TemporaryDirectory() as folder:
        probe = ["docker", "run", "--rm", "-v", f"{folder}:/case"]
        probe += ["--entrypoint", "true", openfoam.IMAGE]
        try:
            run = subprocess.run(probe, capture_output=True, timeout=120)
        except subprocess.TimeoutExpired:
            return False
        return run.returncode == 0


@pytest.mark.integration
@pytest.mark.skipif(
    not _solver_runs(), reason=f"needs docker, {openfoam.IMAGE} and bind mounts"
)
def test_manifold_flow_split_by_outlet_name(tmp_path):
    result = openfoam.run_flow(example.STUDY, example.manifold(4), tmp_path, cpus=2)
    share = result.outflow_share()
    assert list(share) == ["outlet_1", "outlet_2", "outlet_3", "outlet_4"]
    # 0.1 m/s through the 20 x 20 mm inlet, all of it leaving through the outlets.
    assert result.flow_rate["inlet"] == pytest.approx(-4e-5, rel=1e-3)
    assert sum(share.values()) == pytest.approx(1.0)
    # The outlet nearest the inlet takes the most at this Reynolds number.
    assert share["outlet_1"] > share["outlet_2"] > share["outlet_3"] > share["outlet_4"]
    assert result.pressure["inlet"] > 0 and result.force["walls"][2] > 0
