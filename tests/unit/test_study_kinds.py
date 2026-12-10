"""The gate on one mesh: a study that does not fit the patches a solver is
given is refused by name, in one error, before the solver runs. (The gate on
the design, ``bind``, is in test_studies.py.)"""

import pytest

from cadbuildr.analysis.studies import (
    AIR_20C,
    GASES,
    Convection,
    Displacement,
    Fixed,
    FlowStudy,
    Force,
    GasFlowStudy,
    ModalStudy,
    Pressure,
    PressureOutlet,
    StagnationInlet,
    StructuralStudy,
    Study,
    StudyError,
    Symmetry,
    Temperature,
    ThermalStudy,
    VelocityInlet,
)

PATCHES = ["root", "tip", "walls"]


def test_a_complete_study_passes():
    study = StructuralStudy(
        supports={"root": Fixed()}, loads={"tip": Force((0, 0, -50.0))}
    )
    assert study.check(PATCHES) is study


def test_every_problem_is_listed_by_name():
    study = StructuralStudy(
        supports={"rooot": Fixed()}, loads={"tip": Temperature(300.0)}
    )
    with pytest.raises(StudyError) as raised:
        study.check(PATCHES)
    errors = raised.value.errors
    assert any(
        "'rooot': the mesh has no such patch (it has: root, tip, walls)" in e
        for e in errors
    )
    assert any("'tip': Temperature is not a structural condition" in e for e in errors)
    assert "2 problem(s)" in str(raised.value)


def test_a_body_that_is_not_held_is_refused():
    loose = StructuralStudy(loads={"tip": Pressure(1e5)})
    assert any("not held" in e for e in loose.problems(PATCHES))
    one_axis = StructuralStudy(
        supports={"root": Displacement((None, None, 0.0))}, loads={"tip": Pressure(1e5)}
    )
    assert any("not held" in e for e in one_axis.problems(PATCHES))
    planes = StructuralStudy(
        supports={"a": Symmetry(), "b": Symmetry(), "c": Symmetry()},
        loads={"tip": Pressure(1e5)},
    )
    assert planes.problems(["a", "b", "c", "tip"]) == []
    unloaded = StructuralStudy(supports={"root": Fixed()})
    assert any("nothing loads the body" in e for e in unloaded.problems(PATCHES))


def test_thermal_flow_and_gas_gates():
    no_level = ThermalStudy()
    assert any(
        "no surface sets a temperature level" in e for e in no_level.problems(PATCHES)
    )
    ok = ThermalStudy(
        boundaries={"root": Temperature(353.0), "walls": Convection(10.0, 293.0)}
    )
    assert ok.problems(PATCHES) == []

    duct = ["inlet", "outlet", "walls"]
    flow = FlowStudy(medium=AIR_20C, conditions={"inlet": VelocityInlet(0.1)})
    errors = flow.problems(duct, openings=["inlet", "outlet"])
    assert any("opening 'outlet' has no condition" in e for e in errors)
    assert any("no outlet" in e for e in errors)
    flow.conditions["outlet"] = PressureOutlet()
    assert flow.problems(duct, openings=["inlet", "outlet"]) == []

    gas = GasFlowStudy(gas=GASES["air"], conditions={"inlet": VelocityInlet(10.0)})
    errors = gas.problems(duct, openings=["inlet", "outlet"])
    assert any("VelocityInlet is not a gas condition" in e for e in errors)
    assert any("no inlet: add a StagnationInlet" in e for e in errors)


def test_materials_come_from_the_library_by_component_path():
    study = StructuralStudy(materials={"frame": "s235", "frame/rail": "6061-T6"})
    assert study.material_for("frame/post").key == "s235"
    assert study.material_for("frame/rail").key == "6061_t6"  # longest key wins
    assert study.material_for("lid", declared="pla").key == "pla"
    with pytest.raises(StudyError, match="lid: no material"):
        study.material_for("lid")
    with pytest.raises(StudyError, match="not in the materials library"):
        StructuralStudy(materials={"lid": "unobtainium"}).material_for("lid")


def test_key_changes_with_the_scenario_only():
    a = StructuralStudy(supports={"root": Fixed()}, loads={"tip": Force((0, 0, -50.0))})
    b = StructuralStudy(loads={"tip": Force((0, 0, -50.0))}, supports={"root": Fixed()})
    c = StructuralStudy(supports={"root": Fixed()}, loads={"tip": Force((0, 0, -60.0))})
    assert a.key() == b.key() != c.key()
    assert a.to_dict()["loads"]["tip"] == {"type": "Force", "vector": (0, 0, -50.0)}
    assert ModalStudy(supports={"root": Fixed()}).key() != a.key()


def test_every_study_round_trips_through_a_dict():
    for study in (
        ThermalStudy(boundaries={"root": Temperature(300.0)}, generation=1e4),
        GasFlowStudy(
            gas=GASES["helium"],
            conditions={
                "inlet": StagnationInlet(5e5, 300.0),
                "exit": PressureOutlet(1e5),
            },
        ),
    ):
        again = Study.from_dict(study.to_dict())
        assert again == study and again.key() == study.key()
