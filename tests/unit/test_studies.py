"""Studies bound to interface names: the bracket of the plan (section 6.4)
reruns unchanged after a dimension edit and after the hole count changes, and
the pre-solve gate reports every problem together."""

import json

import pytest

pytest.importorskip("castiron")

from cadbuildr.foundation import (  # noqa: E402
    Hole,
    Material,
    Part,
    Point,
    Rectangle,
    Sketch,
)

from cadbuildr.analysis.studies import (  # noqa: E402
    Bolted,
    AIR_20C,
    FlowStudy,
    Force,
    ModalStudy,
    PressureOutlet,
    StructuralStudy,
    Study,
    StudyError,
    VelocityInlet,
    bind,
)
from cadbuildr.analysis.surfaces import (  # noqa: E402
    CastironGeometry,
    LoadFace,
    Opening,
    SurfaceStatus,
    add_cap_interface,
)
from cadbuildr.foundation.dag_utils import show_dag  # noqa: E402


def bracket(holes=4, width=80.0, material="steel"):
    """A plate bolted down through a row of M5 holes (group ``mount``), with
    a raised pad whose top (``seat``) takes the load."""
    part = Part()
    part.name.value = "bracket"
    sketch = Sketch(part.xy())
    part.extrude(Rectangle.from_center_and_sides(sketch.origin, width, 40), 6)
    pad = part.extrude(Rectangle.from_center_and_sides(sketch.origin, 20, 20), 14)
    for i in range(holes):
        x = -width / 2 + 8 + i * (width - 16) / (holes - 1)
        part.add_operation(
            Hole(Point(sketch, x, 14), 2.75, 6, fastener="M5", group="mount")
        )
    add_cap_interface(part, "seat", pad, "end", LoadFace())
    if material:
        steel = Material()
        steel.name = material
        part.set_material(steel)
    return part


def duct(openings=("inlet", "outlet")):
    part = Part()
    part.name.value = "duct"
    air = part.extrude(
        Rectangle.from_center_and_sides(Sketch(part.xy()).origin, 40, 20), 120
    )
    for name, end in zip(openings, ("start", "end")):
        add_cap_interface(part, name, air, end, Opening(medium="air"))
    return part


STUDY = StructuralStudy(
    supports={"mount": Bolted()},
    loads={"seat": Force((0, 0, -400.0))},
    mesh={"seat": 1e-3},
)


def test_study_round_trips_through_json():
    stored = json.dumps(STUDY.to_dict())
    assert Study.from_dict(json.loads(stored)) == STUDY
    modal = ModalStudy(supports=STUDY.supports, modes=4)
    assert Study.from_dict(json.loads(json.dumps(modal.to_dict()))) == modal


def test_bracket_study_reruns_unchanged_after_design_edits():
    # The study is stored once, beside the design; only the design is edited.
    stored = json.dumps(STUDY.to_dict())

    def rerun(design):
        return bind(Study.from_dict(json.loads(stored)), design).check()

    first, wider, more_holes = (
        rerun(bracket()),
        rerun(bracket(width=120.0)),
        rerun(bracket(holes=6)),
    )

    for bound, holes in ((first, 4), (wider, 4), (more_holes, 6)):
        mount = bound.targets("mount")
        assert len(mount) == holes  # the group grew, the study did not change
        assert {t.interface_type for t in mount} == {"ScrewHole"}
        (seat,) = bound.targets("seat")
        assert seat.surface.status is SurfaceStatus.INTACT
        assert seat.surface.area == pytest.approx(400.0)
        assert bound.materials == {"bracket": "steel"}

    # Every design revision is a different geometry, hence a different mesh.
    assert len({first.mesh_key, wider.mesh_key, more_holes.mesh_key}) == 3
    # A changed load keeps the mesh and asks for a new result.
    heavier = StructuralStudy(
        supports=STUDY.supports, loads={"seat": Force((0, 0, -800.0))}, mesh=STUDY.mesh
    )
    again = bind(heavier, bracket())
    assert again.mesh_key == first.mesh_key
    assert again.result_key != first.result_key
    assert bind(STUDY, bracket()).result_key == first.result_key


def test_gate_reports_every_problem_together():
    study = StructuralStudy(
        supports={"mount": Bolted(), "base": Bolted()},
        loads={"seat": Force((0, 0, -400.0))},
        materials={"lid": "abs"},
        mesh={"rib": 5e-4},
    )
    with pytest.raises(StudyError) as raised:
        bind(study, bracket(material=None)).check()
    assert raised.value.errors == [
        "condition 'base': no interface or group of that name "
        "(the design has: mount, mount_2, mount_3, mount_4, seat)",
        "materials 'lid': no component at that path",
        "mesh 'rib': no interface, group or component of that name",
        "bracket: no material (set one on the component or in the study's materials)",
    ]
    # A material given by the study is enough.
    study = StructuralStudy(supports={"mount": Bolted()}, materials={"bracket": "abs"})
    assert bind(study, bracket(material=None)).check().materials == {"bracket": "abs"}


def test_flow_study_needs_a_condition_on_every_opening():
    flow = FlowStudy(AIR_20C, {"inlet": VelocityInlet(2.0)}, materials={"duct": "air"})
    assert bind(flow, duct()).errors == [
        "duct.outlet: Opening with no condition in this FlowStudy"
    ]
    flow.conditions["duct.outlet"] = PressureOutlet()  # qualified by the component path
    assert bind(flow, duct()).check().targets("duct.outlet")[
        0
    ].surface.area == pytest.approx(800.0)


def test_gate_reports_unresolved_surfaces_and_open_bodies():
    class Leaking(CastironGeometry):
        def body(self, part_id, after=None):
            return super().body(part_id, after)[:-1]

    design = show_dag(duct())
    flow = FlowStudy(
        AIR_20C,
        {"inlet": VelocityInlet(2.0), "outlet": PressureOutlet()},
        materials={"duct": "air"},
    )
    errors = bind(flow, design, Leaking(design)).errors
    assert errors[-1] == "duct: the body is not closed (3 open edges)"
