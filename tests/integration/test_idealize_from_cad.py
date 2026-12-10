"""Idealization from CAD: member parts in a Foundation assembly, and a
cadbuildr.frames weldment layout (skipped when frames is not installed)."""

import math

import pytest

from cadbuildr.analysis import (
    MaterialModel,
    StructuralMember,
    SupportCondition,
    add_line_load,
    check_equilibrium,
    ground_member,
    idealize_frame,
    idealize_members,
    nodes_at,
    rect_hollow_section,
    solve_static,
)
from cadbuildr.foundation import (
    Assembly,
    Extrusion,
    Part,
    Rectangle,
    Sketch,
    StringParameter,
    make_anchor,
)

STEEL = MaterialModel(name="S235", young_modulus=210e9, density=7850.0)


class _Tube(Part):
    """A 60x60x4 tube member following the member contract (mm, +Z axis)."""

    def __init__(self, length: float, name: str):
        super().__init__()
        self.name = StringParameter(value=name)
        self.length = length
        s = Sketch(self.xy())
        self.add_operation(
            Extrusion(Rectangle.from_center_and_sides(s.origin, 60, 60), length)
        )
        self.add_anchor(make_anchor("start", (0, 0, 0)))

    def structural_member(self) -> StructuralMember:
        return StructuralMember(
            section=rect_hollow_section(60, 60, 4, name="SHS60x4"),
            material=STEEL,
            end=(0.0, 0.0, self.length),
        )


class _Plate(Part):
    def __init__(self):
        super().__init__()
        s = Sketch(self.xy())
        self.add_operation(
            Extrusion(Rectangle.from_center_and_sides(s.origin, 100, 100), 10)
        )
        self.add_anchor(make_anchor("start", (0, 0, 0)))


def _goalpost() -> Assembly:
    a = Assembly()
    left, right, top = _Tube(2000, "post_l"), _Tube(2000, "post_r"), _Tube(3000, "rail")
    ground_member(a, left, (0, 0, 0), (0, 0, 2000), depth=(1, 0, 0))
    ground_member(a, right, (3000, 0, 0), (3000, 0, 2000), depth=(1, 0, 0))
    ground_member(a, top, (0, 0, 2000), (3000, 0, 2000))
    a.ground(_Plate().anchor("start"), at=[0, 0, -10])  # not a member: ignored
    return a


def test_ground_member_places_parts_from_the_dag() -> None:
    ideal = idealize_members(_goalpost())
    m = ideal.model
    assert sorted(ideal.members) == ["post_l", "post_r", "rail"]
    assert len(m.nodes) == 4  # the corners merged
    rail = next(b for b in m.beam_elements if b.id == "rail")
    s, e = m.nodes[rail.start_node_id], m.nodes[rail.end_node_id]
    assert (s.x, s.z, e.x, e.z) == pytest.approx((0.0, 2.0, 3.0, 2.0))
    assert rail.orientation == pytest.approx((0.0, 0.0, 1.0))


def test_goalpost_solves_and_balances() -> None:
    m = idealize_members(_goalpost()).model
    for nid in nodes_at(m, z=0.0):
        m.supports.append(SupportCondition.fixed(nid))
    add_line_load(m, "Q", ["rail"], (0.0, 0.0, -1000.0))
    r = solve_static(m, "Q")
    check_equilibrium(m, r)
    reactions_z = sorted(v[2] for v in r.reactions_by_node.values())
    assert reactions_z == pytest.approx([1500.0, 1500.0])  # symmetric


def test_idealize_frames_weldment() -> None:
    frames = pytest.importorskip("cadbuildr.frames")
    corners = [(-500, -300), (500, -300), (500, 300), (-500, 300)]
    top = frames.polyline([(x, y, 750) for x, y in corners], closed=True)
    legs = [frames.Line3D((x, y, 750), (x, y, 0)) for x, y in corners]
    table = frames.Frame(top + legs, frames.SquareTube(40, 3), corner="butt")

    m = idealize_frame(table, STEEL)
    assert len(m.beam_elements) == 8
    assert len(m.nodes) == 8  # 4 top corners + 4 feet
    sec = next(iter(m.sections.values()))
    assert sec.area == pytest.approx((40**2 - 34**2) * 1e-6)
    for nid in nodes_at(m, z=0.0):
        m.supports.append(SupportCondition.pinned(nid))
    rails = [f"member_{i}" for i in range(1, 5)]  # the skeleton's first 4 segments
    assert all(
        m.nodes[b.start_node_id].z == pytest.approx(0.75)
        for b in m.beam_elements
        if b.id in rails
    )
    add_line_load(m, "Q", rails, (0, 0, -500.0))
    r = solve_static(m, "Q")
    check_equilibrium(m, r)
    assert math.isfinite(r.max_displacement()[1])
