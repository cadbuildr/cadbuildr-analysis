"""Connectivity passes, combinations, element forces and equilibrium.

Benchmarks against closed forms (simply supported beam PL/4, PL³/48EI) are
kept here, separate from the generic passes they exercise.
"""

import math

import pytest

from cadbuildr.analysis import (
    AnalysisModel,
    BeamElement,
    CombinationTerm,
    LoadCase,
    LoadCombination,
    MaterialModel,
    NodalLoad,
    Node,
    SingularModelError,
    SupportCondition,
    UnknownLoadCaseError,
    add_line_load,
    check_equilibrium,
    connect,
    elements_of,
    floating_nodes,
    i_section,
    solve_combination,
    solve_static,
    subdivide_beams,
)

E = 210e9


def _beam(model, eid, a, b, section="ipe200"):
    model.beam_elements.append(
        BeamElement(
            id=eid, start_node_id=a, end_node_id=b, material="s355", section=section
        )
    )


def _base_model() -> AnalysisModel:
    m = AnalysisModel()
    m.add_material(MaterialModel(name="s355", young_modulus=E, density=7850.0))
    m.add_section(i_section(200, 100, 5.6, 8.5, 12).to_section_model("ipe200"))
    return m


def test_connect_merges_coincident_nodes_and_splits_t_junctions() -> None:
    m = _base_model()
    # A 4 m sill drawn as ONE element and a stud standing on it at 1.5 m —
    # created with their own node ids, as independent components do.
    m.add_node(Node("sill_a", 0, 0, 0))
    m.add_node(Node("sill_b", 4, 0, 0))
    m.add_node(Node("stud_b", 1.5, 0, 0))
    m.add_node(Node("stud_t", 1.5, 0, 2.5))
    m.add_node(Node("post_b", 4, 0, 0))  # coincides with sill_b
    m.add_node(Node("post_t", 4, 0, 2.5))
    _beam(m, "sill", "sill_a", "sill_b")
    _beam(m, "stud", "stud_b", "stud_t")
    _beam(m, "post", "post_b", "post_t")
    m.supports.append(SupportCondition.fixed("sill_a"))
    assert set(floating_nodes(m)) == {"stud_b", "stud_t", "post_b", "post_t"}

    connect(m)
    assert "post_b" not in m.nodes
    assert elements_of(m, "sill") == ["sill__0", "sill__1"]
    assert floating_nodes(m) == []


def test_singular_model_names_floating_nodes() -> None:
    m = _base_model()
    for nid, x in (("a", 0), ("b", 2), ("c", 2), ("d", 4)):
        m.add_node(Node(nid, x, 0, 0))
    _beam(m, "e1", "a", "b")
    _beam(m, "e2", "c", "d")  # c coincides with b but is not merged
    m.supports.append(SupportCondition.fixed("a"))
    m.add_load_case(LoadCase("P", [NodalLoad("d", fz=-1000)]))
    with pytest.raises(SingularModelError) as err:
        solve_static(m, "P")
    assert set(err.value.floating_nodes) == {"c", "d"}
    assert "connect" in str(err.value)
    connect(m)
    solve_static(m, "P")  # now a 4 m cantilever


def test_simply_supported_beam_matches_closed_form() -> None:
    span, p = 6.0, 10e3
    m = _base_model()
    m.add_node(Node("a", 0, 0, 0))
    m.add_node(Node("b", span, 0, 0))
    _beam(m, "beam", "a", "b")
    subdivide_beams(m, 2)
    m.supports += [
        SupportCondition.pinned("a", free="y"),
        SupportCondition(node_id="b", ux=False, ry=False),
    ]
    m.add_load_case(LoadCase("Q", [NodalLoad("beam__n1", fz=-p)]))
    r = solve_static(m, "Q")
    iy = m.sections["ipe200"].iy
    assert r.displacements_by_node["beam__n1"][2] == pytest.approx(
        -p * span**3 / (48 * E * iy), rel=1e-6
    )
    assert r.max_abs_moment("beam__0") == pytest.approx(p * span / 4, rel=1e-6)
    report = check_equilibrium(m, r)
    assert report.relative_error < 1e-9
    assert r.reactions_by_node["a"][2] == pytest.approx(p / 2)


def test_combination_is_linear_superposition() -> None:
    m = _base_model()
    m.add_node(Node("a", 0, 0, 0))
    m.add_node(Node("b", 3, 0, 0))
    _beam(m, "cant", "a", "b")
    m.supports.append(SupportCondition.fixed("a"))
    add_line_load(m, "G", ["cant"], (0, 0, -500.0))
    m.add_load_case(LoadCase("Q", [NodalLoad("b", fz=-2000)]))
    m.add_load_combination(
        LoadCombination("ULS", [CombinationTerm("G", 1.35), CombinationTerm("Q", 1.5)])
    )
    g, q = solve_static(m, "G"), solve_static(m, "Q")
    uls = solve_combination(m, "ULS")
    expected = (
        1.35 * g.displacements_by_node["b"][2] + 1.5 * q.displacements_by_node["b"][2]
    )
    assert uls.displacements_by_node["b"][2] == pytest.approx(expected, rel=1e-9)
    check_equilibrium(m, uls)
    assert m.load_combinations["ULS"].describe() == "1.35 G + 1.5 Q"
    with pytest.raises(UnknownLoadCaseError):
        solve_static(m, "W")


def test_beam_orientation_selects_bending_axis() -> None:
    """Depth along global Y: a vertical tip load now bends the weak axis."""
    m = _base_model()
    m.add_node(Node("a", 0, 0, 0))
    m.add_node(Node("b", 2, 0, 0))
    m.beam_elements.append(
        BeamElement("weak", "a", "b", "s355", "ipe200", orientation=(0.0, 1.0, 0.0))
    )
    m.supports.append(SupportCondition.fixed("a"))
    m.add_load_case(LoadCase("P", [NodalLoad("b", fz=-1000)]))
    r = solve_static(m, "P")
    iz = m.sections["ipe200"].iz
    assert r.displacements_by_node["b"][2] == pytest.approx(
        -1000 * 8 / (3 * E * iz), rel=1e-6
    )
    assert math.isfinite(r.max_displacement()[1])


def test_element_loads_are_exact_on_a_coarse_mesh() -> None:
    """Fixed-fixed beam in 2 pieces: end moments wL²/12, midspan wL⁴/384EI;
    a 2-piece simply supported beam: midspan 5wL⁴/384EI — the lumped option
    is not exact on such a coarse mesh."""
    span, w = 5.0, 4000.0
    m = _base_model()
    m.add_node(Node("a", 0, 0, 0))
    m.add_node(Node("b", span, 0, 0))
    _beam(m, "ff", "a", "b")
    subdivide_beams(m, 2)
    m.supports += [SupportCondition.fixed("a"), SupportCondition.fixed("b")]
    add_line_load(m, "Q", elements_of(m, "ff"), (0, 0, -w))
    r = solve_static(m, "Q")
    check_equilibrium(m, r)
    iy = m.sections["ipe200"].iy
    assert r.max_abs_moment("ff__0") == pytest.approx(w * span**2 / 12, rel=1e-6)
    assert -r.displacements_by_node["ff__n1"][2] == pytest.approx(
        w * span**4 / (384 * E * iy), rel=1e-6
    )

    def simply_supported(lumped: bool) -> float:
        m = _base_model()
        m.add_node(Node("a", 0, 0, 0))
        m.add_node(Node("b", span, 0, 0))
        _beam(m, "ss", "a", "b")
        subdivide_beams(m, 2)
        m.supports += [
            SupportCondition.pinned("a", free="y"),
            SupportCondition(node_id="b", ux=False, ry=False),
        ]
        add_line_load(m, "Q", elements_of(m, "ss"), (0, 0, -w), lumped=lumped)
        r = solve_static(m, "Q")
        check_equilibrium(m, r)
        return -r.displacements_by_node["ss__n1"][2]

    exact = 5 * w * span**4 / (384 * E * m.sections["ipe200"].iy)
    assert simply_supported(False) == pytest.approx(exact, rel=1e-6)
    assert simply_supported(True) < 0.9 * exact
