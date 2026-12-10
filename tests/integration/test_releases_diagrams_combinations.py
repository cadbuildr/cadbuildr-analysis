"""End releases, N/V/M diagrams and combination generators.

Benchmarks: propped cantilever (released end) wL²/8 and 7PL³/768EI; simply
supported beam diagram wL²/8 at midspan, wL/2 shear at the supports.
"""

import pytest

from cadbuildr.analysis import (
    PSI,
    AnalysisModel,
    BeamElement,
    LoadCase,
    MaterialModel,
    NodalLoad,
    Node,
    SupportCondition,
    add_combinations,
    add_line_load,
    asce7_asd,
    asce7_lrfd,
    check_equilibrium,
    elements_of,
    en1990,
    extremes,
    i_section,
    member_diagram,
    solve_envelope,
    solve_static,
    subdivide_beams,
)

E = 210e9


def _model(span=6.0, **releases) -> AnalysisModel:
    m = AnalysisModel()
    m.add_material(MaterialModel(name="s", young_modulus=E, density=7850.0))
    m.add_section(i_section(300, 150, 7.1, 10.7, 15).to_section_model("ipe300"))
    m.add_node(Node("a", 0, 0, 0))
    m.add_node(Node("b", span, 0, 0))
    m.beam_elements.append(BeamElement("beam", "a", "b", "s", "ipe300", **releases))
    return m


def test_released_end_makes_a_propped_cantilever() -> None:
    span, w, p = 6.0, 5000.0, 10e3
    m = _model(span, release_start=True)
    subdivide_beams(m, 2)  # the release stays on the first piece only
    assert [b.release_start for b in m.beam_elements] == [True, False]
    m.supports += [SupportCondition.fixed("a"), SupportCondition.fixed("b")]
    add_line_load(m, "Q", elements_of(m, "beam"), (0, 0, -w))
    m.add_load_case(LoadCase("P", [NodalLoad("beam__n1", fz=-p)]))
    iy = m.sections["ipe300"].iy
    rq = solve_static(m, "Q")
    check_equilibrium(m, rq)
    assert rq.element_forces_by_id["beam__0"][4] == pytest.approx(0.0, abs=1e-6)
    assert abs(rq.element_forces_by_id["beam__1"][10]) == pytest.approx(
        w * span**2 / 8, rel=1e-6
    )
    rp = solve_static(m, "P")
    assert -rp.displacements_by_node["beam__n1"][2] == pytest.approx(
        7 * p * span**3 / (768 * E * iy), rel=1e-6
    )


def test_member_diagram_simply_supported_udl() -> None:
    span, w = 6.0, 5000.0
    m = _model(span)
    subdivide_beams(m, 3)
    m.supports += [
        SupportCondition.pinned("a", free="y"),
        SupportCondition(node_id="b", ux=False, ry=False),
    ]
    add_line_load(m, "Q", elements_of(m, "beam"), (0, 0, -w))
    r = solve_static(m, "Q")
    d = member_diagram(m, r, "beam", points_per_element=7)
    assert d[0].x == 0 and d[-1].x == pytest.approx(span)
    assert len(d) == 3 * 6 + 1
    mid = min(d, key=lambda p: abs(p.x - span / 2))
    assert abs(mid.my) == pytest.approx(w * span**2 / 8, rel=1e-6)
    assert abs(d[0].vz) == pytest.approx(w * span / 2, rel=1e-6)
    assert abs(d[0].my) == pytest.approx(0.0, abs=1e-6)
    ext = extremes(d)
    assert ext["my"] == pytest.approx(w * span**2 / 8, rel=1e-6)
    # the diagram ends on the element's own end-J forces
    assert d[-1].my == pytest.approx(r.element_forces_by_id["beam__2"][10], abs=1e-6)


def test_en1990_generator_and_envelope() -> None:
    combos = en1990(["G"], {"Q": "A", "W": "wind"})
    by = {c.name: {t.load_case: t.factor for t in c.terms} for c in combos}
    assert by["ULS-Q"] == {"G": 1.35, "Q": 1.5, "W": pytest.approx(1.5 * 0.6)}
    assert by["ULS-W"] == {"G": 1.35, "W": 1.5, "Q": pytest.approx(1.5 * 0.7)}
    assert by["ULS-W-fav"] == {"G": 1.0, "W": 1.5}
    assert by["SLS-qp"] == {"G": 1.0, "Q": PSI["A"][2]}
    m = _model()
    m.supports += [SupportCondition.fixed("a")]
    add_line_load(m, "G", ["beam"], (0, 0, -1000.0))
    add_line_load(m, "Q", ["beam"], (0, 0, -2000.0))
    m.add_load_case(LoadCase("W", [NodalLoad("b", fz=3000.0)]))
    names = add_combinations(m, combos)
    results = solve_envelope(m, names)
    for name, r in results.items():
        check_equilibrium(m, r, name)
    with pytest.raises(KeyError):
        add_combinations(m, en1990(["G"], {"S": "snow"}))
    with pytest.raises(KeyError):
        en1990(["G"], {"Q": "Z"})


def test_asce7_generators() -> None:
    lrfd = {
        c.name: {t.load_case: t.factor for t in c.terms}
        for c in asce7_lrfd({"D": "D", "L": "L", "S": "S", "W": "W"})
    }
    assert lrfd["LRFD-1"] == {"D": 1.4}
    assert lrfd["LRFD-2-S"] == {"D": 1.2, "L": 1.6, "S": 0.5}
    assert lrfd["LRFD-4-S"] == {"D": 1.2, "W": 1.0, "L": 1.0, "S": 0.5}
    assert lrfd["LRFD-5"] == {"D": 0.9, "W": 1.0}
    asd = {
        c.name: {t.load_case: t.factor for t in c.terms}
        for c in asce7_asd({"D": "D", "L": "L"})
    }
    assert asd == {
        "ASD-1": {"D": 1.0},
        "ASD-2": {"D": 1.0, "L": 1.0},
        "ASD-4": {"D": 1.0, "L": 0.75},
    }
    with pytest.raises(KeyError):
        asce7_lrfd({"L": "L"})
