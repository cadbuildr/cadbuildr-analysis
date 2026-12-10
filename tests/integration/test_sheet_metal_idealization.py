"""A sheet-metal bracket solved as shells and as solid bricks from the same
design: the two idealisations must agree."""

import math

import numpy as np
import pytest

from cadbuildr.foundation import Circle, Part, Point, Sketch
from cadbuildr.foundation.gen.models import (
    SheetMetalContourFlange,
    SheetMetalCut,
    SheetMetalToSolid,
)

from cadbuildr.analysis import (
    DefeaturePolicy,
    IdealizationContext,
    LoadCase,
    MaterialModel,
    NodalLoad,
    SupportCondition,
    UnsupportedModelError,
    check_equilibrium,
    defeature,
    idealize_sheet_metal,
    solve_static,
)
from cadbuildr.analysis.idealization.context import IdealizationPolicies
from cadbuildr.analysis.idealization.sheet_metal import contour_section

STEEL = MaterialModel("S235", 210e9, 7850)
LEG_A, LEG_B, WIDTH, T, R = 40.0, 30.0, 30.0, 2.0, 2.0  # mm
AGREEMENT = 0.02  # shell and solid tip deflections, elements one thickness long


def bracket(pilot_hole: float = 0.0) -> Part:
    """An L bracket: one contour flange, bent once."""
    part = Part()
    sketch = Sketch(part.xz())
    corners = [
        Point(sketch, 0, 0),
        Point(sketch, LEG_A, 0),
        Point(sketch, LEG_A, LEG_B),
    ]
    sheet = SheetMetalContourFlange(corners, WIDTH, T, default_bend_radius=R)
    if pilot_hole:
        on_leg = Sketch(part.xy())
        sheet = SheetMetalCut(sheet, Circle(Point(on_leg, 15, -15), pilot_hole / 2))
    part.add_operation(SheetMetalToSolid(sheet))
    return part


def tip_deflection(design, family=None, **options):
    """Clamp the root edge, pull the free edge with 100 N along +X."""
    ideal = idealize_sheet_metal(design, STEEL, family, **options)
    model = ideal.model
    model.supports = [SupportCondition.fixed(n) for n in ideal.edge("root")]
    tip = ideal.edge("free")
    model.add_load_case(LoadCase("P", [NodalLoad(n, fx=100.0 / len(tip)) for n in tip]))
    result = solve_static(model, "P")
    check_equilibrium(model, result)
    return ideal, np.mean([result.displacements_by_node[n] for n in tip], axis=0)


def test_bracket_as_shells_and_as_solids_agree():
    shell, as_shell = tip_deflection(bracket(), "shell", size=T)
    solid, as_solid = tip_deflection(bracket(), "solid", size=T)
    assert shell.model.shell_elements and not shell.model.solid_elements
    assert solid.model.solid_elements and not solid.model.shell_elements
    assert as_shell[0] > 0 and as_solid[0] > 0  # the tip follows the load
    assert np.linalg.norm(as_shell - as_solid) < AGREEMENT * np.linalg.norm(as_solid)


def test_mid_surface_is_the_mold_line_offset_by_half_a_thickness():
    points = [(0, 0), (LEG_A, 0), (LEG_A, LEG_B)]
    (mid,) = contour_section(points, R, 0.0, T, [T / 2], size=0.05)
    length = np.linalg.norm(np.diff(mid, axis=0), axis=1).sum()
    developed = LEG_A + LEG_B - 2 * (R + T) + math.pi / 2 * (R + T / 2)
    assert length == pytest.approx(developed, rel=1e-4)
    shell = idealize_sheet_metal(bracket(), STEEL, "shell")
    assert shell.thickness == pytest.approx(T * 1e-3)
    assert {e.thickness for e in shell.model.shell_elements} == {shell.thickness}


def test_the_policy_chooses_the_family():
    assert idealize_sheet_metal(bracket(), STEEL).family == "shell"
    solids = IdealizationContext(
        policies=IdealizationPolicies(beam_shell=lambda _: "solid")
    )
    assert idealize_sheet_metal(bracket(), STEEL, context=solids).family == "solid"
    beams = IdealizationContext(
        policies=IdealizationPolicies(beam_shell=lambda _: "beam")
    )
    with pytest.raises(UnsupportedModelError, match="beam"):
        idealize_sheet_metal(bracket(), STEEL, context=beams)


def test_a_pilot_hole_is_unsupported_until_it_is_defeatured():
    drilled = bracket(pilot_hole=3.0)
    with pytest.raises(UnsupportedModelError, match="SheetMetalCut"):
        idealize_sheet_metal(drilled, STEEL)
    lean = defeature(drilled, DefeaturePolicy(holes_below=4.0))
    assert lean.dropped == [("SheetMetalCut", "hole below 4 mm")]
    _, with_hole_dropped = tip_deflection(lean.dag, size=T)
    _, plain = tip_deflection(bracket(), size=T)
    assert with_hole_dropped == pytest.approx(plain)
