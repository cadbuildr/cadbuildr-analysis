"""Defeaturing by feature: the analysis DAG of a design."""

import pytest

pytest.importorskip("cadbuildr.foundation")

from cadbuildr.foundation import (
    Circle,
    Extrusion,
    Part,
    Point,
    Rectangle,
    Sketch,
)  # noqa: E402
from cadbuildr.foundation.dag_utils import show_dag  # noqa: E402
from cadbuildr.foundation.gen.models import Chamfer, Fillet, Hole, Text  # noqa: E402

from cadbuildr.analysis import DefeaturePolicy, defeature  # noqa: E402
from cadbuildr.analysis.surfaces import (
    DagView,
    Opening,
    add_cap_interface,
)  # noqa: E402


def block():
    """A plate with a boss, a 2 mm hole named as a port, a 0.5 mm fillet, a
    chamfer on the hole and engraved text."""
    part = Part()
    sketch = Sketch(part.xy())
    part.extrude(Rectangle.from_center_and_sides(sketch.origin, 40, 20), 10)
    boss = part.extrude(Circle(Point(sketch, -10, 0), 4.0), 14)
    hole = part.extrude(Circle(Point(sketch, 10, 0), 1.0), 10, cut=True)
    add_cap_interface(part, "port", hole, "end", Opening(medium="air"))
    add_cap_interface(part, "pad", boss, "end", Opening(medium="air"))
    part.add_operation(Fillet(solid=boss, radius=0.5))
    part.add_operation(Chamfer(solid=hole, radius=0.3))
    part.add_operation(Extrusion(Text(sketch, "CB", 5.0), 0.3, cut=True))
    return part


def operations(dag):
    view = DagView(dag)
    return [view.type(op) for op in view.deps(view.root, "operations")]


def test_default_policy_drops_text_only_and_leaves_the_design_untouched():
    design = show_dag(block())
    before = len(design["DAG"])
    lean = defeature(design)
    assert lean.dropped == [("Extrusion", "text")]
    assert operations(lean.dag) == ["Extrusion"] * 3 + ["Fillet", "Chamfer"]
    assert len(design["DAG"]) == before and not lean.lost_surfaces


def test_a_dropped_fillet_is_replaced_by_the_body_it_rounded():
    lean = defeature(block(), DefeaturePolicy(text=False, fillets_below=1.0))
    assert lean.dropped == [("Fillet", "fillet below 1 mm")]
    # the boss was already an operation: it is not listed twice
    assert operations(lean.dag) == ["Extrusion"] * 3 + ["Chamfer", "Extrusion"]


def test_a_dropped_hole_takes_its_chamfer_and_reports_its_named_surface():
    lean = defeature(block(), DefeaturePolicy(holes_below=3.0))
    assert ("Extrusion", "hole below 3 mm") in lean.dropped
    assert operations(lean.dag) == ["Extrusion", "Extrusion", "Fillet"]
    assert lean.lost_surfaces == ["port"]
    view = DagView(lean.dag)
    surfaces = [view.dep(i, "surface") for i in view.deps(view.root, "interfaces")]
    assert sum(s is not None for s in surfaces) == 1  # the pad keeps its surface


def test_sizes_are_thresholds():
    assert not defeature(block(), DefeaturePolicy(text=False, holes_below=2.0)).dropped
