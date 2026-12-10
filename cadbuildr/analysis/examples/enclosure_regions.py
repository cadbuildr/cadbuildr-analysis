"""Electronics enclosure: its air region and region interfaces, with no face
picked by hand.

    python examples/enclosure_regions.py [out_dir]

Writes ``air.stl`` (one named solid per patch) and ``patches.json``.
"""

import sys

from cadbuildr.foundation import (
    Anchor,
    Assembly,
    Circle,
    Extrusion,
    Part,
    Point,
    Rectangle,
    Sketch,
)
from cadbuildr.foundation.interfaces import Interface, mate_rule

from cadbuildr.analysis.surfaces import (
    Opening,
    add_cap_interface,
    contact_pairs,
    fluid_region,
    write_patches,
)

CASE = (100.0, 60.0, 40.0)  # outside, mm
WALL = 2.0
PCB = (80.0, 40.0, 1.6)
CPU = (20.0, 20.0, 3.0)
HEATSINK = (40.0, 40.0, 10.0)
VENT = (30.0, 10.0)
FAN_RADIUS = 8.0


class Seat(Interface):
    """A flat face another component sits on (+Z out of the face)."""

    ROLE = "female"


class Foot(Interface):
    """The flat face a component sits on (+Z out of the face)."""

    ROLE = "male"


@mate_rule(Foot, Seat)
def foot_on_seat(foot, seat, ctx):
    return None


def block(name, size):
    """A box on its XY plane, with a ``top`` seat and a ``bottom`` foot."""
    part = Part()
    part.name.value = name
    sketch = Sketch(part.xy())
    solid = part.extrude(
        Rectangle.from_center_and_sides(sketch.origin, size[0], size[1]), size[2]
    )
    part.add_interface(Seat(), Anchor.from_plane(solid.end_face_plane(), "top"))
    part.add_interface(Foot(), Anchor.from_plane(part.xy(), "bottom").flipped("bottom"))
    return part


def case():
    """A closed box with a vent in its +X wall and a fan opening in its -X wall."""
    part = Part()
    part.name.value = "case"
    sketch = Sketch(part.xy())
    w, d, h = CASE
    part.extrude(Rectangle.from_center_and_sides(sketch.origin, w, d), h)
    hollow = Extrusion(
        Rectangle.from_center_and_sides(sketch.origin, w - 2 * WALL, d - 2 * WALL),
        start=WALL,
        end=h - WALL,
        cut=True,
    )
    part.add_operation(hollow)
    part.add_interface(Seat(), Anchor.from_plane(hollow.start_face_plane(), "floor"))
    side = Sketch(part.yz())
    centre = Point(side, 0.0, h / 2)
    vent = Extrusion(
        Rectangle.from_center_and_sides(centre, *VENT),
        start=w / 2 - WALL,
        end=w / 2,
        cut=True,
    )
    fan = Extrusion(
        Circle(centre, FAN_RADIUS), start=-(w / 2 - WALL), end=-w / 2, cut=True
    )
    for name, cut in (("vent_in", vent), ("fan", fan)):
        part.add_operation(cut)
        add_cap_interface(part, name, cut, "end", Opening(medium="air"))
    return part


def enclosure():
    assembly = Assembly()
    assembly.name.value = "enclosure"
    box, pcb, cpu, heatsink = (
        case(),
        block("pcb", PCB),
        block("cpu", CPU),
        block("heatsink", HEATSINK),
    )
    assembly.add_component(box)
    assembly.connect(pcb, box.interface("floor"))
    assembly.connect(cpu, pcb.interface("top"))
    assembly.connect(heatsink, cpu.interface("top"))
    return assembly


if __name__ == "__main__":
    design = enclosure()
    air = fluid_region(design, name="air").check()
    print(air.summary())
    for patch in air.bodies["air"].names:
        print(f"  air|{patch}")
    for pair in contact_pairs(design):
        print(f"  {pair.name:<16} {pair.joint}  {pair.area:.1f} mm2")
    if len(sys.argv) > 1:
        write_patches(air, sys.argv[1])
