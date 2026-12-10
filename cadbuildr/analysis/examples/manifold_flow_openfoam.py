"""Flow split of a manifold, from a study, reported by interface name.

The fluid is modelled as a part: a header with one inlet and N branches made
in a loop, each ending in an outlet of the group ``outlets``. The study sets
one condition for the group, so changing N changes the patches and not the
study.

    python -m cadbuildr.analysis.examples.manifold_flow_openfoam <case_dir> [branches]

Needs docker. The module sits inside the package so the tests can import it.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict

from cadbuildr.analysis.backends.openfoam import run_flow
from cadbuildr.analysis.studies import FlowStudy, Medium, PressureOutlet, VelocityInlet

HEADER_MM, BRANCH_MM, PITCH_MM, BRANCH_LENGTH_MM = 20.0, 10.0, 30.0, 40.0

STUDY = FlowStudy(
    medium=Medium("oil", density=870.0, viscosity=1e-4),  # Reynolds 20 in the header
    conditions={"inlet": VelocityInlet(0.1), "outlets": PressureOutlet(0.0)},
    cell_size=1.25e-3,
)


def manifold(branches: int = 4):
    from cadbuildr.foundation import Part, Point, Rectangle, Sketch

    from cadbuildr.analysis.surfaces import Opening, add_cap_interface

    part = Part()
    part.name.value = "manifold"
    header = part.extrude(
        Rectangle.from_center_and_sides(Sketch(part.xy()).origin, HEADER_MM, HEADER_MM),
        PITCH_MM * (branches + 1),
    )
    add_cap_interface(part, "inlet", header, "start", Opening(medium="oil"))
    side = Sketch(part.xz())
    for i in range(1, branches + 1):
        # From the header's mid-plane out through its wall.
        branch = part.extrude(
            Rectangle.from_center_and_sides(
                Point(side, 0.0, i * PITCH_MM), BRANCH_MM, BRANCH_MM
            ),
            BRANCH_LENGTH_MM,
        )
        add_cap_interface(
            part, f"outlet_{i}", branch, "end", Opening(medium="oil"), group="outlets"
        )
    return part


if __name__ == "__main__":
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    result = run_flow(STUDY, manifold(count), sys.argv[1], cpus=4)
    print(
        json.dumps(
            {**asdict(result), "outflow_share": result.outflow_share()}, indent=2
        )
    )
