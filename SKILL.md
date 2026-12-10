---
name: cadbuildr-analysis
description: How to run structural (beam) analysis on CADbuildr models with cadbuildr.analysis — idealize member parts or a cadbuildr.frames weldment from the DAG, connect members, supports, exact line loads, self weight, load combinations, OpenSees linear static solve, equilibrium validation, section properties from geometry, and how to report results honestly.
---

# cadbuildr-analysis

Solver-agnostic structural analysis. The pipeline is always
**Foundation DAG / frames layout → idealize → AnalysisModel → solve → validate → report**.
Never rebuild the geometry by hand for analysis and never branch on part
names or node ids in reusable code.
The analysis model is **SI** (m, N, Pa, kg/m³); CAD is mm (converted in `interop`).

```python
from cadbuildr.analysis import (
    idealize_members, idealize_frame, ground_member, nodes_at, elements_of,
    SupportCondition, add_line_load, add_self_weight, subdivide_beams,
    LoadCase, NodalLoad, LoadCombination, CombinationTerm, MaterialModel,
    solve_static, solve_combination, check_equilibrium, floating_nodes,
    i_section, rect_hollow_section, polygon_section,
)

# A. Member parts in an assembly (cadbuildr.architecture.steel / .timber parts,
#    or any Part with a structural_member() method and a `start` anchor).
ideal = idealize_members(assembly)        # beams on system lines, connect()ed
m = ideal.model                           # ideal.members: id -> source Part

# B. A cadbuildr.frames weldment (reads frame.layout; no extra geometry)
m = idealize_frame(frame, MaterialModel.from_library("S235"))

for nid in nodes_at(m, z=0.0):            # supports by position, not by name
    m.supports.append(SupportCondition.fixed(nid))      # or .pinned(nid, free="y")
add_self_weight(m, "G")
add_line_load(m, "Q", elements_of(m, "rafter"), (0, 0, -5000.0))  # N/m, exact
m.add_load_case(LoadCase("W", [NodalLoad(node_id=nid, fx=10e3)]))
m.add_load_combination(LoadCombination("ULS", [CombinationTerm("G", 1.35), CombinationTerm("Q", 1.5)]))

r = solve_static(m, "ULS")                # a case or a combination
check_equilibrium(m, r)                   # raises EquilibriumError if unbalanced
node, umax = r.max_displacement()         # metres
mmax = r.max_abs_moment(elements_of(m, "rafter")[0])   # N·m (12 local end forces per beam)
```

## Rules

- **Connect first**: members created independently do not share nodes.
  `idealize_*` call `connect()` (merge coincident nodes, split beams at
  T-junctions). Building a model by hand? call `connect(m)`. A
  `SingularModelError` lists `floating_nodes` — usually an unconnected member.
- **Orientation**: `BeamElement.orientation` is the section depth direction;
  `SectionModel.iy` is the strong axis (bending towards the depth).
- **Loads**: `add_line_load` is exact (element `beamUniform` loads, fixed-end
  forces included) — no need to subdivide for accuracy; `subdivide_beams`
  only adds result points. Nodal loads must sit on beam nodes (else error).
- **Supports**: `SupportCondition(node, ux, uy, uz, rx, ry, rz)`; `fixed()`,
  `pinned(node, free="xy")`. A model that is a mechanism raises.
- **Scope**: the OpenSees backend assembles BEAM elements only (shells,
  springs, tension-only are not solved). Say so in reports.
- **Validate**: every solved result in a report gets `check_equilibrium`;
  compare at least one value to an independent closed form when you claim
  accuracy (benchmarks live in tests/examples, not in the pipeline).
- **Section properties**: `i_section(h, b, tw, tf, r)`, `rect_hollow_section(b, h, t)`,
  `circular_section(d, wall=None)`, `rectangular_section(b, d)`,
  `polygon_section(outer, holes, j=)` → mm values, `.to_section_model()` for SI.
- **Member contract** (to make your own member part): +Z axis from an identity
  `start` anchor, depth +Y, and `structural_member()` returning
  `StructuralMember(section, material, end=(0, 0, L), start=(0, 0, 0))`.
  Place it with `ground_member(assembly, part, start, end, depth=)`.
- Visualization (`plot_deformation_overlay_2d`, gmsh contour helpers) is not
  the structural model; never present a visualization mesh as the FE model.

## Releases, diagrams, combinations

```python
from cadbuildr.analysis import (
    BeamElement, member_diagram, extremes, en1990, asce7_lrfd, asce7_asd,
    add_combinations, solve_envelope,
)
# pinned (simple) connection: release both bending moments at an end
BeamElement("joist", "a", "b", "C24", "s", release_start=True, release_end=True)
# StructuralMember(..., release_start=True) does the same from a CAD part

d = member_diagram(m, result, "rafter")      # exact N, V, T, M along the member
print(extremes(d)["my"])                     # N·m, max |My|

names = add_combinations(m, en1990(["G"], {"Q": "A", "W": "wind", "S": "snow"}))
results = solve_envelope(m, names)           # {name: StaticResult}
asce7_lrfd({"D": "G", "L": "Q", "W": "W"})   # ASCE 7 §2.3.1; asce7_asd for §2.4.1
```

- Releases stay on the outer pieces when a member is split or subdivided.
- Diagram values use the backend's end-J sign convention; use `extremes` for design magnitudes.
