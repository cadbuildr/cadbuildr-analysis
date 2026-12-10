# cadbuildr-analysis

## Summary

Shared, solver-agnostic structural analysis: an SI beam model, idealization from
CAD (member parts, `cadbuildr.frames` layouts), connectivity, section properties,
load combinations, an OpenSees static backend and equilibrium checks.

## Install

`cadbuildr-analysis` 0.1.0 needs `cadbuildr-foundation` 0.4.1, which is tagged
on its open repo but not yet on PyPI. Until it is, install from a clone with
[uv](https://docs.astral.sh/uv/), which builds foundation from its `v0.4.1`
tag (needs a Rust toolchain):

```bash
git clone https://github.com/cadbuildr/cadbuildr-analysis
cd cadbuildr-analysis
uv sync --all-extras
```

Once foundation 0.4.1 is on PyPI, `pip` works too:

```bash
pip install cadbuildr-analysis            # model, idealization, checks
pip install "cadbuildr-analysis[opensees]"  # + the OpenSees beam solver (Python 3.12+)
```

OpenSeesPy is free for research, education and internal use; see
"Licence of the beam solver" below before shipping it in a product.

## Pipeline

```text
Foundation DAG / frames layout --idealize--> AnalysisModel --solve--> StaticResult
                                                  |                        |
                                   connect / loads / combinations   check_equilibrium, plots
```

## Guidelines

- Geometry comes from the DAG, never re-drawn.
- No shape-specific builders, part-name or node-id branching in reusable code.
- Analysis model is SI (m, N, Pa); CAD inputs are mm, converted only in `interop/`.
- Fail loudly with named errors (`SingularModelError`, `UnknownLoadCaseError`, ...).
- State solver scope: the OpenSees backend assembles beams, 4-node shells and 8-node bricks (bricks not mixed with the other two).
- Every solved example checks equilibrium (`check_equilibrium`), not only formulas.
- Closed-form benchmarks live in tests/examples, never in the generic pipeline.

## Dependencies

### Upstream

- cadbuildr-foundation (the materials library `cadbuildr.foundation.materials`; `interop` reads Foundation assemblies)
- openseespy (optional, `[opensees]` extra: the beam solver; see "Licence of the beam solver")

### Downstream

- cadbuildr-architecture (`timber` and `steel`, through its `[analysis]` extra)

## Releases, diagrams and combinations

- Member end releases, exact N/V/M diagrams, EN 1990 / ASCE 7 combination generators and `solve_envelope`.

## Usage

A 2.5 m steel cantilever with a 5 kN tip load, solved and checked against
beam theory (needs the `[opensees]` extra):

```python
from cadbuildr.analysis import check_equilibrium, solve_static
from cadbuildr.analysis.core import MaterialModel, SectionModel
from cadbuildr.analysis.core.analysis_model import AnalysisModel
from cadbuildr.analysis.core.conditions import SupportCondition
from cadbuildr.analysis.core.elements import BeamElement
from cadbuildr.analysis.core.geometry import Node
from cadbuildr.analysis.core.loads import LoadCase, NodalLoad

m = AnalysisModel()
for i in range(11):
    m.add_node(Node(id=f"n{i}", x=0.25 * i, y=0.0, z=0.0))
m.add_material(MaterialModel(name="steel", young_modulus=200e9, density=7850.0))
m.add_section(SectionModel(name="H", area=0.0075, iy=8.0e-5, iz=6.0e-6, j=2.5e-6))
for i in range(10):
    m.beam_elements.append(BeamElement(id=f"e{i}", start_node_id=f"n{i}",
                                       end_node_id=f"n{i+1}", material="steel", section="H"))
m.supports.append(SupportCondition(node_id="n0"))   # fixed
m.add_load_case(LoadCase(name="tip", nodal_loads=[NodalLoad(node_id="n10", fz=-5000.0)]))

result = solve_static(m, "tip")
check_equilibrium(m, result)                        # raises EquilibriumError if unbalanced
print(result.displacements_by_node["n10"][2])       # about -0.00163 m = -PL^3/(3EI)
```

From CAD, `idealize_members(assembly)` turns every member part of a Foundation
assembly into beams on their system lines, with coincident nodes merged; the
model then takes supports, loads and `solve_static` as above. A
`cadbuildr.frames.Frame` (from the separate `cadbuildr-frames` library)
idealizes directly from its layout:
`idealize_frame(frame, MaterialModel.from_library("S235"))`.

### Materials

Density and stiffness come from the materials library in Foundation
(`cadbuildr.foundation.materials`), the same records the bill of materials
uses for mass. `MaterialModel.from_library("S235")` builds the beam material
from a name. `component_materials(assembly)` returns the record of every part,
keyed by its path, from the name on the part's `Material`; a part with no
material, or one the library does not know, raises `UnknownMaterial` before
any solve.

### Licence of the beam solver

`solve_static` runs on OpenSeesPy, installed with `cadbuildr-analysis[opensees]`
and never by default. Its licence (`LICENSE.md` in the `openseespy` 3.8.0.0
wheel, checked 2026-12-06) allows research, education and internal use, and
requires a commercial licence for "an application or cloud-based service that
uses import openseespy". OpenSees itself has the same terms (UC Berkeley
`COPYRIGHT`: commercial distribution needs a licence from the Office of
Technology Licensing). Do not install the extra in a product or hosted service
without that licence.

### The member contract

A member part (mm, part-local) runs along **+Z** from the origin, section depth
along **+Y**; it has an identity anchor `start` and a `structural_member()`
method returning a `StructuralMember` (section, material, system line).
`ground_member(assembly, part, start, end, depth=...)` places it without
transforms; `idealize_members` reads the world pose from the DAG.

### Section properties

`i_section`, `rect_hollow_section`, `circular_section`, `rectangular_section`
and `polygon_section` (any outline with holes) return `SectionProperties` in mm
with `.to_section_model()` for the solver. `i_section` with the root radius
matches EN tables within 1 % (tested); `en10219_rhs` adds EN 10219-2 corner radii (within 0.5 % of tables).

### Named surfaces

`cadbuildr.analysis.surfaces` hands the faces of a design to a mesher or
solver under the names the design gave them. An interface carries a `surface`:
a reference to faces by the feature that makes them (`pad.cap("end")`,
`duct.sides()`, `hole.faces()`), so the name follows the feature through every
edit of the code.

```python
from cadbuildr.analysis.surfaces import Opening, resolve_surfaces, write_patches

duct = Part()                                            # the fluid, modelled as a body
air = duct.extrude(Rectangle.from_center_and_sides(Sketch(duct.xy()).origin, 40, 20), 120)
duct.add_interface(Opening(medium="air"), on=air.cap("start"), name="inlet")
duct.add_interface(Opening(medium="air"), on=air.cap("end"), name="outlet")

report = resolve_surfaces(duct)       # builds with castiron, finds each surface on the body
report.check()                        # raises UnresolvedSurfacesError before any solver runs
write_patches(report, "case/constant/triSurface")   # duct.stl: solid inlet / outlet / walls
```

| Reference | Faces | Resolved for |
|---|---|---|
| `feature.cap("start" \| "end")` | The cap of a sweeping feature | `Extrusion` (any end condition, also cutting: a pocket floor, or the opening a through cut leaves), `Loft`, patterns of them; the start of a `Sweep` or partial `Lathe` |
| `feature.sides(element=None)` | The faces swept from the profile, or from one sketch element | `Extrusion`, `Loft`; one element on a straight `Extrusion` |
| `feature.faces()` | Every face the feature leaves on the body | Any feature: a hole wall, a pocket, a boss, a pattern, a fillet or chamfer |

Each surface resolves to one status: `intact`, `trimmed` (later features
removed part of it), `split` (more pieces than the feature left, still one
patch), `merged` (it lay in a larger face with no edge at its outline, and was
cut out of it along that outline), `open` (the cap of a cut that left no face:
an opening, reported with its outline and in no patch), `missing` (removed or
covered) or `unsupported`. The last two stop the export. `patches.json`
records every patch with its status and the hash of the DAG it was built from.

`feature.faces(plane)` keeps only the faces on that plane (the inlet disc of a
revolved nozzle). Curved faces are matched facet by facet against the
feature's own solid. This is exact with castiron (IronStream booleans keep the
facets of their operands); a kernel that re-meshes curved faces needs its own
face query behind `BuiltGeometry`. Faces no interface claims form the `walls`
patch (`default_patch=`). Not resolved yet: the end cap of a `Sweep` or
partial `Lathe`, and faces picked by a finder rule (`FaceFinderRef`). Install
with `pip install cadbuildr-analysis[surfaces]`.

### Meshes with named boundaries

`meshing.mesh_body(report.bodies[name], size)` makes linear tetrahedra with
Gmsh (`[mesh]` extra), in metres; every boundary triangle carries its surface
name, and the mesh volume and each patch area are checked against the kernel
body. `write_mesh` writes `.msh` (physical names), `.inp` (`*NSET` /
`*SURFACE`), `.su2` (`MARKER_TAG`), `.bdf`, `.vtu` and an OpenFOAM `polyMesh`
folder.

### Mesh-based solvers

The adapters below take a `TaggedMesh` and a study, check the study against
the mesh's patch names first (`study.check`), and return results by surface
name.

| Module | Studies | Runs |
|---|---|---|
| `backends.fem` | structural, modal, thermal | in process (scikit-fem, `[fem]` extra) |
| `backends.calculix` | structural (static, buckling), modal, thermal | `ccx`, or `CADBUILDR_CCX` |
| `backends.su2` | gas flow (compressible, inviscid) | `SU2_CFD`, or `CADBUILDR_SU2` |
| `backends.rocketpy_flight` | flight, with mass properties from the bodies | RocketPy |

Materials come from the Foundation library by name (`materials={"beam":
"s235"}`, or the component's own `Material`). `cadbuildr.analysis.mass`
gives exact mass, centre and inertia of kernel bodies (`mass.bodies(design)`)
and combines them with lumped masses. External solvers run as separate
processes (`{case}` in the command stands for the case folder, so a container
works); a missing solver raises `SolverUnavailableError`. Solver tests are
marked `solver` and run with `CADBUILDR_RUN_SOLVERS=1`.

Examples (`examples/`): `benchmarks.py` (every structural path against closed
forms, as a table), `beam_three_ways.py`, `nozzle_su2.py`,
`rocket_flight.py`, `duct_flow_openfoam.py`, and `field_bands.py` (a solver
field drawn as coloured bands in the CADbuildr viewer).

### Flow studies and the OpenFOAM adapter

A study binds conditions to interface names or groups (SI units); every other
face is a no-slip wall. It is data beside the design and reruns unchanged
after a geometry edit.

```python
from cadbuildr.analysis.backends.openfoam import run_flow
from cadbuildr.analysis.studies import AIR_20C, FlowStudy, PressureOutlet, VelocityInlet

study = FlowStudy(
    medium=AIR_20C,
    conditions={"inlet": VelocityInlet(2.0), "outlets": PressureOutlet(0.0)},   # "outlets": a group
)
result = run_flow(study, manifold, "out/manifold", memory="4g", cpus=2, timeout=1800)
result.outflow_share()      # {"outlet_1": 0.27, "outlet_2": 0.25, ...}
result.pressure["inlet"]    # Pa, area mean; result.force["walls"]: N on the wall patch
```

`run_flow` is `write_case` (background mesh, snappyHexMesh with one region per
patch, boundary files from the conditions), `run_case` and `read_results`.
A condition that names no interface, or an `Opening` without a condition,
raises `StudyError` before meshing; a run that fails, times out, stops at the
iteration limit or does not conserve flow raises `SolverRunError`.

OpenFOAM is GPL-3. It runs as a separate process in the
`opencfd/openfoam-run` image (`docker`, no network, capped memory, CPU and
time); nothing in this package imports or bundles it.

Scope: steady incompressible flow, `turbulence="laminar"` or `"kOmegaSST"`
(wall functions), one fluid part modelled as a body, serial, uniform cells
without boundary layers.
`cadbuildr/analysis/examples/manifold_flow_openfoam.py` reports the flow split of a manifold per
outlet name; `examples/duct_flow_openfoam.py` is the benchmark against the
closed-form laminar pressure gradient.

The same names go to other tools through other files:

```python
from cadbuildr.analysis.surfaces import MeshControl

write_patches(
    report, "export",
    formats=["stl", "msh", "step"],
    controls={"duct": MeshControl(size=6), "duct.inlet": MeshControl(size=2, layers=3, first_layer=0.1)},
    step_prefix="NS_",
)
```

| Format | File | Names | Read by |
|---|---|---|---|
| `stl` | one `solid` block per patch | solid names | snappyHexMesh, cfMesh |
| `msh` | tetrahedral mesh of the body (needs the `gmsh` extra) | one physical group per patch, one for the part | DOLFINx, scikit-fem, Elmer and CalculiX converters |
| `step` | one solid, in millimetres | face names (`step_prefix` + patch) | Ansys, STAR-CCM+; SimScale with `NS_` |

`MeshControl` (lengths in mm) is keyed by patch (`duct.inlet`, `duct.walls`)
or by part (`duct`) and is written with the patch in `patches.json`. The `msh`
export meshes to the sizes; it does not grow boundary layers, and says so in
the manifest notes.

The kernel hands over triangles, so both files are built from them and nothing
is drawn again. In the STEP file a flat region of a patch is one face and a
curved surface is its flat facets, each with the patch name. The Gmsh mesh
follows the same facets.

### Idealisation from features

The feature tree already says what a classical chain has to recover from the
solid, so the analysis model is built from the DAG.

```python
from cadbuildr.analysis import DefeaturePolicy, defeature, idealize_sheet_metal

lean = defeature(part, DefeaturePolicy(fillets_below=1.0, holes_below=4.0))
lean.dropped          # [("SheetMetalCut", "hole below 4 mm"), ...]
lean.lost_surfaces    # interfaces whose named surface was on a dropped feature

shell = idealize_sheet_metal(lean.dag, steel)            # policy: shells for sheet metal
solid = idealize_sheet_metal(lean.dag, steel, "solid")   # same section, bricks
shell.model.supports = [SupportCondition.fixed(n) for n in shell.edge("root")]
```

- `defeature` returns the same serialized DAG without threads, text and, below
  the sizes you state, fillets, chamfers and round holes. A dropped modifier is
  replaced by the body it modified; features built on a dropped one go with it.
- `idealize_sheet_metal` builds the mid-surface from the feature (mold line
  offset by half a thickness, true bend arcs), not from the solid. The solid
  model is the same section at several depths, so both share the edge names
  `root`, `free`, `start_side`, `end_side`. The family comes from the
  idealisation policy (`IdealizationContext`) unless given.
- Checked: an L bracket solved both ways agrees within 2 % on tip deflection
  with elements one thickness long
  (`tests/integration/test_sheet_metal_idealization.py`).

Scope today: one `SheetMetalContourFlange` per design; other sheet-metal
operations raise `UnsupportedModelError`. The solid model is built from the
feature's section, not from a kernel body: castiron does not build bends.
Axisymmetric models from revolves and half models from `Mirror` are not built.

`examples/solver_benchmark/` runs cases with closed-form answers on several
solvers, from studies on interface names and the `msh` patch export, and keeps
the results table.

### Studies

`cadbuildr.analysis.studies` says what happens in one scenario. A study is
data stored beside the design (`to_dict` / `Study.from_dict`), keyed by
interface name or group, so it binds unchanged to every revision of the design.

```python
from cadbuildr.analysis.studies import Bolted, Force, StructuralStudy, bind

bracket.add_operation(Hole(p, 2.75, 6, fastener="M5", group="mount"))  # ScrewHole interfaces
add_cap_interface(bracket, "seat", pad, "end", LoadFace())

study = StructuralStudy(
    supports={"mount": Bolted()},                # the whole group, 4 holes or 6
    loads={"seat": Force((0, 0, -400.0))},       # N
)
bound = bind(study, bracket).check()             # raises StudyError before any mesher runs
bound.targets("mount")                           # the interfaces, with their resolved surfaces
bound.mesh_key, bound.result_key                 # a changed load keeps the mesh key
```

`bind` reports every problem together: surfaces that do not resolve, a
condition or mesh control naming nothing, an `Opening` with no condition in a
`FlowStudy`, a component with no material, a body that is not closed.
Interface types to put on the design: `Opening`, `Support`, `LoadFace`,
`HeatSource`, `SymmetryPlane`, plus the ones features already make
(`ScrewHole`, stdlib `Port`).

Studies: `StructuralStudy` (supports, loads, optional acceleration),
`ModalStudy`, `ThermalStudy` (sources, boundaries, volumetric generation),
`FlowStudy` and `GasFlowStudy`. Conditions: `Fixed`, `Bolted`,
`Displacement`, `Symmetry`, `Force`, `Pressure`, `Temperature`, `HeatPower`,
`HeatFlux`, `Convection`, `VelocityInlet`, `PressureOutlet`,
`StagnationInlet`, `Wall`. Besides `bind`, `study.check(patches)` is the gate
a mesh-based solver runs on the patches it is given: a body that is not held,
nothing loading it, a flow without an outlet, a condition of the wrong
physics. An interface without a surface (a `ScrewHole`) binds by name only.

### Derived regions

The same build gives the regions and interfaces nobody draws
(`surfaces/regions.py`):

```python
from cadbuildr.analysis.surfaces import contact_pairs, fluid_region, rotating_zones

air = fluid_region(enclosure, name="air").check()   # the cavity, closed at its openings
write_patches(air, "case/constant/triSurface")      # air.stl: solid vent_in / fan / case / pcb / cpu / heatsink
contact_pairs(enclosure)                            # case|pcb, pcb|cpu, cpu|heatsink: joint, area, faces
fluid_region(glider, farfield=[[500, 1000], [300, 300], [300, 300]], symmetry="xz")
rotating_zones(pump)                                # axis of each RevoluteJoint, cylinder around its component
```

- **Cavity.** The space of a box around the design that the components leave
  free, minus the part that reaches the box. Every `Opening` or stdlib `Port`
  interface is closed first, and the closing cap is a surface of the report
  under the interface's name (`air.vent_in`). An opening whose interface names
  the cap of the cut that makes it (`add_cap_interface(case, "vent_in", cut,
  "end", Opening())`) is closed along that outline. One without a surface (a
  `Port`) is closed around its anchor, up to the edge of the face the anchor
  lies on, so the anchor must be at the centre of a bore. A design with no
  closed cavity, or an opening that closes nothing, stops the export.
- **Far field.** With `farfield` (mm beyond the design) the region is the box
  minus the components, openings left open; its faces are the patches `xmin`
  to `zmax`, and `symmetry` cuts the box at a plane through the origin.
- **Walls.** Every other face of the fluid goes to the patch named by the path
  of the component it lies on: these are the solid-to-fluid interfaces.
- **Contact pairs.** Components that a joint connects (the two interfaces of an
  `assembly.connect`) or whose faces touch. Faces are not imprinted: a triangle
  counts when its centroid lies on the other component, and `area` is exact
  when the smaller face lies wholly on the larger one.
- **Rotating zones.** A cylinder about the joint axis, not a swept profile.

A cap sits 0.01% of the design's size inside its opening, so that the cavity
and the outside share no edge. `cadbuildr/analysis/examples/enclosure_regions.py` is the
enclosure of the plan (section 6.3).

### Optional extras

- `surfaces`: castiron + IronStream, the in-process kernel `surfaces` builds bodies with.
- `mesh`: Gmsh + meshio, for `meshing.mesh_body`.
- `fem`: scikit-fem + SciPy, for `backends.fem`.
- `benchmark`: scikit-fem, for `examples/solver_benchmark`.
- `gmsh`: the `msh` patch export and visualization meshing (`interop.foundation_gmsh`) — not the structural model.
- `viz`: matplotlib plots (`plot_deformation_overlay_2d`, `plot_surface_deformation_contour`).
