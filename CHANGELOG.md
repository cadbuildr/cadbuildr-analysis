# Changelog

## 0.1.0

Released 2026-12-10. Needs `cadbuildr-foundation>=0.4.1`.

First public release, as `cadbuildr-analysis` (import `cadbuildr.analysis`).

- Import from `cadbuildr.analysis`. `cadbuildr.analysis_core` still works for
  this release and raises a `DeprecationWarning`; it goes away in 0.2.0.
- Domain libraries reach it through an `[analysis]` extra, e.g.
  `cadbuildr-architecture[analysis]`.
- `openseespy` is no longer installed by default: the beam solver needs
  `cadbuildr-analysis[opensees]`. OpenSeesPy is free for research, education
  and internal use; a product or hosted service needs a commercial licence
  (README, "Licence of the beam solver").
- Materials come from the materials library in `cadbuildr-foundation`:
  `MaterialModel.from_library("S235")`, and `component_materials(assembly)`
  reads the material of each part and raises `UnknownMaterial` for a part
  without one.

- `defeature(design, DefeaturePolicy(...))`: the design's DAG without threads,
  text and small fillets, chamfers and holes, with the dropped features and the
  named surfaces that were on them.
- `idealize_sheet_metal`: shell or solid-brick model of a contour-flange part
  from its features, with named edges; the idealisation policy picks the family.
- OpenSees backend: assembles `ShellMITC4` shells and `SSPbrick` solids
  (`SolidElement`) next to beams, and solves with a sparse solver.
- `cadbuildr.analysis.surfaces`: resolve interface surfaces
  (`Interface.surface`, a `FeatureCapRef`) on the built body and export them as
  named STL patches with a manifest; unresolved surfaces raise before export.
  New `[surfaces]` extra. Needs `cadbuildr-foundation>=0.4.1`.
- `feature.faces(plane)`: only the faces of a feature on one plane (the inlet
  disc of a revolved nozzle); a circle of a profile as a side element.
- `meshing`: tetrahedral meshes with named boundaries (`mesh_body`, metres)
  written as `.msh`, `.inp`, `.su2`, `.bdf`, `.vtu` and OpenFOAM `polyMesh`.
- `studies` is a package: `GasFlowStudy`; conditions `Displacement`,
  `HeatFlux`, `StagnationInlet`, `Wall`; `Bolted` solves as fixed;
  `study.check(patches)`, the gate a mesh-based solver runs; materials by name
  from the Foundation library (`study.material_for(path)`).
- `backends.fem` (scikit-fem, in process), `backends.calculix`,
  `backends.su2` and `backends.rocketpy_flight` adapters on a `TaggedMesh`;
  `mass`: exact mass properties of kernel bodies (`mass.bodies(design)`).
- New extras `mesh` and `fem`.
- Surfaces beyond extrusion caps: sides (all, or swept from one sketch
  element), every face of a feature (hole walls, pockets, patterns, fillets),
  caps of cutting features (pocket floors, openings), caps of lofts and of any
  extrusion end condition. Curved faces resolve facet by facet. A cap merged into a larger face is cut out
  along its outline instead of stopping the export. New status `open`.
- `examples/solver_benchmark`: cases with closed-form answers (cantilever,
  plate with a hole, heated fin, laminar duct) run on scikit-fem, CalculiX,
  OpenFOAM and XLB, with the results table and a regression test. New
  `[benchmark]` extra.
- `cadbuildr.analysis.studies`: `StructuralStudy`, `ModalStudy`, `FlowStudy`
  and `ThermalStudy` bind conditions to interface names or groups, materials
  to component paths and mesh controls to either; `bind(study, design)` is the
  one pre-solve gate and gives the mesh and result cache keys. New interface
  types `Support`, `LoadFace`, `HeatSource`, `SymmetryPlane`.
- `cadbuildr.analysis.surfaces`: `fluid_region` (the cavity of a part or
  assembly closed at its `Opening` / `Port` interfaces, or a far-field box
  with an optional symmetry plane, one patch per component), `contact_pairs`
  (components joined or touching) and `rotating_zones` (axis and envelope from
  each `RevoluteJoint`).
- `write_patches(..., formats=("stl", "msh", "step"))`: the same patch names
  as Gmsh physical groups on a volume mesh (`[gmsh]` extra) and as face names
  in a STEP file. `MeshControl` sets sizes and boundary layers per patch or
  part; they are written with the patch in `patches.json`. The manifest lists
  a part's files under `files` (was `file`).
- `cadbuildr.analysis.studies`: `FlowStudy` binds `VelocityInlet` /
  `PressureOutlet` to interface names or groups; problems raise `StudyError`
  before meshing.
- `cadbuildr.analysis.backends.openfoam`: writes a flow study as an OpenFOAM
  case, runs it in the `opencfd/openfoam-run` container (memory, CPU and time
  caps) and returns flow rate and mean pressure per opening and force per wall
  patch, by interface name. Laminar and k-omega SST, steady, incompressible.
