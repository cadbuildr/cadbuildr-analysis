# Solver benchmark

Cases with known answers, run from Foundation designs through named surfaces,
to choose solvers on measurements. The same
cases are the regression suite: `tests/integration/test_solver_benchmark.py`.

Each case (`cases.py`) is a design whose held, loaded or heated faces are
interfaces and whose material is a name of the materials library, a study
(`cadbuildr.analysis.studies`) on those names, and a closed form. The body
mesh is the library's `msh` patch export (`mesh.py` reads it back). An adapter
(`*_solver.py`) turns that into one solver's input. No adapter reads a
coordinate or a face index.

```bash
uv sync --all-extras
uv pip install "xlb[warp]"        # candidate under evaluation, not a locked dependency
# CalculiX: apt install calculix-ccx.  OpenFOAM: docker pull opencfd/openfoam-run:2606
uv run --no-sync python examples/solver_benchmark/run.py \
    --out examples/solver_benchmark/results/<date>-<machine>.json
```

## Results, 2026-12-07, CPU only

Machine: 4 cores of an Intel Xeon at 2.3 GHz, 16 GB, no GPU
(`results/2026-12-07-cpu.json`). One run each, wall time of the solve step
including the solver's own meshing (OpenFOAM) or start-up (CalculiX, XLB
kernel compilation); the tetrahedra shared by scikit-fem and CalculiX took
0.1 to 0.8 s on top. "Balance" is reaction over load, heat in over heat
out, or flow out over flow prescribed: 1 when the solution is in equilibrium.

| Case | Solver | Licence | Result | Reference | Error | Balance | Size | Wall time |
|---|---|---|---|---|---|---|---|---|
| cantilever | scikit-fem 12.0.2 | BSD-3-Clause | -0.000191 m | -0.0001919 | 0.50% | 1.0000 | 3,378 cells, 19,551 unknowns | 3.5 s |
| cantilever | CalculiX 2.21 | GPL-2.0 (subprocess) | -0.000191 m | -0.0001919 | 0.50% | 1.0000 | 3,378 cells, 19,551 unknowns | 0.6 s |
| plate-with-hole | scikit-fem 12.0.2 | BSD-3-Clause | 3.133e+08 Pa | 3.14e+08 | 0.23% | 1.0000 | 23,504 cells, 142,881 unknowns | 52.5 s |
| plate-with-hole | CalculiX 2.21 | GPL-2.0 (subprocess) | 3.162e+08 Pa | 3.14e+08 | 0.69% | 1.0000 | 23,504 cells, 142,881 unknowns | 6.7 s |
| heated-fin | scikit-fem 12.0.2 | BSD-3-Clause | 2.821 W | 2.822 | 0.02% | 1.0000 | 3,636 cells, 6,669 unknowns | 0.2 s |
| heated-fin | CalculiX 2.21 | GPL-2.0 (subprocess) | 2.811 W | 2.822 | 0.40% | 0.9962 | 3,636 cells, 6,669 unknowns | 0.5 s |
| laminar-duct | OpenFOAM v2606 | GPL-3.0 (container) | 0.572 m/s2 | 0.5831 | 1.90% | 1.0000 | 27,951 cells | 9.5 s |
| laminar-duct | XLB 0.3.2 | Apache-2.0 | 0.6032 m/s2 | 0.5831 | 3.45% | 1.0215 | 24,000 cells | 146.8 s |

Reading it:

- **Structural and thermal.** scikit-fem and CalculiX solve the same
  ten-node tetrahedra. They agree to 7 digits on the cantilever, to 0.4% on
  the fin and to 0.9% on the peak stress at the hole, where they recover
  nodal stress differently; both are within 0.7% of every closed form.
  CalculiX is 8 times faster at 143,000 unknowns. scikit-fem's time is
  SciPy's SuperLU factorisation plus assembly and stress recovery in Python
  (on an earlier 86,000-unknown mesh: 7 s of 18 s in SuperLU). Accuracy does
  not separate them; licence and packaging do (BSD and in-process, against
  GPL and a separate program).
- **The hole needs a fine mesh.** Gmsh does not return the same mesh twice.
  At 4 mm elements (5 across the hole diameter) the peak stress moved between
  1% and 6% below the closed form from one mesh to the next, for both
  solvers. At 2.5 mm it stays within 2%. The case runs at 2.5 mm over the
  whole plate because the hole is not a named surface yet, so it cannot be
  refined alone.
- **Internal flow at Reynolds number 20.** OpenFOAM: 1.9% in 10 s, meshing
  and container start included (24 s in another run on the same machine).
  XLB on the CPU: 3.5% in 147 s for the same cell size. Lattice Boltzmann is
  weakly compressible, so a slow viscous flow in a long duct forces a low
  lattice velocity (0.02 here, for a 3.4% density drop) and 36,000 steps.
  XLB ran 5.9 million cell updates per second on these 4 cores. What it does
  on a GPU, and on the external-flow cases the method suits better, is what
  a GPU run would measure.

## Not run yet, and why

| Candidate or case | State |
|---|---|
| Flow over a cylinder (drag coefficient), wing section (lift slope) | Not built. The body is the part and the far field belongs to the study, so no new reference kind is needed, but on this CPU the lattice run takes hours. Worth running on a GPU, for OpenFOAM and XLB. |
| XLB on a GPU | Not measured: the table above is CPU only. The adapter runs as is: Warp picks the GPU. |
| SPUMA, NeoN (OpenFOAM GPU track) | Need a GPU and a build from source. |
| `fieldcraft` (Rust) | Not on crates.io or PyPI on 2026-12-06. |
| `russell` (Rust) | A numerics library (sparse solver wrappers, ODE, tensors), not a solver that takes one of these cases. Nothing to run without writing the finite elements. |
| `faer` (Rust) | A linear algebra base, not a solver. The measurement that matters: factorise the plate's 142,881-unknown stiffness matrix, against SuperLU. |
| MFEM | On PyPI as `mfem` 4.10; adapter not written. |

## Solver choice

- **Structural, thermal, modal: stay on scikit-fem.** It is correct on the
  set and permissive. Its cost is the linear solve and Python assembly, both
  replaceable without changing solver.
- **Fast-loop CFD: not decided.** It needs the GPU run of XLB on the cylinder
  and the wing section. On a CPU, OpenFOAM wins the one flow case by a factor
  of 6 to 15 and is the reference.
- **Rust solver: none to onboard.** Nothing found that can be run on this
  set. The one Rust measurement worth making is `faer` on our own matrices.

## Adding a candidate

Write `<name>_solver.py` with `NAME`, `LICENCE`, `version()` and either
`solve(case, tets, material)` (body mesh) or `solve_duct(...)` (flow), returning the
case's quantity and a balance; register it in `run.py`. Adding a case: one
`Case` in `cases.py` with its closed form, its source and the tolerance the
regression suite holds every solver to.
