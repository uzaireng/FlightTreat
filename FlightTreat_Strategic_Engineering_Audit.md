# FlightTreat — Strategic Engineering Audit

**Date:** 25 December 2026  
**Repo state:** `main` at commit `770ad46`  
**What this file is:** a plain-language record of the architecture audit and the answers to the strategic questions.

This is not a claim that FlightTreat is already ANSYS-class CFD. It is a check of what the code actually does today, and whether that can grow into the long-term product.

---

## 1. Short answer

FlightTreat today is a **fast, low-order aerodynamics tool**.

It can:

- build simple 2D airfoils and 3D wing/body shapes
- put panels on those shapes
- solve 2D flow with a panel method plus a boundary layer
- solve 3D flow with an **inviscid** panel method
- report lift, drag, moment, and surface pressure
- show the result in a Streamlit workbench

It cannot yet:

- run Navier–Stokes CFD
- make a volume mesh
- model 3D turbulence or 3D separation
- predict stall
- run as a full SaaS workspace (API, jobs, login, cloud)

**The 2D solver is useful and should stay.**  
**The 3D panel solver cannot grow into high-fidelity CFD.**  
**A separate 3D CFD engine should start as a parallel track.** The practical first step is to connect an existing solver such as OpenFOAM or SU2, not to write a new Navier–Stokes code from scratch.

---

## 2. What the software actually is

The live pipeline is:

**Geometry → Mesh → Physics → Aero → Streamlit screen**

| Stage | What it really does | Status |
|---|---|---|
| Geometry | NACA 4-digit, simple wing/cylinder, limited SVG/DXF, STL/OBJ | Partial |
| Mesh | 2D panels, 3D surface triangles, 1D boundary-layer stations, a 2D picture grid | Panel mesh only |
| 2D physics | Vortex panels + boundary layer + wake | Live |
| 3D physics | Surface panels, no boundary layer | Inviscid only |
| Aero | Turns solver output into CL, CD, CM, newtons | Live |
| UI | Streamlit workbench | Lab tool, not a full workspace |
| API / DB / login / Docker | Not started | Missing |

The Cartesian grid in Module 2 is for pictures. It is **not** a CFD volume mesh. The code itself says this in `math_skeleton.py`.

---

## 3. What each engine calculates

### Geometry (`src/geo_module/`)

It makes or reads simple shapes. It does **not** repair broken CAD. STEP and IGES are not supported. Imported 3D files must already be watertight.

This is enough for panel analysis. It is not enough for industrial CFD prep.

### Mesh (`src/math_module/`)

It builds the panel data the current solver needs: nodes, lengths, normals, areas, and 2D boundary-layer stations.

It does **not** build volume cells, prism layers, or y+ inflation.

### 2D solver (`solver_2d.py`, `boundary_layer_1d.py`, `wake_1d.py`)

This is the strongest physics in the repo.

It solves 2D incompressible panel flow, then marches a 1D boundary layer, then couples them with wall transpiration. A wake source sheet carries the displacement flux. The linear system is a dense panel matrix, not a CFD residual.

It can do attached cruise sections reasonably well. It cannot reliably do stall.

### 3D solver (`solver_3d.py`)

This is a real 3D **panel** method: sources and doublets on triangles, with a wake sheet on open wings.

It is **not** 3D CFD. There is no volume field, no 3D boundary layer, and no viscous drag. `_solve_3d` always sets the boundary-layer result to `None`. For 3D meshes, Module 2 also sets `ibl_1d` to `None`.

A 3D panel method cannot be stretched into Navier–Stokes CFD. The unknowns are different. Keep it as a fast 3D preview. Build CFD as a separate engine.

### Forces, field, and aero

- 2D drag = pressure drag + skin friction
- 3D drag = pressure drag only; friction is `NaN`
- 2D field plots come from panel superposition on the sample grid
- 3D shows surface pressure, not a volume velocity field
- Aero only reduces an already solved case. It does not solve the flow again

---

## 4. Accuracy: what was actually measured

The only serious experimental check is NACA 0012 in `src/physics_module/NACA0012_VALIDATION.md`.

On that one section, one mesh (120 panels):

- Lift through 6° is about **3% to 6% high** versus Ladson
- Lift slope is **0.1112 /deg** versus McCroskey **0.1075 /deg**
- Drag versus Abbott is about **1%** at 0° and **5.7%** at 6.01°, where drag is marked as supported
- At 18° the tunnel is stalled (CL about **1.19**) and the solver still gives about **2.09**
- There is **no stall model**
- Pressure drag is **not** grid-converged
- The README 85–95% target was **not** what this comparison measured

Passing software tests does **not** prove aerodynamic accuracy. The NACA test mainly checks that the report file did not change, and it uses wide stop-limits such as 25% lift error.

Still missing:

- grid convergence / GCI
- more airfoils
- 3D experimental checks
- comparison with XFOIL or a RANS code
- uncertainty numbers

---

## 5. Gap to a serious 3D CFD platform

| Need | Today |
|---|---|
| Navier–Stokes equations | Missing |
| Finite volume method | Missing |
| Volume mesh, prisms, inflation | Missing |
| RANS, k-epsilon, SST | Missing |
| 2D laminar/turbulent boundary layer | Partial, 1D integral model |
| 3D separation and stall | Missing |
| Full aircraft | Missing |
| 3D viscous forces | Missing |
| 3D volume pressure/velocity fields | Missing |
| Residual monitoring of a CFD solve | Missing |

Partial items above are low-order stand-ins. They are useful. They are not CFD.

---

## 6. Can the current architecture grow?

**Yes, if a new solver-independent layer is added now.**  
**No, if every future solver must use `MeshOutput` and `PhysicsOutput`.**

Those two contracts are built for panels:

- `MeshOutput` holds panel metrics, not volume cells
- `PhysicsOutput` holds panel strengths (`gamma`, `mu`, `sigma`), not CFD fields

What can be reused:

- geometry ingest
- typed contracts and copy-on-handoff
- aero reporting ideas
- pipeline case IDs
- Streamlit as an internal lab

What will become expensive if left as-is:

- one mesh type for every solver
- one physics result type for every solver
- `run_pipeline_case` hard-wired to `PhysicsEngine`
- solves running inside Streamlit, with no job queue
- results stored only as contract `.npz` dumps

Decisions to make now:

1. A `SimulationCase` that names geometry, fluid, boundary conditions, and solver family
2. A volume mesh type, separate from panel `MeshOutput`
3. A flow-result type that can hold either panel loads or CFD fields
4. A job lifecycle: queued, running, residual, failed, done
5. Solver version + mesh hash + input hash, so a result can be repeated

The 2D solver **can** stay while 3D CFD is added. The two engines should share geometry, cases, reports, and the workspace. They should not be forced through the same panel contracts.

---

## 7. Build our own CFD, or integrate an existing solver?

### Option A — write our own CFD solver

Good later, if the product needs full control.

Hard now. It needs volume meshing, finite volume, turbulence models, linear solvers, and years of checking. The current repo shows panel and boundary-layer skill. It does not yet show volume-CFD skill.

### Option B — integrate OpenFOAM or SU2

This is the faster way to get real 3D fields, residuals, and RANS.

Work required: mesh generation, case files, running the solver as a separate process, reading forces and fields, and showing them in the UI.

Licensing matters. OpenFOAM is GPL-3. SU2 is LGPL and is often easier to wrap in a hosted product. Get licensing advice before shipping either one.

### Recommended path: hybrid

- Keep FlightTreat’s 2D solver for fast section design
- Add an external 3D CFD solver for wings, bodies, separation, and field plots
- Share the workspace
- Do not rewrite the 2D solver just to look like CFD

---

## 8. ANSYS-like workflow: what exists

The current UI is a developer workbench. It is not yet an engineering workspace.

| Step | Today |
|---|---|
| Create a project | Missing |
| Import geometry | Partial |
| Inspect and repair geometry | Inspect only; repair is refused |
| Fluid properties | Partial: density, speed, Re, Mach |
| Simulation setup | Partial: angle, regime, panel options |
| Mesh and inspect | Partial: panel controls |
| Boundary conditions | Missing as CFD BCs |
| Choose a solver | Missing: one in-house panel engine |
| Run the job | In-process, no queue |
| Watch residuals | Only the 2D coupling residual |
| Post-process | Partial plots |
| Pressure / velocity views | 2D partial; 3D surface only |
| Forces and moments | Partial |
| Compare designs | Missing |
| Export a report | JSON/NPZ only |

---

## 9. Tasks 5, 6, and 7

Commit messages do not say “Task 5/6/7”. Mapping is by what the commits actually changed.

### Task 5 — trailing-edge fix  
`000d15e` — keep the unresolved trailing-edge speed out of the boundary layer

This stopped a mesh clustering artifact from looking like separation. Keep it. It is numerical hygiene, not a stall model.

### Task 6 — separated flow  
`f296e76` — march separated flow as a shear layer

This lets the 2D solver describe bubbles and some separated stations instead of just failing. Keep it as a 2D diagnostic. It still does not predict stall. At 18° the lift is still far too high.

### Task 7 — wake coupling  
`770ad46` — wake-coupled viscous-inviscid interaction

This adds a wake source sheet, couples wake velocity into the 2D panel solve, and checks mass flux and Kutta. Keep it. The validation notes say the wake sheet does **not** remove the remaining lift bias.

**Should more 2D work continue?** Yes, but only for reliability: grid study, more airfoils, and clear “unsupported” labels.  
**Should stall tuning continue as the main job?** No.  
**Should CFD start in parallel?** Yes.

---

## 10. Simple roadmap

No short timeline is promised. Stages 3 to 5 are a multi-year program even with an existing CFD solver.

1. **Make 2D reliable.** Grid study, more airfoils, stall marked unsupported.
2. **Keep 3D panels as a fast preview.** Label them inviscid. Do not call them CFD.
3. **Build CFD plumbing.** Volume mesh, jobs, residuals, field results, solver-independent cases.
4. **Run first 3D incompressible CFD** through an external solver. Check CL, CD, Cp on one published case.
5. **Add turbulence and mesh independence.** Report y+ and grid sensitivity.
6. **Validation and repeatability.** Store solver version, mesh, and inputs with every result.
7. **Build the real workspace.** Projects, setup, monitor, compare, export.

AI and billing come after the solvers and validation are trustworthy.

---

## 11. Stop / Continue / Postpone

**Stop**

- Tuning the 2D solver to chase stall
- Calling 3D panels or the Cartesian grid “CFD”
- Using 85–95% as if it were a measured result

**Continue**

- Honest 2D validation
- The trailing-edge, bubble, and wake work already done
- Contract checks and copy-on-handoff
- Streamlit as an internal lab

**Start now**

- Solver-independent case, mesh, result, and job contracts
- A first external 3D CFD integration
- A volume-mesh path

**Postpone**

- AI module
- Login, billing, polished SaaS
- Full CAD kernel
- Writing an in-house RANS / Navier–Stokes solver

---

## 12. Answers to the strategic questions

### 1. Are we on a sensible path toward the long-term vision?

For a fast low-order aero product, yes.  
For ANSYS-class CFD, not yet. The recent 2D work is real engineering. It is also limited.

### 2. Is the 2D solver a useful foundation or a dead end?

It is a useful foundation for section analysis and for product speed.  
It is a dead end only if it is treated as the future 3D CFD kernel.

### 3. Can the current 3D solver become high-fidelity CFD?

No. It is inviscid surface panel flow. Keep it as a preview. Build CFD separately.

### 4. Should we keep improving 2D before starting CFD?

Finish the 2D reliability work. Do not wait for stall accuracy. Start CFD infrastructure in parallel.

### 5. Own 3D CFD solver, or integrate OpenFOAM first?

Integrate first. Use a hybrid: in-house 2D panels plus an external 3D CFD solver. Also evaluate SU2, because licensing matters. Do not write an in-house Navier–Stokes solver as the first CFD step.

### 6. What architecture decisions should we make now?

Separate panel mesh from volume mesh.  
Separate panel results from field results.  
Add solver family, jobs, residuals, and repeatability hashes.  
Stop locking the whole platform to `MeshOutput` → `PhysicsOutput`.

### 7. What should we stop, continue, or postpone?

Stop stall chasing and “this is CFD” language for panel results.  
Continue honest 2D validation.  
Postpone AI, billing, and an in-house RANS code.

### 8. What is the most direct realistic path?

1. Reliable 2D low-order product  
2. Clear 3D inviscid preview  
3. CFD infrastructure  
4. Integrated external 3D CFD  
5. Validation  
6. A real engineering workspace  

---

## 13. Final verdict

FlightTreat can grow into the long-term vision.

The growth path is:

- keep the 2D solver as a fast product
- keep 3D panels as a preview
- add a solver-independent architecture
- bring in a separate 3D CFD engine
- validate that engine before selling high-fidelity claims

More work on 2D stall will not get there.

### What is implemented, partial, missing

| Item | Class |
|---|---|
| 2D panel + boundary layer + wake | Implemented |
| 3D inviscid panels | Implemented |
| NACA 0012 experimental check | Implemented, one section, one mesh |
| 3D viscous coupling | Missing |
| Volume CFD / RANS / finite volume | Missing |
| SaaS workspace | Missing |
| 2D solver | Extend as a low-order product |
| 3D panel solver | Keep as preview; do not turn it into CFD |
| 3D CFD | Separate engine |
| Still needed | Grid study, more shapes, 3D benchmarks, CFD comparison |

---

## Source notes

This audit used the code, tests, and validation file, not module names.

Main evidence:

- `src/physics_module/solver_2d.py`
- `src/physics_module/solver_3d.py`
- `src/physics_module/physics_engine.py`
- `src/physics_module/boundary_layer_1d.py`
- `src/physics_module/wake_1d.py`
- `src/math_module/mesh_engine.py`
- `src/math_module/math_skeleton.py`
- `src/shared/pipeline_runner.py`
- `src/physics_module/NACA0012_VALIDATION.md`
- `tests/test_naca0012_accuracy.py`
- git commits `000d15e`, `f296e76`, `770ad46`

The older `CFD_SaaS_Audit_Report.md` from October 2026 is out of date. It was written before the trailing-edge, separated-flow, and wake-coupling work.
