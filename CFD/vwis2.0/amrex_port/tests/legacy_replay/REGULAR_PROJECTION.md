# Pressure projection on the fixed IBM mask

Run `regular_projection.py` beside the other legacy replay utilities, with NumPy
available. The script writes a fresh report directory. A manufactured test can
run without a PETSc build.

```sh
python3 -B regular_projection.py --work "$job/mms"
```

To add native stage checks, use `build.py --channel-stage-trace` and run
`ibm_replay.py` with the resulting executable, `--seed uniform` and
`--step-tol 1e-14`. Pass its successful work directory as `--pair`.

```sh
python3 -B regular_projection.py --pair "$job/pair" --work "$job/regular"
```

Inspect `regular/projection.json`. The two success states are `MANUFACTURED_ONLY`
and `MATCHED_NATIVE_STAGES`. The latter compares the old solver's own inputs
and outputs over four advances. It does not establish agreement between the
old and AMReX momentum predictors, interpolants, pressure time levels or forces.

## Scope and conventions

The pressure unknowns live on cells with `nvert < 0.1` in the old solver.
On this fixture the 5,792 cells tagged 0 are active. The 144 forced cells
and 208 solid cells stay outside the Poisson graph. The graph has one
connected component, an unobstructed inlet and outlet, slip walls and
matching mask values across the periodic seam. The check rejects other
topologies. Arrays use native `(K,J,I)` order, with K downstream, J normal to
the slip walls and I periodic. The PETSc vectors have one padded layer.
The last physical I face supplies the wrap flux as in
`PoissonSolver::PoissonRHS2_hypre`. Each raw low ghost discrepancy remains
visible in `span_ghost_difference`.

The diagnostic starts from the clipped predictor. Outlet boundary 4 first
adds `(Qin - Qout) A / sum(Aout)` to every outlet face, following
`BcsUtility::FormBcs(ti,1)`. Volume flux is integrated and positive along
increasing indices. For an internal face between a regular and a forced
cell, the outward sign `s` is +1 for a regular left cell and -1 for a
regular right cell. With `-imm 1` and `-imm 2`, `PoissonSolver::VolumeFlux`
zeroes interface fluxes
whose magnitude is at most `1e-10`. On the remaining interface, let
`F = sum(s q)`. The regular-domain balance is `Qout - Qin + F`.

* With `-imm 1` the selected faces receive `-s A F / sum(Aselected)`.
  When the selected area vanishes, the correction is zero.
* With `-imm 2` the original `AddIBMFluxtoOutlet` adds `+F` in total to the
  outlet. With the sign above that leaves a net `2F` for this geometry.
  The manufactured check exercises both signs of F and requires the
  incompatible RHS to be rejected. The separate `balanced_outlet` experiment
  subtracts F as a separate conservation check.
* With `-imm 3` the native initializer multiplies the flux by zero when
  either cell is forced. This includes forced/forced and forced/solid
  pairs. Interpolation still sets the forced Cartesian velocities. At
  projection, the other overload of `VolumeFlux` counts every
  regular/forced interface and sets either orientation to zero. The
  pressure correction acts on regular/regular pairs as in the other modes.

On each regular-to-regular link the update is
`q_new = q_repaired - dt h (phi_right - phi_left)` for `h = 0.125`,
`dt = 0.005` and unit time coefficient, density and Strouhal number.
All other faces retain their repaired flux. A graph CG solve recovers the
zero-mean pressure increment and checks the maximum absolute divergence on
**all** regular cells, including cells adjacent to the forced layer.
A compatibility check precedes the removal of roundoff in the constant
mode. The test also requires failure on a disconnected graph, inconsistent
periodic flux, nonfinite input and iteration exhaustion.

## What the measurements isolate

`repair_error` compares the repair computed from `stage-predictor-clipped`
with `stage-predictor-repaired`. The pressure check then uses the saved
repaired predictor, isolating the projection from any repair difference.
`apply_native_phi_error` applies the saved increment to the saved predictor
without a linear solve. `flux_error` and `phi_error` compare the independent
solve with the native result. `pressure_update_error` checks the native
pressure update and `pressure_error` accumulates independently computed
increments from the uniform seed. Pressure comparisons remove one constant.
For `ti = 1,2,3` the trace must also match the saved physical fields. The
restart at `ti = 0` suppresses a regular output write for the first advance.

Thresholds are absolute in the units of each field. Algebraic checks use
`1e-12` for integrated flux and `1e-11` for pressure. The iterative checks
allow `1e-11` for integrated flux, `1e-8` per pressure increment and `4e-8`
after four increments. Native volume-normalized divergence must be at most
`1e-9`. The independent solver targets `1e-10` and recomputes divergence
from the final face fluxes before accepting a solve.

## Replaying the same clipped predictor through AMReX

Build the `avwis_ibm_regular_projection` and `avwis_ibm_projection` targets
with `AVWIS_BUILD_IBM` and `BUILD_TESTING` enabled. The second target covers
the original driver projection. Both paths share the preconditioned CG
solver, the face correction kernel and the final divergence audit.

```sh
ctest --test-dir "$build" -R '^avwis_ibm_(regular_)?projection$' --output-on-failure
python3 -B regular_projection.py --pair "$job/pair" --work "$job/compare" \
  --exe "$build/avwis_ibm_regular_projection" --ranks 1
```

Use `--ranks 4` with the MPI build. A temporary test stream rotates each
clipped predictor and saved corrected field into AMReX order. The expected
pressure increment is zero off the regular domain and has its regular mean
removed. `amrex.log` and the `amrex` object for each step record the
end-to-end errors, PCG iteration count, divergence, compatibility residual,
outlet change and interface correction speed. The command checks every stored
face and cell, including inactive values. Each rank reads the small fixture
independently. The stream is removed when the child test exits.

`detail::project_regular` is an internal fixed-mask diagnostic. The input has
one connected regular component, fresh tag halos and consistent copies of
shared predicted faces. The Python reference validates connectivity and
canonicalizes the periodic low ghost before the small fixture is written.
The kernel synchronizes face copies, then sums high faces by their unique
low-side cell owner and counts the inlet separately. It audits compatibility
before PCG and fixes the pressure gauge before recomputing divergence on the
actual corrected flux. The test exercises ±F on faces shared by boxes, exact
threshold clipping, two block sizes, a zero-area case and failure before
output replacement. The standalone projection probe uses `-imm 1` for its
native comparison. [The full CN audit](LEGACY_IMM.md) covers all three
modes and an incompatible `-imm 2` input with an offset cylinder. The
default driver projection still covers both regular and forced cells.

## Stationary driver experiment

Run the following in a fresh work directory. Set `port` to the absolute
source directory and `build` to the absolute build directory.

```sh
python3 -B "$port/cases/ibm/make_cylinder.py" cylinder.ucd
"$build/avwis_ibm_flow" "$port/cases/ibm/static_cylinder.in" \
  ibm.projection_scheme=legacy_regular ibm.load_scheme=legacy_faces \
  ibm.regular_start=uniform ibm.steps=1 ibm.output=seed.csv ibm.checkpoint=first
"$build/avwis_ibm_flow" "$port/cases/ibm/static_cylinder.in" \
  ibm.projection_scheme=legacy_regular ibm.load_scheme=legacy_faces \
  ibm.regular_start=uniform ibm.steps=3 ibm.output=continued.csv \
  ibm.max_grid_size=8 ibm.restart=first
```

The stationary case requires one closed surface at its reference pose and
equal Cartesian cell widths. Prescribed motion, rotors, multiple bodies,
thin sheets, wall functions, mirror remapping and increment modes are
excluded. The translating experiment below uses separate FSI startup and
wall rules. The fixed mask is checked on construction
and on restart. Every regular cell must reach the complete outlet through
regular faces, and the periodic masks must match. The two regular startup
settings have different checkpoint signatures. Omit `ibm.regular_start`
with the default `ibm.projection_scheme=fluid`.

For `uniform`, step 0 starts with the inlet velocity and integrated flux
even inside solid cells. Interpolation sets the forced velocities and faces
once, then the cell recovery clears solid velocity and recovers regular
velocity from flux. Pressure remains zero. No projection has happened, so
step 0 can have a large regular-cell divergence. The `projected` setting
adds a projection to this same interpolated seed and takes its pressure
increment as the initial pressure. Subsequent steps leave forced velocities
and nonregular face histories unchanged except for the IBM flux repair.
The momentum predictor subtracts the accepted pressure gradient on regular
pairs. The new pressure is the previous pressure plus the regular increment.
The outlet pressure halo reflects a zero normal gradient. The default explicit
advection and viscosity predictor differs from the native implicit
Crank–Nicolson iteration. Matching the isolated projection with a shared
predictor does not imply identical downstream flow or force histories.

Only the regular mode appends these columns to its grid-face load CSV.

| Column | Meaning |
| --- | --- |
| `regular_projected` | One when a pressure projection ran, including a zero-iteration solve |
| `regular_rejected_stencils` | Initial first-triangle rejections, zero when no interpolation runs |
| `regular_raw_flux` | Signed IBM flux before clipping |
| `regular_selected_area` | Interface area passing the strict flux cutoff in modes 1 and 2, full interface area in mode 3 |
| `regular_corrected_flux` | Signed IBM flux after repair, or the input value at unprojected startup |
| `regular_outlet_change` | Integrated outlet correction |
| `regular_net` | Net outward flux over regular cells before PCG or at unprojected startup |

The standard `divergence` column covers regular cells only in this mode.
`wall_flux_error` still measures the largest absolute integrated flux on
solid interfaces. It can be nonzero because the initialization updates faces
between forced and solid cells. These faces are outside the pressure domain.
The `avwis_ibm_regular_flow` test checks the CSV, both startup options,
changed block sizes, restart at steps 0 and 1, incompatible configurations
and rollback after a failed projection.

## Translating cylinder with a fixed mask

Use a fresh work directory. The case below starts at rest and translates
along x. It uses the native grid-face loads and the original per-axis force
normalization. The surface, time step, inlet and viscosity come from the
stationary input. The FSI options replace its stationary body model.

```sh
python3 -B "$port/cases/ibm/make_cylinder.py" cylinder.ucd
"$build/avwis_ibm_flow" "$port/cases/ibm/static_cylinder.in" \
  ibm.steps=4 ibm.output=moving.csv ibm.fsi=1 "ibm.dgf=1 0 0" \
  ibm.red_vel=2 ibm.damp=0.1 ibm.mu_s=0.01 ibm.legacy_force_scaling=1 \
  ibm.str=24 ibm.str_tol=1e-9 ibm.aitken=1 ibm.relaxation=0.7 \
  ibm.projection_scheme=legacy_regular ibm.momentum_scheme=legacy_cn \
  ibm.load_scheme=legacy_faces ibm.regular_translation=moving_wall
```

Both translation modes require zero initial displacement and speed, uniform
startup, one closed body, and the same 0/1/3 tags at every accepted and
trial pose. A change to any cell tag fails the trial. The permitted
displacement depends on the surface and the grid. Prescribed translation,
rotation, projected startup and explicit momentum are excluded. The
translation mode is required explicitly and is part of the checkpoint
signature.

For the native `-fsi 1` seed, interpolation reads the independent uniform
field, including forced and solid donors. Recovery retains the solid
velocity. At step 0 pressure is zero and the flow has yet to be projected.
Both modes carry the accepted pressure and reflected inlet history into
the Crank–Nicolson momentum iteration.

* `moving_wall` evaluates wall interpolation for every trial at its new
  displacement and speed. It samples the last accepted velocity, sets the
  solid speed to the trial wall speed, and refreshes faces touching forced
  cells. Each trial uses the same accepted right-hand side. The CSV field
  `regular_native_replay` is zero.
* `native_replay` is a weak-coupling diagnostic restricted to `ibm.str=1`.
  The native driver repeats the search without reapplying wall
  interpolation after startup. This mode retains the initial forced and
  solid velocities. The log carries a warning and `regular_native_replay`
  is one on every row. Use `moving_wall` to measure velocity feedback.

Both modes advance the structure's two physical history levels once per
accepted step. The weak step uses the previous accepted load. Strong
coupling checks the unrelaxed structural defect for the measured trial
load against `ibm.str_tol`. The original driver leaves the translation
history stale and can exit with an above-tolerance change. Differences
from that trajectory are expected even with identical fluid loads.

### Paired audit

The CTest `avwis_ibm_regular_fsi` checks both modes, the closed-form BDF2
response, the measured defect, load changes, and restarts at the seed and
at step 2 with a new box layout. It exercises failed momentum and coupling
iterations and a changed tag. Only accepted CSV rows may survive these
failures. For per-step comparisons, supply the verified four-step native
outputs of `native_fsi.py` and a new output directory.

```sh
python3 -B "$port/tests/ibm/regular_fsi_audit.py" \
  --exe "$build/avwis_ibm_flow" --work "$paired" \
  --weak "$native_weak/fsi.json" --strong "$native_strong/fsi.json"
```

The native streamwise z axis corresponds to x here. The files
`comparison.json` (moving wall, weak and strong) and `replay.json`
(diagnostic, weak only) report signed AMReX minus native displacement,
speed and structural force. The force is the input to the structure, so
the weak entry for step n uses the load at n−1. Feed `comparison.json` to
`history_replay.py` to separate the effects of history and load replacement
at fixed recorded forces. The first weak update and the four diagnostic
weak loads must lie within half a digit of the native `%.6e` output.
The absolute force limits are `5e-8`, `5e-5`, `5e-8`, `5e-8`, respectively.
The moving-wall force history and later structural comparisons quantify
differences and do not certify matching coupled solutions.
