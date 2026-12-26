# Replaying the original IBM cylinder and structure kernels

Run from `amrex_port` inside a compute allocation. Keep the output root outside
the source tree. Set `AVWIS_RUN_ROOT` to a writable directory and `IBM_FLOW`
to the absolute path of the double-precision AMReX application. The original
program needs the MPI, PETSc, HYPRE and HDF5 environment described in
[the legacy replay guide](README.md). Python needs NumPy for the cylinder test.

```bash
set -e
fixture=tests/legacy_replay
work=$(mktemp -d "${AVWIS_RUN_ROOT:?}/ibm-replay.XXXXXXXX")
python3 -B "$fixture/build.py" --build "$work/native" --jobs 4
python3 -B "$fixture/ibm_replay.py" --work "$work/uniform" --seed uniform \
    --legacy "$work/native/vwis_original" --amrex "${IBM_FLOW:?}" \
    --imp-tol 1e-11 --step-tol 1e-14
python3 -B "$fixture/structure_replay.py" --source .. \
    --work "$work/structure" --cxx "${CXX:-g++}"
```

## Matching the input

Both runs use the same cylinder surface, 130 nodes and 256 triangles, with a
unit inlet speed, kinematic viscosity 0.01, spacing 0.125 and time step 0.005.
The map from AMReX to VWiS is `(x,y,z) -> (-z,y,x)`. It preserves handedness.
The grid and all vectors follow this map. A native I-face corresponds to a
reversed Z-face with the opposite signed flux. `inputs.json` records the mesh
and input digests. The replay uses one MPI process and one AMReX grid box.

| Quantity | Original VWiS | AMReX |
| --- | --- | --- |
| Physical grid | 4 × 32 × 48 | 48 × 32 × 4 |
| Inlet and outlet | K faces, boundary codes 5 and 4 | Low and high X faces |
| Span | Periodic I, code 7 | Periodic Z |
| Transverse boundaries | J slip walls, code 10 | Y slip walls |
| Moment center | Both `-x_c` and `-x_r` set to −0.25 | Z coordinate 0.25 |
| Body | `-imm 1 -body 1 -fsi 0 -rfsi 0 -str 1` | Fixed `static_cylinder.in` |
| Pressure unknowns | Regular cells with `Nvert < 0.1` | All cells except tag 3 |

The `uniform` run shares the initial velocity before either implementation
applies IBM. The original solver applies IBM interpolation before extracting
load zero. AMReX also projects its face fluxes at step zero.

The `projected` run starts with an AMReX checkpoint at step zero. It transfers
the cell velocity, pressure, tags and all three integrated face fluxes to a
PETSc restart and requires an exact round trip for each quantity. AMReX then
continues from that checkpoint. VWiS still performs its own search and
interpolation before the first force evaluation. This experiment controls
the restart data and leaves the original initialization algorithm intact.

A third mode, `--seed projected-velocity`, transfers the same velocity,
fluxes and tags and sets the native pressure to zero. The initial pressure
impulse in the AMReX projection is then absent from the native pressure
gradient. Use a new work directory for each mode. Both projected modes can
fail native SNES convergence even with exact restart round trips. Keep each
failed report separate from successful reference runs.

## Sampling and interpreting the data

VWiS calls `StructSolver::Solve` before the fluid update. Its force record
`ti=n` pairs with the AMReX output at step `n` for n from 0 to 3. A native
field with suffix `ti=n-1` follows the fluid update and pairs with step `n`.
The restart guard in `UData::WriteData` suppresses the first field write.
Steps 2, 3 and 4 have both field outputs.

The native force file stores `2 F[d] / A[d]` on axes where the absolute
projected area exceeds 1e-6, and the original component otherwise. The area
is the mean of the positive and negative grid-face sums between forced and
regular cells in the current mask. The script recovers integrated forces
before comparing with AMReX. Moments already have the integrated scale.
VWiS uses the negative of the Cartesian cross product on every face, as in
`FSI.C` lines 1485–1487 and 1585–1587. `native_raw_moment` preserves that sign
after rotation into AMReX axes. The native `moment` in the report is its
negative. The reported moment difference therefore compares two values of
`r × dF` about the same center.
The native force file prints six digits after the decimal in scientific
notation.

`audit.json` records AMReX minus native vector differences and field norms
over common regular cells. Each pressure field has its own mean removed.
VWiS accumulates pressure corrections on regular cells, while the AMReX
application projects a newly predicted flux and includes forced cells.
The native threshold is hard-coded in `PoissonSolver.C`, including a
separate 0.1 test in row assembly. Its option reader provides no
`-poisson_threshold` switch. The load quadratures also differ.

`DIAGNOSTIC_ONLY` indicates successful data collection. It carries no
equivalence assertion. A failed native convergence check produces
`INVALID_NATIVE_REFERENCE` and a nonzero exit. Preserve the log and
`failure.json`. Re-read a completed pair with `--analyze --work DIR`.
To reproduce the initial SNES sensitivity test use `--step-tol 1e-13`.
The original `-imp_tol` sets both nonlinear and linear relative tolerances.
`--mffd-err` sets PETSc's finite-difference multiplier if provided.

## Grid-face force audit

Build the test target `avwis_ibm_legacy_face_loads` in an AMReX build with
IBM and testing enabled. Set `FACE_PROBE` to the absolute path of that binary.
Only completed cylinder pairs whose native SNES and HYPRE checks succeeded
are eligible. The fixture reads native velocity, pressure and mask fields at
steps 2 and 3 and pairs them with the original force records at those steps.

```bash
"${FACE_PROBE:?}"
python3 -B "$fixture/face_load_audit.py" --pair "$work/uniform" \
    --exe "$FACE_PROBE" --work "$work/face"
```

The first command evaluates manufactured fields. Two isolated faces have
known pressure donors, one-sided shear, prescribed owner IDs and nonzero
moments. A closed extrusion tests cancellation of constant shear and net
force from a linear pressure field. The second command tests whether the
AMReX Cartesian specialization of the old grid-face quadrature reproduces
VWiS text output on identical input fields. Use `--ranks 4` with an MPI
binary to repeat the comparison across ranks.

The quadrature selects the faces between forced and regular cells. For
each axis it takes a central velocity difference between two available
nonsolid neighbors inside the physical domain, a one-sided difference if
only one is available and zero if neither is available. The original
velocity derivatives stop at the span endpoints even for a periodic grid.
With the normal directed from the forced cell toward the regular cell,
the face load uses pressure from the regular neighbor and Newtonian stress
at the forced cell. The Cartesian pressure and viscous moments use
`r × dF`. The stored native moments use the opposite sign. The original
file supplies only the sum of the two moments.

For each native component printed as `m × 10^e`, define `q = 0.5 × 10^(e−6)`
for a nonzero value and `q = 0` for printed zero. This is the half width of
the last decimal place of the original `%le` field. Let `s = A/2` for
projected area above 1e-6, otherwise `s = 1`.

| Quantity | Absolute allowance for native text rounding |
| --- | --- |
| Projected area | Exact match to face counts on this binary-fraction grid |
| Total integrated force | `s × q(total coefficient)` |
| Integrated pressure force | `s × q(pressure coefficient)` |
| Integrated viscous force | Sum of the two force allowances |
| Native total moment | `q(moment)` |

For forces and moments the test also allows
`64 × double epsilon × number of exposed faces × max(1, abs(reference))`
for reordering of the floating-point sums across CPU, GPU and MPI ranks.
The audit records both contributions and the observed difference separately
for each component. `MATCHED_NATIVE_TEXT` applies only to the grid-face
integral on this saved field. The production application's default surface
quadrature integrates over triangles. Validating that method and validating
the physical IBM flow require independent convergence and benchmark evidence.

For each matched step the script also evaluates the grid-face quadrature
on the AMReX fields and requires identical masks. `difference_split` stores
the following additive comparison for total force, pressure force, viscous
force and Cartesian moment.

| Term | Calculation |
| --- | --- |
| `quadrature_on_amrex` | Triangle minus grid-face loads at fixed AMReX fields |
| `field_at_grid_faces` | AMReX minus native fields evaluated by the same grid-face rule |
| `native_replay_error` | Grid-face loads on the saved native fields minus native text |
| `total` | AMReX triangle loads minus native text |

The first three vectors must sum to the last within a double-precision
roundoff bound. This split holds the integration path fixed as indicated
and makes no claim about the physical accuracy of either solution.

## Structure replay

See the [native structure table](LEGACY_STRUCTURE.md), [time-level replay](HISTORY_REPLAY.md), [cylinder collision diagnostic](LEGACY_COLLISION.md), [rotation comparison](ROTATION_REPLAY.md), [translating cylinder](REGULAR_PROJECTION.md#translating-cylinder-with-a-fixed-mask), [independent coupling solve](REGULAR_ROOT.md) and [surface stresses](SURFACE_STATS.md) for separate checks of state, geometry and output.

The structure test extracts five original C++ methods and the original
`FSInfo` declaration into the work directory. A small host supplies scalar
types, the time step and output stubs. `adaptations.patch` records a missing
return value and initialization of inactive angular scratch entries. No
fluid or mesh solver is involved.

`trajectory.csv` compares known-load responses with explicit
`FSI::CopyLastStep` and separately records the effect of omitting that call
as in the original main loop. `threshold.csv` records the actual convergence
flag and tolerance before and after each original call. The port uses the
unrelaxed residual with the configured tolerance. `relaxation.csv` separates
the original angular update with the default internal setting from the
explicit `-str 1` branch. The replay treats native tolerance mutations and
missing history commits as observations.

## Static interpolation and Cartesian recovery

The optional AMReX test executable `avwis_ibm_regular_interpolation` uses
the static `-imm 1` convention. Build the test with `BUILD_TESTING=ON`.
Set `IBM_INTERPOLATION` to its absolute path. Use a new work directory on
each run. The reference trace and the instrumented trace need the same
serial PETSc build environment and solver controls.

```bash
set -e
fixture=tests/legacy_replay
work=$(mktemp -d "${AVWIS_RUN_ROOT:?}/ibm-interpolation.XXXXXXXX")
python3 -B "$fixture/build.py" --build "$work/native" --jobs 4 \
    --channel-stage-trace
python3 -B "$fixture/ibm_replay.py" --work "$work/reference" \
    --legacy "$work/native/vwis_channel_stage_trace" --amrex "${IBM_FLOW:?}" \
    --seed uniform --step-tol 1e-14
python3 -B "$fixture/build.py" --build "$work/probe" --jobs 4 \
    --channel-stage-trace --ibm-interpolation-trace
python3 -B "$fixture/ibm_replay.py" --work "$work/extra" \
    --legacy "$work/probe/vwis_ibm_interpolation_trace" \
    --seed uniform --step-tol 1e-14
python3 -B "$fixture/ibm_interpolation.py" --pair "$work/reference" \
    --instrumented "$work/extra" --exe "${IBM_INTERPOLATION:?}" \
    --report "$work/report.json"
```

Use `--ranks 4` with an MPI test executable. Omit `--exe` for a NumPy
replay. With only `--pair` and `--report` the script checks velocity
recovery using the original four-step trace. With `--instrumented` it
also checks that the observer leaves 44 reference files byte-identical,
then replays all 144 no-slip stencils, the first face update and the first
recovery. The AMReX probe compares each donor address and weight because
a uniform seed can conceal a wrong stencil. It also measures the default
implementation on the same initial field. The native-plane test uses the
same global coordinate map as the cylinder driver. For MPI, each rank
loads the small fixture, then operates only on its assigned grid boxes.

The original static case calls `IBMInterpolationAdvanced` once, before
the time loop. `InterceptionPoint` searches the adjacent I, J, K planes in
order. If any vertex of the first intercepted triangle is nonregular, the
fixed-wall velocity at that forcing point is zero. For this cylinder, 112
points interpolate the seed velocity and 32 fall under the zero rule.
Every face touching a forcing point receives an integrated normal flux
from the arithmetic mean of its adjacent velocities. The solid seed still
participates in this update. `Contra2Cart` then sets solid velocities to
zero, retains the forcing values and averages the two normal face fluxes
divided by face area on regular cells. Only that last recovery stage repeats
on the four corrected native flux fields.

The test uses a closed, stationary body in a Cartesian channel with periodic
span and no wall model. The AMReX compatibility functions take the supplied
mask as input. Matching these stages establishes interpolation and recovery
for the fixed mask. The momentum predictor, pressure correction, load
integration and moving-wall cases require separate checks.

### Comparing complete driver histories

Use the reference trace from above and the AMReX flow executable with the
regular-cell option enabled.

```bash
python3 -B "$fixture/regular_flow_replay.py" --pair "$work/reference" \
    --exe "${IBM_FLOW:?}" --work "$work/drivers"
```

The three runs use the same `legacy_faces` quadrature, input surface, single
box, and time step. The `fluid` case retains the default projection. Both
`uniform` and `projected` use `legacy_regular`. Only the latter projects
the initial seed. In this audit the native reference always starts from
the uniform restart. Supplying `--work` without `--exe` rereads saved output.

For state n, sample `stage-velocity-old` at n and `stage-pressure` at n−1.
Use the seed pressure at zero and the final `ufield` for the fourth advance.
Compare pressure after removing each field's mean over the 5792 regular
cells. Use the native force and moment sampled before each of the four
advances, converting force coefficients back to physical force per component
and reversing the sign of the native moment. The output `comparison.json`
retains the unprojected divergence at uniform startup, the wall interface
flux, and the final differences in all three integrated face fluxes. These
numbers measure the coupled effect of the different numerical schemes.

### Fixed-mask Crank–Nicolson predictor

The optional `ibm.momentum_scheme=legacy_cn` uses the fixed-body
`legacy_regular` projection, `legacy_faces` load quadrature and
`ibm.regular_start=uniform`. It supports identical Cartesian cell sizes
in all three directions. The default `explicit` predictor is unchanged.
The reference run uses `-second_order 1`, `-imm 1`, no wall model, a
single fixed body and no LES.

On a regular face between cells L and R, let q be integrated volume flux,
h be the common cell width, p be the accepted cell pressure and F the cell
balance of integrated advective fluxes and symmetric viscous stresses.
The corrector solves the following equation on regular pairs.

```text
R(q) = (q_old - q) / dt
     + (F_old(L) + F_old(R) + F(q,L) + F(q,R)) / (4 h)
     - h (p(R) - p(L)) = 0
```

Each F term denotes the component normal to the target face. The old RHS
uses the saved inlet ghost. The trial RHS uses an inlet reflection frozen
at the start of this step. The velocity transported across faces touching
a forcing point uses the one-sided reconstruction of `RHSSolver.C`.
The accepted iterate keeps the old flux at those faces. After the first
advance, `Integrator.C` updates and clips the outlet before global flux
repair. The `Inlet` checkpoint field stores just the old reflected inlet
slab. A startup flag preserves the first-advance outlet rule across restart.

The implementation uses Picard iteration on the same discrete residual.
`ibm.momentum_tolerance` defaults to 1e−12 in units of integrated volume
flux per time. `ibm.momentum_max_iterations` defaults to 40 residual
evaluations. `momentum_iterations` and `momentum_residual` in the CSV
record the count and the global maximum absolute residual of the accepted
predictor before outlet clipping. Both are zero for the seed. A nonfinite
residual or exhausted iteration limit fails the trial and preserves the
accepted state. The native PETSc SNES convergence log reports a different
norm. Compare actual face fluxes when checking the two solvers.

Run the independent equation replay and an additional end-to-end case
using the trace pair prepared above.

```bash
python3 -B "$fixture/regular_momentum.py" --pair "$work/reference" \
    --instrumented "$work/extra" --report "$work/momentum.json"
python3 -B "$fixture/regular_flow_replay.py" --pair "$work/reference" \
    --exe "${IBM_FLOW:?}" --work "$work/with-cn" --cn
```

The first command reads the saved old RHS, pressure gradient, nonlinear
predictor, clipped predictor and corrected physical flux for each step. It
reconstructs the old inlet history, evaluates the equation on the SNES
solution, and independently iterates from the old accepted state. The
second command adds a fourth driver case named `cn`. It reports actual
field, load and budget differences. A small momentum residual and a small
projection divergence each test just one stage.

With `--cn`, the second command also applies the four-advance cylinder
acceptance checks. Each regular-cell vector velocity RMS must be below
1e-9, the regular-cell pressure RMS after mean removal below 1e-7, and the
maximum divergence after each projection at most 1e-10. Each running time
integral of squared RMS must be smaller than the corresponding uniform
explicit result. Reconstruct total force, pressure force, viscous force
and right-handed moment from both sets of saved fields. Compare all
physical components and their running impulses against the printed
reference. Carry native text rounding and floating-point summation
separately from field-induced differences. The latter are capped at 1e-9
per component and only added where the text half-width is below this cap.
The report is `MATCHED_CN_CYLINDER` only when all checks pass. Inspect
`cn_acceptance` for the budgets. Recheck a completed `--work` directory
by omitting `--exe` and adding `--report "$work/recheck.json"`.
