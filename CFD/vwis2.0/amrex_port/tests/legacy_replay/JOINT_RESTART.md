# Importing an observed VWiS cylinder trajectory

This diagnostic transfers four accepted weak-coupling states into standard
AMReX IBM checkpoints. It requires the original inputs, solver logs, field
vectors and a verified instrumented replay. The archive by itself lacks
several state variables. The strong run is a separate history check.

The case has one closed 130-node, 256-triangle cylinder, a uniform
48 × 32 × 4 grid, periodic z, unit inflow, viscosity 0.01 and dt = 0.005.
It moves along native K (AMReX x) with `red_vel=2`, `damp=0.1`,
`mu_s=0.01` and one weak update per step. The mask stays at 5,792 regular,
144 forced and 208 solid cells. In `native_replay` mode the forced and
solid velocities remain frozen after startup. These tests cover state
transfer and the subsequent weak update. Wall-velocity feedback, changes
of cell type, rotations, multiple bodies, strong continuation and turbine
operation lie outside this test. See [the two translation modes](REGULAR_PROJECTION.md).

## Prepare the two original runs

Run these Bash blocks in one compute allocation from `amrex_port`. Use the
[native replay environment](README.md) with PETSc, HYPRE, MPI and HDF5,
Python with NumPy (tested on Python 3.9), and double-precision 3D AMReX builds.
Set `PY` to the interpreter used in the AMReX test build when the system
Python is older. The commands check for `math.prod` before building. Set
`AVWIS_RUN_ROOT` to a writable directory outside the repository and
`IBM_CPU_BUILD` to a configured serial CPU build with `AVWIS_BUILD_IBM=ON`
and `BUILD_TESTING=ON`. The checkpoint writer is an explicit CPU target.
For the optional parallel comparisons set `IBM_MPI_BUILD` and/or
`IBM_CUDA_BUILD` to the corresponding build directories. The MPI comparison
uses four ranks and the CUDA comparison uses one GPU.

```bash
set -euo pipefail
PY=${PY:-python3}
"$PY" -B -c 'from math import prod; import numpy'
port=$(pwd -P)
fixture="$port/tests/legacy_replay"
work=$(mktemp -d "${AVWIS_RUN_ROOT:?}/joint.XXXXXXXX")
cpu=$(realpath "${IBM_CPU_BUILD:?}")
cmake --build "$cpu" --parallel 4 --target avwis_ibm_joint_checkpoint avwis_ibm_flow
parallel=()
if [[ -n ${IBM_MPI_BUILD:-} ]]; then
    cmake --build "$IBM_MPI_BUILD" --parallel 4 --target avwis_ibm_flow
    parallel+=(--mpi "$IBM_MPI_BUILD/avwis_ibm_flow" --ranks 4)
fi
if [[ -n ${IBM_CUDA_BUILD:-} ]]; then
    cmake --build "$IBM_CUDA_BUILD" --parallel 4 --target avwis_ibm_flow
    parallel+=(--cuda "$IBM_CUDA_BUILD/avwis_ibm_flow")
fi
```

For existing `native_fsi.py` archives set `weak` and `strong` to their
absolute directory paths and skip this next block. To reproduce them from
scratch, prepare the [uniform seed](IBM_REPLAY.md) and run the native solver
on one rank. The strong-coupling run uses an explicit SNES absolute tolerance.

```bash
weak="$work/weak"
strong="$work/strong"
"$PY" -B "$fixture/build.py" --build "$work/native" --jobs 4
"$PY" -B "$fixture/ibm_replay.py" --work "$work/uniform" --seed uniform \
    --imp-tol 1e-11 --step-tol 1e-14
native=(--pair "$work/uniform" --legacy "$work/native/vwis_original" --imp-tol 1e-11)
"$PY" -B "$fixture/native_fsi.py" "${native[@]}" --iterations 1 --work "$weak"
"$PY" -B "$fixture/native_fsi.py" "${native[@]}" --iterations 4 --absolute 1e-11 --work "$strong"
```

Both runs must print `NATIVE_SOLVES_VERIFIED`. Keep the complete directories,
including `inputs.json`, `fsi.json`, `original.log`, the original mesh,
control files, PETSc vectors and printed force and moment tables.

## Audit and observe

```bash
pair=(--weak "$weak" --strong "$strong")
"$PY" -B "$fixture/joint_state_audit.py" "${pair[@]}" --work "$work/archive-only"
audit="$work/import"
"$PY" -B "$fixture/joint_state_audit.py" "${pair[@]}" --source "$port/../vwis2.0" \
    --jobs 4 --work "$audit"
"$PY" -B "$fixture/joint_state_audit.py" "${pair[@]}" --observed "$audit/probe" \
    --work "$work/recheck"
```

The archive-only run succeeds when it documents `BLOCKED_MISSING_STATE` in
`archive/archive.json`. The weak trajectory has no `DATA_FSI` files. The
strong run writes four files from a different sequence of solves. Its
`S_real` values differ from the preceding accepted `S_new` and cannot fill
the gap. The native `%.6e` log also lacks full precision and the last
load needed to advance again.

The second command stages read-only observers in a private source copy.
Review `probe/observer.patch`, `probe/observer.json` and the build
compatibility records. It runs the four original advances and a replay
with only `-totalsteps` extended from 3 to 4. The latter samples the load
at the end of advance 4 before starting advance 5. Every inner SNES and
HYPRE solve, including the extension, must pass the native checks.
The third command reuses the probes without rebuilding the solver.

For each replay all 16 original PETSc files must match byte for byte,
including the four input vectors. The two observed runs must have identical
supplemental seed and first-step vectors and identical shared prefixes of
the structure and load records. The printed force and moment histories
are checked separately. In `Momt_Coeff_SI00_0.dat` the first row's fifth
column is the unused `M_x_old` copied before its first assignment. Only
that token may differ. Each `probe/{four,five}/verified.json` preserves
both values. The first strict comparison exposed this issue in job
1955081. The verified replay in 1955096 recorded `1.018207e-315` and
`0.000000e+00` for that token. Neither supplies a checkpoint moment.

| Physical level | Source of fields | Source of the load at that level |
| --- | --- | --- |
| Before IBM | Native index 000000 contains the input seed | No structural load imported |
| n = 0 after IBM | `joint-*-0.dat` | Probe at `ti=0` |
| n = 1 | `joint-*-1.dat` because normal restart output skips `ti=0` | Probe at `ti=1` |
| n = 2, 3 | Native indices 000001, 000002 | Probe at `ti=2,3` |
| n = 4 | Native index 000003 | Extension probe at `ti=4` |

`observed/states.json` records the unshifted `native_memory` separately
from `accepted_history`. The latter pairs measured `S_new[n]` and
`S_new[n-1]` at physical times n dt and (n−1) dt. The discrepancy of
`S_real[n]` from `S_new[n-1]` reaches 0.00544 in the weak example.
All inactive translation and rotation channels are checked at rest.
The source observer writes 17 significant digits. The intermediate
`OBSERVED_NATIVE_STATES` record carries `restartable=false`. Only the
separate checkpoint verification below produces usable output.

* Positions and vectors follow `(x,y,z)=(K,J,-I)`. Native `ufield`
  gives Cartesian velocity and the inlet ghost slab. Native `vfield`
  gives integrated face fluxes. The negative I component reverses
  orientation. Native high I supplies both copies of the periodic seam.
  The unused padding discrepancy is recorded. Pressure retains its gauge.
* The physical load is sampled before component-wise normalization.
  Projected areas in AMReX are (0.625, 0.625, 0). Structural forcing uses
  `2 F_d/A_d` on active axes and preserves raw force for zero area.
  The observer verifies the native scaled values. Checkpoints store the
  raw force and area so that the driver applies scaling once.
* Native moments use the opposite sign about a fixed center. Rotate the
  components, reverse the sign and subtract `displacement × raw_force`
  to obtain the right-handed moment about the translated body. Weak
  history stores this moment at n−1 alongside the current load at n.

## Write, restart and validate

```bash
convert=(--audit "$audit" "${pair[@]}" --writer "$cpu/avwis_ibm_joint_checkpoint"
         --cpu "$cpu/avwis_ibm_flow")
"$PY" -B "$fixture/joint_restart.py" "${convert[@]}" "${parallel[@]}" \
    --work "$work/restart"
verified="$work/restart/verified"
cat "$verified/continuation.json"
```

Expect `VERIFIED_OBSERVED_WEAK_CONTINUATION`. The converter rechecks the
original inputs and probe observations, independently reconstructs every
array and history, then compares them with `observed/`. A separate
step-zero driver run provides only the first seven header lines, including
the exact mesh and option signatures. The CPU writer calls
`detail::write_checkpoint` with the observed fields, history and cleared
CN seed flag. It reads each checkpoint through `Advance::restart`,
rebuilds the cell tags and integrates the loads. Python also reads the
binary FABs and `history-v2` records independently. The entire verified
directory, including `step-1` through `step-4`, is published by rename
after all requested runs pass. Failures leave no published checkpoint.

CPU checks 1→2, 2→3, 2→4 and 3→4. Optional MPI and CUDA runs check 2→3
and 2→4. Maximum grid sizes are 16, 8 and 12 respectively. The ordinary
application can also continue the verified second step directly.

```bash
"$cpu/avwis_ibm_flow" "$port/cases/ibm/static_cylinder.in" \
    ibm.surface="$verified/cylinder.ucd" ibm.restart="$verified/step-2" \
    ibm.output="$work/manual.csv" ibm.steps=4 ibm.fsi=1 "ibm.dgf=1 0 0" \
    ibm.red_vel=2 ibm.damp=0.1 ibm.mu_s=0.01 ibm.str=1 ibm.str_tol=1e-9 \
    ibm.relaxation=0.7 ibm.aitken=1 ibm.legacy_force_scaling=1 \
    ibm.projection_scheme=legacy_regular ibm.momentum_scheme=legacy_cn \
    ibm.load_scheme=legacy_faces ibm.regular_translation=native_replay
```

Every conversion also rejects four altered in-memory inputs before writing.
They omit the prior moment, shift the prior state to the current level,
flip one axis or remove the inlet. For an end-to-end failure check, change
the axis in a private copy while retaining read-only access to the probe
files.

```bash
mkdir "$work/bad"
ln -s "$audit/probe" "$work/bad/probe"
cp -R "$audit/observed" "$work/bad/observed"
"$PY" -B - "$work/bad/observed/states.json" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
data = json.loads(p.read_text())
data["native_axes_to_amrex"][2] = "I"
p.write_text(json.dumps(data))
PY
if "$PY" -B "$fixture/joint_restart.py" "${pair[@]}" --audit "$work/bad" \
    --writer "$cpu/avwis_ibm_joint_checkpoint" --cpu "$cpu/avwis_ibm_flow" \
    --work "$work/rejected" > "$work/rejection.log" 2>&1
then
    echo "Unexpectedly accepted an inverted axis" >&2
    exit 1
fi
grep -F "wrong observed model" "$work/rejection.log"
test ! -e "$work/rejected/verified"
```

## Precision and interpretation

* Field and history readback requires exact binary64 values. The mask
  reconstructed from geometry must match every observed cell. The maximum
  force and moment component errors must each stay within 1e-10.
* At every continuation step the two BDF2 defects for
  `x' = v` and `v' = 0.01 F_scaled - 0.4 v - 4 x` must be below 2e-11,
  using the preceding accepted load. Divergence and momentum residual
  limits are 1e-10 and 1e-12. Tag changes are forbidden.
* Each endpoint is compared with its native physical level. The limits
  from `regular_cn_checks.py` are 1e-9 for RMS velocity vector error and
  1e-7 for RMS pressure error after subtracting the mean difference over
  regular cells. The integrated force component limit is 1e-9.
  Raw pressure offset, inlet and face errors are also reported.
  Cross-backend CSV checks reuse `regular_translation_restart.py`,
  including 2e-12 for structure and 1e-8 for loads.

The import checks in jobs 1955135 and 1955158 passed exact readback for all four steps. Maximum
force and moment reconstruction errors stayed below 1.76e-15 and
1.56e-15. For 2→4 on serial CPU, four MPI ranks and one A100, the velocity
RMS, centered pressure RMS and force errors were at most 7.17e-12,
1.13e-9 and 6.41e-10. The displacement and velocity differences
(AMReX minus native) were +8.46453e-5 and +7.85846e-3. AMReX advances
the two physical history levels on acceptance while this native run
leaves them stale. The signed differences quantify this change with the frozen forced
layer. Moving-wall feedback requires a separate test.

## Restart with wall velocity feedback

[The three translation controls](../../../_Docs/verification/受力圆柱原版时序.md) separate
the original time loop from the history update and the wall refresh.
Use `moving_fsi_reference.py --writer` with the observed `wall` control
to resume at step 2 with wall feedback. The original files alone do
not contain both required structure states.
