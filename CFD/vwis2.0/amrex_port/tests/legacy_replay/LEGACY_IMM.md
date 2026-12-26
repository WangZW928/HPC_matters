# Stationary VWiS immersion modes

`ibm.legacy_imm` selects the treatment of the IBM flux. The setting is
valid only with `ibm.projection_scheme=legacy_regular` and explicit
`ibm.load_scheme=legacy_faces`. The default is 1. The existing regular
driver and checkpoint header keep their original behavior in that mode.

Modes 2 and 3 require `ibm.momentum_scheme=legacy_cn`, uniform startup,
a stationary closed body, a fixed mask and a uniform Cartesian grid.
Set neither translation nor `regular_refresh`. The regular projection
[boundary and connectivity restrictions](REGULAR_PROJECTION.md) apply.
The tests use a cylinder with 5,792 regular, 144 forced and 208 solid
cells. The explicit predictor, projected startup, LES wall stresses,
rotation, moving boundaries and multi-body cases are outside this
comparison.

| `ibm.legacy_imm` | Startup flux on faces touching tag 1 | Pre-projection treatment |
| --- | --- | --- |
| 1 | Average normal velocity times area | Remove the net IBM flux on selected regular/forced faces |
| 2 | Same as mode 1 | Preserve selected flux and add the signed net IBM flux at the outlet |
| 3 | Zero on either side, including forced/forced and forced/solid pairs | Set both orientations of every regular/forced interface to zero |

The Cartesian interpolation of forced points is retained for all modes.
Solid/solid flux remains the original seed. Only regular/regular faces
receive a pressure correction. The reference operations are
`ImmersedBoundary::IBMInterpolationAdvanced` and both overloads of
`PoissonSolver::VolumeFlux`, followed by `PoissonSolver::Projection`.
The additional immersed-face loop in `BcsUtility::FormBcs` is commented
out in the original.

The signs matter for mode 2. Count flux F as positive out of regular
cells. After the ordinary outlet balance, the native
`AddIBMFluxtoOutlet` adds +F to the outlet. The resulting compatibility
gap is 2F. The centered fixture has F near roundoff. A streamwise offset
of 0.002 triggers the existing incompatible-RHS rejection. The test
requires the CSV to end at the seed and the failed checkpoint to be
absent. Manufacturing both signs of F in the projection test prevents
a sign change from being hidden by the symmetric fixture.

## Run the application and restart tests

Use a compute allocation. Set `port` and `build` to the absolute AMReX
port source and build directories. Configure double-precision 3D AMReX
with IBM and testing enabled. Set `AVWIS_RUN_ROOT` outside the source
tree. The Python tests need NumPy.

```bash
set -euo pipefail
job=$(mktemp -d "${AVWIS_RUN_ROOT:?}/legacy-imm.XXXXXXXX")
fixture="$port/tests/legacy_replay"
cmake --build "$build" --parallel 4 --target avwis_ibm_flow avwis_ibm_regular_projection
ctest --test-dir "$build" -R '^avwis_ibm_(regular_projection|legacy_imm)$' --output-on-failure
cd "$job"
python3 -B "$port/cases/ibm/make_cylinder.py" cylinder.ucd
flow=("$build/avwis_ibm_flow" "$port/cases/ibm/static_cylinder.in"
      ibm.projection_scheme=legacy_regular ibm.momentum_scheme=legacy_cn
      ibm.load_scheme=legacy_faces ibm.legacy_imm=3)
"${flow[@]}" ibm.steps=2 ibm.output=early.csv ibm.checkpoint=step2
"${flow[@]}" ibm.steps=4 ibm.output=late.csv ibm.restart=step2 ibm.max_grid_size=8
```

The CLI test reads the binary FABs before and after restarts from steps
0 and 2. It checks every forced face, both periodic copies, the untouched
solid core, the tag mask and the inactive pressure. It rejects an
inconsistent mode at restart. To also test both directions of mode-1
checkpoint compatibility, set `previous` to the old executable from
the same backend and AMReX version. Use `--ranks 4` for an MPI build.

```bash
python3 -B "$port/tests/ibm/legacy_imm_audit.py" --exe "$build/avwis_ibm_flow" \
    --before "$previous" --ranks 1 --work-root "$job"
```

## Reproduce the native comparison

Keep the same shell and load the [native build environment](README.md).
Generate the unmodified compatibility executable and a second executable
with read-only stage outputs. The latter supplies the initial post-IBM
velocity, first pressure increment and fluxes at the three projection
stages. The ordinary `*field000000_0.dat` vectors hold the pre-IBM seed.
The first ordinary output after restart has index 1 and physical level 2.

```bash
python3 -B "$fixture/build.py" --build "$job/plain" --jobs 4
python3 -B "$fixture/build.py" --build "$job/staged" --channel-stage-trace --jobs 4
python3 -B "$fixture/ibm_replay.py" --work "$job/uniform" --seed uniform \
    --imp-tol 1e-11 --step-tol 1e-14
mkdir "$job/original" "$job/traces" "$job/scan"
native_case() (
    destination=$1
    program=$2
    mode=$3
    shift 3
    cp -a "$job/uniform/native" "$destination"
    cd "$destination"
    sed -i "s/^-imm 1$/-imm $mode/" control.dat
    for option in "$@"; do
        echo "$option" >> control.dat
    done
    sha256sum * > before.sha256
    rc=0
    "$program" >original.log 2>&1 || rc=$?
    echo "$rc" >exit_code
)
staged="$job/staged/vwis_channel_stage_trace"
for m in 1 2 3; do
    native_case "$job/original/imm$m" "$job/plain/vwis_original" "$m"
    native_case "$job/traces/imm$m" "$staged" "$m"
done
for n in 6 7 8 9 10; do
    native_case "$job/traces/err$n" "$staged" 3 "-mat_mffd_err 1e-$n"
done
native_case "$job/traces/ds" "$staged" 3 "-mat_mffd_type ds"
native_case "$job/traces/alt" "$staged" 3 "-replay_snes_step_tolerance 1e-16"
native_case "$job/traces/stricter" "$staged" 3 "-replay_snes_step_tolerance 1e-16" "-imp_tol 1e-12"
for n in 6 7 8; do
    for a in 2 4 6 8; do
        native_case "$job/scan/err${a}e$n" "$staged" 3 "-mat_mffd_err ${a}e-$n"
    done
done
python3 -B "$fixture/legacy_imm_replay.py" --pair "$job/uniform" \
    --baseline "$job/original" --traces "$job/traces" --scan "$job/scan" \
    --reference3 "$job/scan/err2e6" --exe "$build/avwis_ibm_flow" --work "$job/results"
```

Omit `--exe` for a standalone native audit. Each invocation needs a new
work directory. The paired comparison uses one process with one AMReX
box. The separate restart test exercises the parallel box layout.

## Read the evidence

Inspect `results/comparison.json`. For each mode the native runs with and
without probes must agree byte for byte on 16 PETSc files. Every input
digest and control difference is checked. Each native solve must have
positive SNES convergence reason, finite residual at most 1e-8, successful
HYPRE status, true pressure residual at most
`max(2e-10,1e-11*rhs_norm)` and divergence at most 1e-9. A zero process
exit code alone is insufficient. The report retains failed runs with
`REJECTED` status and checks the selected reference separately.

The original mode-3 run in jobs 1955193 and 1955203 exited successfully
but reported SNES reason −11 on advances 2 and 4. At advance 2 the
residual was 0.225263. Changing only PETSc's matrix-free differencing
parameter to `-mat_mffd_err 2e-6` produced four successful solves in job
1955208 with maximum residual 1.59e-11. The reference was chosen from
native convergence data before comparison with AMReX. All geometry,
physical parameters, time steps and convergence limits stayed fixed.
The `sensitivity` section records every other converged MFFD run and its
differences against this reference and the AMReX driver.

The audit independently repeats the original outlet and interface repair,
applies the recorded pressure increment, solves for a new increment and
checks all stored fluxes. It checks regular-cell velocity RMS and centered
pressure RMS against 1e-9 and 1e-7. The AMReX momentum and divergence
limits are 1e-12 and 1e-10. The final face-flux limit is 1e-11. Independent
grid-face integration bounds the field-induced difference in each load
component by 1e-9. The native six-decimal text comparison accounts for
rounding independently, as in `regular_cn_checks.py`.

The status `MATCHED_LEGACY_IMM` requires the three selected references
and every converged MFFD sensitivity comparison to pass. The corrected
flux difference at every advanced level must be finite and below 1e-11. The velocity and pressure
checks cover levels 0 through 4. Printed loads precede their fluid advance
and cover levels 0 through 3.
