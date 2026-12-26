# Static immersed-wall traction replay

The two switches in VWiS exercise different code. `-wallfunction` selects
a point velocity in `IBMInterpolationAdvanced` for `ti > 0`. The static
fixture runs that interpolation once at startup. With `-IB_wm 1`, valid
donor triangles keep their initial velocity at startup and rejected
triangles still receive zero. Each advance calls
`WallModel::CalculateVisc` after the old RHS and pressure gradient, then
adds the wall contribution at weight one in `Integrator::SolveFunction`.

The reference requires `-use_les true -les 1`. This creates the local
eddy-viscosity field read by the wall code and fixes the square of the
Smagorinsky constant to 0.01. The cylinder is stationary, smooth and
closed, with uniform inlet speed 1, spacing 0.125 and time step 0.005.
The original grid has 4 by 32 by 48 interior cells, periodic in I. The
new grid uses the rotation (x,y,z) = (K,J,-I).

## Generate and verify the reference

Use the [native build environment](README.md) on a compute allocation
with NumPy and a GNU C++17 compiler. Set `port` and `build` to absolute
source and build directories for a 3D double-precision IBM configuration
with testing enabled. Set `AVWIS_RUN_ROOT` outside the source tree.

```bash
set -euo pipefail
job=$(mktemp -d "${AVWIS_RUN_ROOT:?}/wall-stress.XXXXXXXX")
fixture="$port/tests/legacy_replay"
mkdir "$job/archive"
python3 -B "$fixture/build.py" --channel-stage-trace --jobs 4 --build "$job/staged"
python3 -B "$fixture/ibm_replay.py" --work "$job/uniform" --seed uniform \
    --imp-tol 1e-11 --step-tol 1e-14
re=100
for kind in wm power; do
    (
        case_dir="$job/archive/les-$kind-5e-12"
        cp -a "$job/uniform/native" "$case_dir"
        cd "$case_dir"
        sed -i -e 's/^-les 0$/-les 1/' -e "s/^-ren 100$/-ren $re/" control.dat
        printf '%s\n' '-use_les true' '-replay_snes_absolute_tolerance 5e-12' \
            '-IB_wm 1' >>control.dat
        if [[ $kind == power ]]; then echo '-powerlawwallmodel 1' >>control.dat; fi
        PYTHONPATH="$fixture" python3 -B - <<'PY'
from pathlib import Path
from taylor_green import read_native, write_native
cs = read_native(Path("pfield000000_0.dat"), (4,32,48)).copy()
cs.fill(.01)
write_native(Path("cs000000_0.dat"),cs)
PY
        sha256sum * >before.sha256
        rc=0
        "$job/staged/vwis_channel_stage_trace" >original.log 2>&1 || rc=$?
        echo "$rc" >exit_code
    )
done
python3 -B "$fixture/native_wall_probe.py" --archive "$job/archive" \
    --source "$port/../vwis2.0" --work "$job/wall" --jobs 4 --re "$re"
```

The absolute SNES tolerance of 5e-12 is explicit. This is a separate
diagnostic run. Earlier native runs with the default absolute tolerance
returned negative SNES reasons even when the process exited successfully.
The probe checks four SNES and HYPRE solves, verifies the nine input
checksums, builds a private instrumented copy and compares 20 field files
and 40 stage files byte for byte. The extra probe collects every donor,
gradient, stress, local velocity update and the first two residual
evaluations. The read-only source and reference directories are retained.
`observer.patch` documents the changes. The first advance uses stage
index 0. The ordinary field vector at index 0 still holds the seed.

## Run the kernel and residual checks

```bash
cmake --build "$build" --parallel 4 --target avwis_ibm_wall_stress
ctest --test-dir "$build" -R '^avwis_ibm_wall_stress$' --output-on-failure
python3 -B "$fixture/wall_stress_audit.py" --source "$port/../vwis2.0" \
    --probe "$job/wall" --exe "$build/avwis_ibm_wall_stress" \
    --ranks 1 --work "$job/results"
```

Use `--ranks 4` for the MPI build and a new results directory for each
backend. The audit compiles the original `wallmodel_0424` and
`wallmodel_s` function bodies in a temporary directory. Sixteen prescribed
profiles cover the inner and outer branches, pressure-gradient signs and
friction-velocity history. The power law ignores the previous friction
velocity. Its trace uses a zero placeholder for that unused input.

For each closure, the four-step Re=100 comparison on CPU, MPI with four
ranks and CUDA covered 576 point updates and 640 exposed faces. The
maximum component errors were 4.45e-16 for the manufactured profiles,
1.67e-16 for native point values, 5.78e-15 for local derivatives,
3.56e-15 for Cartesian gradients and 1.09e-18 for integrated traction.
All 640 faces used the viscous branch. This check supplies measured
stencils, pressure gradients, normals and LES viscosity to the kernel.
It cannot validate a complete flow solution.

Run the same commands in a fresh directory with `re=10000` to exercise
the outer profiles. Both closures used the outer branch on all 640 faces.
Maximum errors across all three backends were 4.45e-16 in the profiles,
2.85e-14 in the gradients and 4.75e-20 in the traction. The corresponding
residual reconstruction error was at most 1.09e-19.

Setting `re=1000` reproduces a negative control. For the integral model,
the second solve returned SNES reason -11 with residual 5.768e-11.
The power-law solves completed, but the paired audit rejects this
reference. None of these runs establishes convergence under the original
default SNES absolute tolerance.

## Residual history

`CalculateVisc` updates a rank-local velocity in list order. The gradient
at a face can therefore use a mix of earlier updates and untouched
velocities. The global Cartesian velocity retains the initial forcing
point values. The integrated profile carries the friction velocity to
the next physical step.

In `WallModel::Solve`, each stress component whose magnitude is below
1e-9 is replaced in place with the ordinary stress at the current SNES
candidate. A later evaluation can reuse that value, including on faces
far from the body. The audit compares the actual replacement arrays
exactly and recovers both residual fields with a maximum error of
3.47e-18. Applying the same rule afresh to each candidate changes the
second residual by up to 2.241e-9 at Re=100. `report.json` keeps those
differences separate from the residual reconstruction errors.

## Reconstruct the wall fields independently

Use the instrumented output from the same run and the same shell.
This second comparison takes the old Cartesian velocity, pressure and
mask plus the first two candidate velocities from the native program.
The friction history starts at zero and is advanced by the port. The
body mesh is generated again and checked against all original nodes
and triangles. No native normal, image donor, gradient, eddy viscosity
or wall stress is passed into the C++ implementation.

```bash
cmake --build "$build" --parallel 4 --target avwis_ibm_regular_wall_replay
python3 -B "$fixture/regular_wall_audit.py" --probe "$job/wall" \
    --work "$job/field-results" --exe "$build/avwis_ibm_regular_wall_replay" \
    --size 48 8 --ranks 1
```

The first layout uses one box. The second uses 24 boxes and crosses
the cylinder with multiple box boundaries. Use four MPI ranks for the
distributed run. On both layouts the test compares the complete
eddy viscosity, local velocity, friction velocity, two copies of every
exposed face, and the ordinary traction on every regular-cell face.
At each evaluation it checks both the recorded native wall residual
and the independent result using the current candidate only. The
history-dependent cache exists solely in the replay executable.

Two native indexing details matter. `ImmersedBoundary.C` prepends cells
during the K,J,I traversal. The port resolves strictly earlier donor
dependencies in parallel layers and uses the pre-visit velocity elsewhere.
On the two exterior I planes, the original near-body padding keeps
tag 2. Only the interior loop converts it to 1. The wall-model transverse
gradient in `Compute1_du_*` treats this padding as blocked at 1.1.
The ordinary velocity and LES gradients use 0.1 for both tags.
The Python check inspects both native padding planes, so changing this
assumption fails explicitly.

These are four advances at two particular Reynolds numbers on an
extruded cylinder. They check the operators for the recorded inputs.
They do not establish the order of accuracy of a high-Re flow or the
behavior of moving, rough, skew-grid or multi-body walls.
