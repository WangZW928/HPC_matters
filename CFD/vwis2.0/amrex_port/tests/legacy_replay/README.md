# Original VWiS periodic Taylor–Green replay

For the cylinder with IBM enabled, use the [IBM and structure replay guide](IBM_REPLAY.md).

[Build guide](../../../_Docs/04_编译与运行.md) · [Time integration](../../../_Docs/verification/原生时间推进.md) · [Bump channel results](../../../_Docs/07_算例与计算结果.md#凸起通道的压力与出口) · [LES replay](#native-les-and-sgs-traction-replay)

This fixture supplies analytic initial fields in the original PETSc restart format. The executable runs the original `main.C`, including `FlowSolver::Solve`, the PETSc SNES momentum solve, HYPRE pressure correction, projection, and native field output. The initial fields were generated for this test. No archived run was supplied.

## Run

On an allocated compute node, load real double-precision PETSc 3.15.5 with HYPRE, MPI and the HDF5 development files. The build reads PETSc flags through `pkg-config` and uses `MPICXX` if set. Set `AVWIS_SOURCE` to the absolute path of `amrex_port` and `AVWIS_RUN_ROOT` to a writable directory outside the checkout. Run the examples below from `amrex_port`, replacing any `/path/to/...` values with the corresponding inputs or build directories for that experiment.

```bash
set -e
cd "${AVWIS_SOURCE:?}"
pkg-config --modversion PETSc
replay=$(mktemp -d "${AVWIS_RUN_ROOT:?}/replay.XXXXXXXX")
python3 -B tests/legacy_replay/build.py --build "$replay/build"
python3 -B tests/legacy_replay/audit.py \
  --exe "$replay/build/vwis_original" \
  --work "$replay/audits"
```

The audit runs with one process. It retains inputs, native output, solver logs, and a canonical terminal CSV. The build stores compile commands, original source hashes, and the exact compatibility-copy diff. The complete original main loop supplies 21 advances on the periodic unit cube with viscosity 0.01, time step 0.002, and initial velocity amplitude 0.25. The fixture disables forcing, IBM, LES, and wall models.

The file with index zero contains the initial state. The legacy writer skips output on the first advance when loading a restart. Output index `i >= 1` represents the velocity after `i + 1` advances. The audit records the pressure error against both the terminal velocity time and the last-step midpoint. The pressure update convention is independent of the two analytic reference errors. Native face vectors store the upper face of each cell. The CSV rotates each normal component to the matching low face and preserves the raw pressure datum.

## Compatibility and acceptance

The driver compiles legacy sources at `-O0` because several functions fall through without returning their declared error values. The compatibility header forwards PETSc 3.4 interfaces to PETSc 3.15.5. Its observers record SNES status and form the pressure residual directly from the HYPRE-assembled matrix and vectors. Build-only copies initialize dormant wall-function, point-probe and LES handles and move the MPI-IO setter after the PETSc viewer type selection. The pressure and momentum discretizations remain in their original files.

The fixture selects original AMG coarsening type 10. The AMG preconditioner performs its configured single cycle, with its internal tolerance set to zero so that the fixed cycle produces no erroneous convergence status. The outer GMRES tolerance remains (10^{-11}). If GMRES returns success above the independently recomputed threshold, a bounded retry centers the pressure iterate and solves the same matrix and right-hand side again. Up to 14 centered retries share the configured 300-iteration budget. The log records the uncorrected first residual, the accepted true residual, restart count, and all library status codes. Any nonzero status or unresolved relative residual fails the audit, including when the original executable still writes output. The audit exercises this behavior with a one-iteration pressure limit.

Analytic checks cover physical cell velocity, integrated periodic face flux, pressure up to the measured gauge, divergence reconstructed from saved faces, section flow in each direction, and kinetic energy decay. All field comparisons use the native binary output. The terminal CSV and the two pressure reference times in the audit report support independent comparison.

## Inlet-driven NASA bump channel

The paired channel audit uses the official single-block NASA 45 × 21 bump grid with five span nodes. It permutes the axes so that the original VWiS inlet lies on the low K side, reverses the source span index, and keeps all streamwise nodes. It selects source wall-normal node indices 0, 11, 13, 14, 15, 16, 17, 18, 19, and 20 (zero-based) to resolve the transient without the finest boundary-layer spacing. Two straight extensions, one at each end, give both inlet-area stencils the same planar section. The volume flux starts from a discrete streamfunction with unit axial inlet velocity, stationary no-slip walls, and periodic span. Both programs advance 21 steps at `dt = 0.0002` and `nu = 0.01` with zero body force.

```bash
pkg-config --modversion PETSc
python3 -B tests/legacy_replay/build.py --build /path/to/native-original
python3 -B tests/legacy_replay/build.py --build /path/to/native-projection-corrected \
  --channel-projection-jacobian-fix
cmake --build /path/to/amrex-build --target avwis_nasa_bump_channel
python3 -B tests/legacy_replay/bump_channel.py \
  --grid /path/to/official-45x21/bump3dgrid.p3dfmt \
  --legacy /path/to/native-original/vwis_original \
  --legacy-projection-fix /path/to/native-projection-corrected/vwis_original \
  --amrex /path/to/amrex-build/avwis_nasa_bump_channel \
  --work /path/to/replay-output
```

The audit compares native PETSc field files with AMReX field output from advance 2 onward. It checks velocity and integrated face flux, the wall-normal velocity condition, reflected no-slip trace, local and global mass balance, the velocity profile at the bump, and pressure up to a constant. The pressure drop uses area-weighted averages on the first and last cell planes. AMReX uses a zero pressure datum at the outlet face and reports midpoint pressure. The original uses its type 4 outlet with a global flux adjustment, a pressure increment from the native projection, and its own pressure gauge. The report includes the volume-weighted pressure disagreement and the physical pressure drop for each solver.

The unchanged native equations exhibit a projection defect on this mesh. In `PoissonSolver::Projection`, the original wall-normal gradient uses the streamwise face Jacobian `getlKAj()`. The assembled pressure row uses the wall-normal face Jacobian `getlJAj()`. The diagnostic build fixes that single lookup in a build-directory source copy. The audit records the unchanged native failure separately and requires both physical conservation and solver convergence for the corrected run. Both native variants share the replay controls for the SNES step tolerance and the independently verified GMRES absolute residual limit of 2e-10, which applies together with the configured relative limit. The build retains the exact diagnostic patch and original hashes. The run retains shared inputs, native field files, AMReX fields, logs, and `audit.json`.

The full NASA grid can also be prepared for an AMReX-only transient. This keeps all original nodes and omits the straight extensions. Feed the two prepared files to the same channel executable with the smaller viscosity and step size.

```bash
python3 -B tests/legacy_replay/bump_channel.py \
  --grid /path/to/official-45x21/bump3dgrid.p3dfmt \
  --prepare-full-grid --work /path/to/full-nasa-inputs
/path/to/amrex-build/avwis_nasa_bump_channel \
  grid=/path/to/full-nasa-inputs/grid.dat \
  initial_faces=/path/to/full-nasa-inputs/initial_faces.dat \
  report=/path/to/full-nasa-inputs/amrex.json dt=1e-5 viscosity=1e-6 steps=21
```

### Pressure agreement on the paired grid

The paired audit passes `vwis_stencil=1` to the channel executable. This selects face-centroid metrics for pressure and viscous stress, a two-point wall gradient and interpolation of integrated cell forces. The executable defaults to the standard scheme for standalone runs. The audit compares every available pressure snapshot with the projection-corrected native build. Relative error must stay within 0.1% for the section pressure drop and 0.5% for the volume-weighted pressure field after removing its constant offset. These limits apply to the paired case above.

### Incremental pressure and native stage audit

The paired driver accepts `vwis_stencil=1 vwis_incremental=1`. For the supplied restart files it reproduces the zero-padded inlet at startup, holds the incoming pressure during the nonlinear predictor and applies the native type-4 outlet before one Neumann correction. The general API uses a physically initialized inlet by default.

Use [the paired replay procedure](../../../_Docs/verification/凸起通道.md#配对通道的逐步压力验证) to run `bump_channel_pressure.py` and `native_stage.py`. The former uses native output files for advances 2–21. The latter also checks advance 1 and all pressure increments. The optional `build.py --channel-projection-jacobian-fix --channel-stage-trace` produces `vwis_channel_stage_trace` in its own build directory. Traced and untraced runs must have byte-identical physical field files.

### Full NASA bump meshes

Use [the long-run procedure](../../../_Docs/verification/凸起通道.md#完整-nasa-凸起通道的长时验证) for both original meshes. `bump_channel_full.py prepare` rotates the grid with a one-to-one mapping and builds a divergence-free seed. Pass `--outlet type4` for the incremental scheme. Its final two streamwise face profiles agree at startup. The physical startup uses inlet ghost values populated from the boundary condition. The native restart replay separately tests the original padded inlet history.

`run` records the executable hash, input hashes, controls and launcher. `audit` reconstructs volumes, flux balance, no-slip traces, pressure drop, wall forces and kinetic energy. The pressure drop uses adjacent cell pressures weighted by the open face areas. The optional estimated energy balance omits viscous work at the outlet. `compare` interpolates pressure to the velocity time using both neighboring half steps. Use the same inputs and solver options for `temporal` and `backend`, and both full node sets for `spatial`. Backend checks can set explicit `--velocity-relative-limit 1e-9 --flux-relative-limit 1e-9 --pressure-relative-limit 1e-6` and expected backend and rank counts.

Add `--audit-discrete-work` to `run` to sample discrete momentum work on step 1, every snapshot interval, the penultimate step and the final step. The selected CN channel uses the VWiS stencil and zero body force. For type 4, the pressure term uses the sum of the previous pressure and its increment. The outlet term measures the change from the frozen face to the mass-corrected face before projection. For a fixed pressure outlet that term is zero. The accepted face equation defect and reduction roundoff bound the power residual. The checks cover sampled steps only.

The Python audit independently recovers velocity from integrated face fluxes, splits increments into contributions from interior and physical boundary faces, and checks linear momentum and the quadratic energy identity over every pair of successive stored states. It also checks the power split. Where both adjacent time levels were saved, it validates the energy increment and independently evaluates pressure work from the grid face centroids and the stored pressure. See [the discrete work equations](../../../_Docs/03_关键算法.md#开放通道的离散功).

An optional `prepare --derived-coarse` selects every second node of the smaller mesh. It is labeled as a sensitivity test. To compare all three meshes on this common grid, specify the derived inputs and report as reference, the complete 45×21 case as candidate, and the complete 89×41 case with `--refined-inputs` and `--refined-report`. This supplemental result does not replace either full-mesh run.

### Full-mesh PETSc and HYPRE comparison

Prepare the complete meshes with `--outlet type4` as above. From `amrex_port`, retain the object files produced by `build.py`. The following example builds the correction to the J-face Jacobian, then creates a separate diagnostic executable. All source substitutions, hashes and compiler commands stay under the new build directories. The original VWiS checkout is unchanged.

```bash
cd "${AVWIS_SOURCE:?}"
pkg-config --modversion PETSc
r=tests/legacy_replay
work=$(mktemp -d "${AVWIS_RUN_ROOT:?}/channel-native.XXXXXXXX")
python3 -B "$r/build.py" --channel-projection-jacobian-fix --build "$work/base"
python3 -B "$r/full_native_projected_inlet.py" --base "$work/base/vwis_original" \
  --build "$work/relaxed" --cartesian-inlet --relax-amg-coarse-grid
python3 -B "$r/full_native.py" --grid "$root/official-45x21/bump3dgrid.p3dfmt" \
  --inputs "$run/45x21-type4" --work "$work/paired" --outlet-compatible --diagnostic \
  --native "$work/relaxed/vwis_projected_inlet_diagnostic" \
  --amrex "$AVWIS_BUILD/avwis_nasa_bump_channel" --advances 21 --timeout 1800
```

By default the native restart has zero-padded velocity ghosts. The fixture uses the exterior area vector at the inlet. `--cartesian-inlet` reflects the ghost velocity about the prescribed Cartesian velocity. `--relax-amg-coarse-grid` applies hybrid symmetric Gauss–Seidel at the coarsest BoomerAMG level to avoid directly factoring a singular Neumann system. The audit checks every PETSc and HYPRE status, the residual of the original assembled system, post-projection divergence and inlet profile. It matches all 20 saved states at advances 2 through 21. The native convention skips the first physical write. The projection source diagnostic compares norms of integrated right-hand sides. It cannot establish vector equality by itself.

For an independent single-rank solution, substitute `--eigen-include /path/to/eigen3` for `--relax-amg-coarse-grid` and supply fresh build and run directories. The bordered solve reports the constant source correction and computes its acceptance residual against the original right-hand side. To reproduce the unadjusted inlet and coarse-solve controls, select `$work/base/vwis_original` and omit `--diagnostic`. That command is expected to fail the audit. Inspect both native controls in `audit.json`. Omitting `--cartesian-inlet` from the Eigen variant isolates the effect of projecting only the inlet flux.

#### Inlet history and 1001-step replay

For a physically populated old inlet, pass both `--no-zero-padded-restart` and `--native-physical-inlet-restart` to `full_native.py`. A mismatch is rejected before solver launch. For 89×41 use the larger mesh in both arguments and tighten the internal HYPRE stopping targets with `--native-pressure-absolute-target 1e-11 --native-pressure-relative-target 2e-12`. In the 21-step tests the 45×21 internal targets are 5e-11 and 1e-11. The limits on divergence and independently evaluated true residuals are unchanged.

The extended audit below uses the same physical inlet as `bump_channel_full.py` and its compact type-4 reports. Run it after building `$work/relaxed` and preparing both full meshes. Keep every native step during the solve. Native file index `n-1` corresponds to accepted advance `n`. Setting `-tio 100` would shift the sampled pairs by one advance.

```bash
native="$work/relaxed/vwis_projected_inlet_diagnostic"
for size in 45x21 89x41
do
  if [[ "$size" == 45x21 ]]
  then
    abs=2e-11
    rel=5e-12
  else
    abs=7e-12
    rel=1e-12
  fi
  case_dir="$work/native-$size"
  common=(--grid "$root/official-$size/bump3dgrid.p3dfmt" --inputs "$run/$size-type4"
          --native "$native" --run "$case_dir" --advances 1001
          --native-pressure-absolute-target "$abs" --native-pressure-relative-target "$rel")
  python3 -B "$r/full_native_long.py" prepare "${common[@]}"
  (cd "$case_dir" && "$native" >original.log 2>&1)
  python3 -B "$r/full_native_long.py" audit "${common[@]}" \
    --amrex-report "$run/$size-type4.json" --output "$work/paired-$size.json"
done
```

The audit regenerates the native input and verifies hashes before it reads solver diagnostics. It checks native convergence and maximum divergence at all 1001 advances. Compact reports with snapshot interval 100 provide 11 field comparisons at advances 100, 200, …, 1000 and 1001. Each pair uses its original pressure half step. The compact output omits predictor fields, so only the short replay compares projection source norms.

### Native CN and diagnostic BDF2 time integration

`native_time.py` compares the buffered channel and the complete 45×21, 89×41 and 177×81 NASA type-4 channels. The
CN build uses the original `UData::getTimeCoeff() == 1`. The BDF2 diagnostic changes that
getter in a staged header and selects 1 for the restart advance and 1.5 for subsequent
advances. The original momentum, pressure and history updates consume that coefficient.
Both builds retain the P0 projection Jacobian correction. The full grid also uses the
P0 physical Cartesian inlet and HYPRE coarse-grid relaxation. The original source tree
is read only during these builds. Each build retains its exact patch and source,
header and executable hashes.

Set `grid` to the official NASA 45×21 Plot3D file and `inputs` to its prepared full
type-4 inputs. Supply new build and run directories. Use the same procedure with
`method=cn`, `base_exe=vwis_cn_stage_trace` and
`full_exe=vwis_cn_projected_inlet_stage_trace` to test the original CN path.

~~~bash
r=tests/legacy_replay
method=bdf2
base_exe=vwis_bdf2_diagnostic_stage_trace
full_exe=vwis_bdf2_projected_inlet_diagnostic_stage_trace
python3 -B "$r/build.py" --build "$build/$method" --jobs 2 \
  --channel-projection-jacobian-fix --channel-stage-trace --channel-time-scheme "vwis_$method"
python3 -B "$r/full_native_projected_inlet.py" --base "$build/$method/$base_exe" \
  --build "$build/$method-full" --cartesian-inlet --relax-amg-coarse-grid

python3 -B "$r/native_time.py" run --native "$build/$method/$base_exe" \
  --grid "$grid" --work "$runs/buffered-$method" --time-scheme "vwis_$method"
python3 -B "$r/native_time.py" run --native "$build/$method-full/$full_exe" \
  --grid "$grid" --inputs "$inputs" --work "$runs/full-$method" --time-scheme "vwis_$method"

python3 -B "$r/native_time.py" audit --work "$runs/full-$method" \
  --amrex "$amrex_build/avwis_nasa_bump_channel" --output "$runs/full-$method-cpu" \
  --backend cpu --ranks 1 --extra pressure_preconditioner=geometric_mg
~~~

The full replay defaults to `dt=1e-5` and 21 advances. For the 45×21 stiff
case add `--dt 4e-5 --native-pressure-absolute-target 1e-11
--native-pressure-relative-target 2e-12` to `run`. For the 89×41 stiff case
the tighter internal HYPRE targets `1e-12` and `2e-13` also pass the
original pressure and divergence acceptance limits. At `dt=4e-5` the
earlier internal pressure targets left first-advance divergence slightly
above the unchanged `1e-9` gate. Keep those failures with their own logs.
With MPI or CUDA, supply the corresponding AMReX executable, `--launcher`
when needed, and the expected `--backend` and `--ranks` to `audit`.
The candidate reads the hash-checked archived seed. The full physical restart
uses `vwis_zero_padded_outlet_corners=1` to match the native files at the
intersection of the high-K outlet and J walls during the first old momentum
evaluation. The buffered restart keeps the original padded inlet option.
The native executable is run once per trajectory. `audit` can be repeated with a new output directory.

All comparisons use PETSc SNES Newton trust-region with MFFD, EW3 and GMRES
for the native momentum equations and the independently implemented AMReX
Newton–GMRES solver for the candidate. The binary native stage trace includes
the actual accepted advance 1. The restart writer retains the input files
at index 0. Starting at advance 2, the saved velocity, pressure and flux
stages must match the native restart files byte for byte. The report checks
the history shift, inlet and outlet face locks, pressure increments,
physical mass balance, the projected RHS norm and the original numerical gates.
Full-grid stage gates use repaired predictor flux (1e-10 absolute maximum
and 1e-9 relative L2), old momentum rate (1e-9 relative L2), and the old
pressure gradient (1e-6 relative L2). The full-grid gauge-adjusted
increment error is reported in pressure units and normalized separately
by both its own native increment norm and the accepted native pressure
norm. A small increment late in a transient can make the first ratio
large. Buffered cases retain the original 2e-6 gate
relative to the increment itself and 1e-10 maximum repaired predictor
difference.
The native SNES residual is the norm of the retained PETSc function vector.
Multiplying that rate residual by `dt` gives flux units in either case,
since the native BDF2 branch already divides its function by 1.5. The native
norm includes the complete DMDA vector. AMReX counts each physical face once.
The pressure report includes the true solver residual and a reconstruction
from the returned corrected flux with its floating-point cancellation bound.

The full-grid HYPRE pressure solver can stagnate when the assembled
Neumann RHS includes a roundoff-level constant. The optional diagnostic
passes `--project-neumann-rhs` to both `full_native_projected_inlet.py`
and `native_time.py run`. It requires the staged time trace, Cartesian
inlet and HYPRE coarsest-level relaxation. The resulting executable name
has the `_rhs_diagnostic` suffix. The diagnostic checks the raw
integrated RHS sum against 64 machine epsilons times the sum of its L1
norm and the prescribed inlet flow scaled by the current projection
coefficient over `dt`. It subtracts the unweighted mean on a separate
HYPRE RHS. The archive includes both RHS vectors, their per-step SHA256,
and true residuals for the centered and raw equations. The configured
solver target applies to the centered equation. The raw equation still
uses the original acceptance limit. All three refinement levels must
use the same build, projection setting and targets.

For three buffered resolutions, run both CN and BDF2 at `dt=2e-4,1e-4,5e-5`
for 21, 43 and 85 advances. Use the same initial condition and solver
controls at each level. The native trajectories meet the original solver
gates. At the finest step, some paired pressure increments exceed the
buffered relative stage gate of 2e-6 despite the accumulated pressures
agreeing within 1e-6. The finer native runs can stagnate with a tighter
absolute HYPRE target. Keep these failures alongside the matched results.
Use `refine` on three matching archives. Add the three paired audit
directories once all three paired cases pass their stage and field gates.

~~~bash
python3 -B "$r/native_time.py" refine --work "$coarse" "$middle" "$fine" \
  --time 0.004 \
  --output "$runs/$method-refinement.json"
python3 -B "$r/native_time_test.py"
~~~

At time 0.004, the velocity and flux are sampled at steps 20, 40 and 80.
CN pressure is interpolated from its adjacent half-step values. BDF2
pressure is sampled at the velocity endpoint after the CN startup.
The report records both pressure samples and weights, gauge-adjusted
pressure errors, and observed rates at this common physical time.

### Full NASA compact snapshot comparison

For the companion AMReX run, request `compact_report=1 snapshot_interval=100`
with `relative_tolerance=1e-13 absolute_tolerance=1e-15` and
`pressure_relative_tolerance=1e-12 pressure_absolute_tolerance=1e-13`.
The usual stand-alone long-run tolerances exceed the native comparison limits.
`native_time_snapshots.py` reruns the compact time-series audit and validates
the complete native archive before comparing the saved physical fields. It
checks the prepared grid and initial face flux hashes, accepted time scheme,
startup boundary treatment and sample clocks. The compact series must span
the same interval from step zero as the native archive.

~~~bash
python3 -B tests/legacy_replay/native_time_snapshots.py \
  --work "$native_archive" --inputs "$inputs" --report "$compact_report" \
  --output "$comparison" --backend cpu --ranks 1
~~~

Every positive compact snapshot is paired with native stage index
`ti = advance - 1`, including `ti = 0` for the CN startup. The native restart
writer keeps its seed at index 0, so the comparison reads the accepted stage
trace. The report lists both pressure clocks and applies the existing full-grid
limits to velocity, integrated face flux, gauge-adjusted pressure, and
pressure drop. Every advance also has a scalar check. The comparison
reconstructs kinetic energy, peak speed, each K-plane flow rate and
area-weighted pressure drop from the corresponding PETSc fields. It
reports the largest error and advance for each of these quantities.
Section-flow errors use the magnitude of the reference inlet flux as
their denominator. The compact report omits predictor fields.

Both replay programs compare `cfl_dt` with the original
`Integrator::CalculateMinimumDt` at every accepted step, including steps
between snapshots. The relative difference uses the native value as
the denominator and must be at most `1e-9`. The two CFL estimates and
the reported minimum spacing must be finite and positive. The spacing
must also stay constant on a fixed mesh. The full replay records the
peak and step in `cfl_comparison.maximum`. The compact replay reports
the same pair in `scalar_comparison.maxima.cfl_dt_relative_error`.

### Full 177 by 81 time trace

Use the official 17 by 177 by 81 point file with 225280 active cells and
the type 4 outlet. Prepare the native diagnostic build and archive as
above, with `--project-neumann-rhs` on **both** commands. For 21 advances,
the native pressure targets used here are

| Step size | Relative target | Absolute target |
| --- | --- | --- |
| 1e-5 | 2e-12 | 1e-12 |
| 4e-5 | 1e-12 | 6e-13 |

Use `--native-pressure-relative-target` and
`--native-pressure-absolute-target` on `native_time.py run`. Keep the raw
HYPRE runs separate. The unprojected 4e-5 series with absolute target
5e-12 exceeds the 1e-9 divergence gate on some steps. A tighter target
can exhaust the Krylov iteration budget.

For each scheme, set `inputs`, `native_archive` and `run` to the prepared
input directory, matching diagnostic archive and a fresh output directory.
The following example uses the single-rank CUDA build. For a four-rank
MPI CPU build, launch the solver with `mpiexec -n 4`, then run the Python
check once with `--backend cpu --ranks 4`.

~~~bash
scheme=vwis_cn
dt=4e-5
mkdir -p "$run"
"$AVWIS_BUILD/avwis_nasa_bump_channel" grid="$inputs/grid.dat" \
  initial_faces="$inputs/initial_faces.dat" viscosity=1e-6 dt="$dt" steps=21 \
  vwis_stencil=1 vwis_incremental=1 vwis_zero_padded_restart=0 \
  vwis_zero_padded_outlet_corners=1 time_scheme="$scheme" \
  nonlinear_solver=newton_gmres pressure_preconditioner=geometric_mg \
  relative_tolerance=1e-13 absolute_tolerance=1e-15 \
  pressure_relative_tolerance=1e-12 pressure_absolute_tolerance=1e-13 \
  compact_report=1 snapshot_interval=4 report="$run/compact.json"
python3 -B tests/legacy_replay/native_time_snapshots.py \
  --work "$native_archive" --inputs "$inputs" --report "$run/compact.json" \
  --output "$run/comparison.json" --backend cuda --ranks 1
~~~

Repeat with `scheme=vwis_bdf2` and with the second step size, selecting
the corresponding archive and a new output directory each time. Expected
positive snapshots are steps 1, 4, 8, 12, 16, 20 and 21. The field at zero
is the seed. All 21 advances have scalar comparisons.

### Native LES and SGS traction replay

Use the complete 45 × 21 type-4 NASA channel with its five span nodes.
The LES replay uses native `-use_les true -les 1` or `-use_les true -les 2`
with boundary codes `7 7 1 1 5 4`. Keep the retained native CN and BDF2
builds from the time replay above. The LES observer rebuilds only the
affected translation units in a fresh directory and keeps the exact
patch, input and executable hashes, compiler commands, native solver
log, and PETSc stage files. The original checkout stays read-only.

~~~bash
pkg-config --modversion PETSc
r=tests/legacy_replay
python3 -B "$r/native_les_build.py" --base "$build/cn-full/vwis_cn_projected_inlet_stage_trace" \
  --build "$build/les-cn" --jobs 2
python3 -B "$r/native_les_build.py" --base "$build/bdf2-full/vwis_bdf2_projected_inlet_diagnostic_stage_trace" \
  --build "$build/les-bdf2" --jobs 2

python3 -B "$r/native_time.py" run --native "$build/les-cn/vwis_cn_projected_inlet_stage_trace_les" \
  --grid "$grid" --inputs "$inputs" --work "$runs/les-cn-smagorinsky" \
  --time-scheme vwis_cn --les-model smagorinsky --advances 5 --dt 1e-5 \
  --native-les-mffd-error 1e-9 --native-pressure-absolute-target 1e-11 \
  --native-pressure-relative-target 2e-12

python3 -B "$r/native_time.py" run --native "$build/les-bdf2/vwis_bdf2_projected_inlet_diagnostic_stage_trace_les" \
  --grid "$grid" --inputs "$inputs" --work "$runs/les-bdf2-dynamic-3d" \
  --time-scheme vwis_bdf2 --les-model dynamic --les-3d-seed --advances 5 --dt 4e-5 \
  --native-les-mffd-error 1e-9 --native-pressure-absolute-target 1e-11 \
  --native-pressure-relative-target 2e-12

python3 -B "$r/native_time.py" audit --work "$runs/les-bdf2-dynamic-3d" \
  --amrex "$amrex_build/avwis_nasa_bump_channel" --output "$runs/les-bdf2-dynamic-3d-cpu" \
  --backend cpu --ranks 1 --extra pressure_preconditioner=geometric_mg
~~~

Repeat `audit` against the CN archive to compare fixed-coefficient LES.
For time refinement, all three archives must use identical LES settings
and starting fields, including the PETSc coefficient seed. The refinement
report records the shared model and native solver controls, the seed hash,
and the comparison of the physical flow states across resolutions.
Use the complete report with `native_time.py audit` for LES.
The compact snapshot audit accepts runs with LES disabled.
At `dt=2e-5` the five-step 45 × 21 BDF2 dynamic case passed with
`--extra box_size=8`. The default layout stopped on step 3 at the existing
pressure-residual gate. At `dt=4e-5` the default layout passed all five steps.
The 21-step BDF2 dynamic replay at `dt=2e-5` also passed with
`box_size=8`. For this trajectory build the base and invoke `run` with
`--project-neumann-rhs`, and keep the pressure targets in the example.
For the dynamic model, `--les-max-cs2`, `--les-epsilon`,
`--les-filter full|ik` and `--les-average local|i|j|k|ik` select
identical native and candidate settings. The default is full test filtering,
local averaging, an upper bound of 0.5 and an epsilon of 1e-7. The constant
model stores the square of the coefficient as 0.01. The three-dimensional
seed adds the signed curl of two edge circulations to the channel
streamfunction flux. It preserves the original boundary fluxes and the
discrete cell balance, with a peak Cartesian velocity perturbation of 0.02
in the channel's units. Both solvers start from the same integrated face
flux. Native primitive velocities are supplied in the original restart
format for the first step.

The observer captures the actual Cₛ² vector read from the restart file
before native `WriteCs` overwrites index zero. The seed is archived
separately and its bytes must agree with the vector read by PETSc. Each step
also checks the written native coefficient file against the field observed
while the old-state coefficient is frozen. Dynamic LM and MM come from the
original code before averaging. The native build removes the dead
`sum_weight` update that otherwise reads a weight before initialization
and initializes the dormant point-probe pointers used by the destructor.
The full-domain type-4 branch uses the original K-only second average, so
the original uppercase/lowercase J-boundary typo in the unused weight
does not affect these runs. The existing J-face projection correction,
physical inlet, HYPRE coarse-grid relaxation, and optional Neumann
roundoff projection are inherited from the selected time build. BDF2
uses that build's CN-started coefficient diagnostic.

The LES fixture sets the native SNES absolute, relative and step tolerances
to 1e-9, 1e-13 and 1e-15. Use `--native-les-snes-absolute-target 1e-10`
and `--native-les-snes-relative-target 1e-14` on `run` to tighten the
absolute and relative stops independently. The relative target sets
the native `-imp_tol` used for SNES and the initial Krylov tolerance.
Each target must be positive, finite and at most its default value, and
requires active LES. The archive
records both targets and checks them with the native model and the other
LES solver controls against `control.dat` on reload.
The selected MFFD function error changes the finite-difference perturbation in PETSc's
original Newton trust-region solver. The original solver-type,
iteration-count, absolute rate-residual, true HYPRE residual, mass,
CFL, pressure, velocity, flux, and stage gates still apply. The first
Smagorinsky experiments using the earlier SNES tolerances returned
successful convergence codes at rate residuals above the existing
1e-8 gate. Some uncentered HYPRE solves and trajectories with the default MFFD
perturbation also fail these gates. The run and audit reports retain those failures
with their step numbers and measured residuals.

Both solver reports measure the frozen model at the old velocity time
tₙ, including the restart step. The old fields include Cₛ², the eddy
viscosity νₜ, the strain magnitude `sqrt(2 S:S)`, and the positive
momentum stress `2 νₜ S`. Viscosity uses the filter width `cbrt(1/Aj)`, with the native
cell Jacobian inverse observed separately. Tensor components are
`xx,xy,xz,yy,yz,zz`. The three native SGS traction vectors are the
actual Cartesian momentum fluxes before molecular viscosity is added.
The comparison includes both logical endpoints in each direction, with
positive oriented I, J and K axes. The I seam is normalized to the
physical high-side face that the original RHS uses on both sides of
the periodic cut. Arrays in the AMReX report are ordered by component,
then flattened with I fastest, followed by J and K. The audit provides
absolute Linf and L2 errors, reference norms, and component errors.
The reported L2 and Linf errors for each complete field must meet
1e-8 of the corresponding native norms.

The Cartesian divergence of the traced SGS traction provides the
integrated cell force. The audit independently applies the native
cell-area projection and face Jacobian to the SGS force and to the
recorded advection and viscous forces. It checks closure against the
actual old momentum vector, then compares the separate SGS rate and
the advection-plus-molecular remainder. That rate comparison uses the
three physical directions jointly. The native low-I momentum vector
slot is padding and the high-I slot stores the shared seam equation.
For SGS power, the discrete work is the sum of cell velocity dotted with
the integrated SGS force. Boundary work uses the average of the cell
and its native ghost velocity dotted with the outward traction. Interior
work is the oriented velocity-jump sum plus the cell-to-face remainder
at the physical boundary. The outlet contribution is reported separately.
The power balance closes to a roundoff-scaled absolute limit. Modeled
dissipation is the independent integral of `νₜ |S|²` against the
geometric cell volumes.

Run the replay unit tests from `amrex_port` with
`python3 -B -m unittest discover -s tests/legacy_replay -p '*_test.py'`.
The tests use small PETSc-format field files and require no native or
AMReX executable.

### Compensated pressure increments

On a stretched grid, the VWiS projection can retain the low component
of one pressure refinement if the single-field residual stalls. A full
channel report stores `phi` and `phi_low` on that step. The rejected
single-field norm refers to the last scalar candidate. The high field
of the accepted pair can differ from that candidate.

[The independent check](native_pressure_increment.py) reconstructs face
metrics from the archived grid, applies the gradient to both components,
and checks the corrected flux and rounded endpoint pressure. It records
the compatibility defect before the roundoff constant is removed and
both residual norms. The reconstructed residual against the solver RHS
must meet the original limit. Compact records retain only scalar checks.
See the [paired runs](../../../_Docs/verification/LES近壁与重启.md#双分量压力增量验证).
