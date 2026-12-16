# Original VWiS periodic Taylor–Green replay

This fixture supplies analytic initial fields in the original PETSc restart format. The executable runs the original `main.C`, including `FlowSolver::Solve`, the PETSc SNES momentum solve, HYPRE pressure correction, projection, and native field output. The initial fields were generated for this test. No archived run was supplied.

## Run

Use real double-precision PETSc 3.15.5, HYPRE, MPI, and the HDF5 development dependency. On the replay server the environment is provided by `/data/avwis-env/p6/petsc/activate.sh`.

```bash
source /data/avwis-env/p6/petsc/activate.sh
python3 -B tests/legacy_replay/build.py --build /data/avwis-env/g9/replay/build
python3 -B tests/legacy_replay/audit.py \
  --exe /data/avwis-env/g9/replay/build/vwis_original \
  --work /data/avwis-env/g9/replay/audits
```

The audit runs with one process. It retains inputs, native output, solver logs, and a canonical terminal CSV. The build stores compile commands, original source hashes, and the exact compatibility-copy diff. The complete original main loop supplies 21 advances on the periodic unit cube with viscosity 0.01, time step 0.002, and initial velocity amplitude 0.25. The fixture disables forcing, IBM, LES, and wall models.

The file with index zero contains the initial state. The legacy writer skips output on the first advance when loading a restart. Output index `i >= 1` represents the velocity after `i + 1` advances. The audit records the pressure error against both the terminal velocity time and the last-step midpoint. The pressure update convention is independent of the two analytic reference errors. Native face vectors store the upper face of each cell. The CSV rotates each normal component to the matching low face and preserves the raw pressure datum.

## Compatibility and acceptance

The driver compiles legacy sources at `-O0` because several functions fall through without returning their declared error values. The compatibility header forwards PETSc 3.4 interfaces to PETSc 3.15.5. Its observers record SNES status and form the pressure residual directly from the HYPRE-assembled matrix and vectors. Build-only copies initialize dormant wall-function and LES handles and move the MPI-IO setter after the PETSc viewer type selection. The pressure and momentum discretizations remain in their original files.

The fixture selects original AMG coarsening type 10. The AMG preconditioner performs its configured single cycle, with its internal tolerance set to zero so that the fixed cycle produces no erroneous convergence status. The outer GMRES tolerance remains (10^{-11}). If GMRES returns success above the independently recomputed threshold, a bounded retry centers the pressure iterate and solves the same matrix and right-hand side again. Up to 14 centered retries share the configured 300-iteration budget. The log records the uncorrected first residual, the accepted true residual, restart count, and all library status codes. Any nonzero status or unresolved relative residual fails the audit, including when the original executable still writes output. The audit exercises this behavior with a one-iteration pressure limit.

Analytic checks cover physical cell velocity, integrated periodic face flux, pressure up to the measured gauge, divergence reconstructed from saved faces, section flow in each direction, and kinetic energy decay. All field comparisons use the native binary output. The terminal CSV and the two pressure reference times in the audit report support independent comparison.

## Inlet-driven NASA bump channel

The paired channel audit uses the official single-block NASA 45 × 21 bump grid with five span nodes. It permutes the axes so that the original VWiS inlet lies on the low K side, reverses the source span index, and keeps all streamwise nodes. It selects source wall-normal node indices 0, 11, 13, 14, 15, 16, 17, 18, 19, and 20 (zero-based) to resolve the transient without the finest boundary-layer spacing. Two straight extensions, one at each end, give both inlet-area stencils the same planar section. The volume flux starts from a discrete streamfunction with unit axial inlet velocity, stationary no-slip walls, and periodic span. Both programs advance 21 steps at `dt = 0.0002` and `nu = 0.01` with zero body force.

```bash
source /data/avwis-env/p6/petsc/activate.sh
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

Use [the paired replay procedure](../../../_Docs/04_编译与运行.md#配对通道的逐步压力验证) to run `bump_channel_pressure.py` and `native_stage.py`. The former uses native output files for advances 2–21. The latter also checks advance 1 and all pressure increments. The optional `build.py --channel-projection-jacobian-fix --channel-stage-trace` produces `vwis_channel_stage_trace` in its own build directory. Traced and untraced runs must have byte-identical physical field files.

### Full NASA bump meshes

Use [the long-run procedure](../../../_Docs/04_编译与运行.md#完整-nasa-凸起通道的长时验证) for both original meshes. `bump_channel_full.py prepare` rotates the grid with a one-to-one mapping and builds a divergence-free seed. Pass `--outlet type4` for the incremental scheme. Its final two streamwise face profiles agree at startup. The physical startup uses inlet ghost values populated from the boundary condition. The native restart replay separately tests the original padded inlet history.

`run` records the executable hash, input hashes, controls and launcher. `audit` reconstructs volumes, flux balance, no-slip traces, pressure drop, wall forces and kinetic energy. The pressure drop uses adjacent cell pressures weighted by the open face areas. The optional estimated energy balance omits viscous work at the outlet. `compare` interpolates pressure to the velocity time using both neighboring half steps. Use the same inputs and solver options for `temporal` and `backend`, and both full node sets for `spatial`. Backend checks can set explicit `--velocity-relative-limit 1e-9 --flux-relative-limit 1e-9 --pressure-relative-limit 1e-6` and expected backend and rank counts.

Add `--audit-discrete-work` to `run` to sample discrete momentum work on step 1, every snapshot interval, the penultimate step and the final step. The selected CN channel uses the VWiS stencil and zero body force. For type 4, the pressure term uses the sum of the previous pressure and its increment. The outlet term measures the change from the frozen face to the mass-corrected face before projection. For a fixed pressure outlet that term is zero. The accepted face equation defect and reduction roundoff bound the power residual. The checks cover sampled steps only.

The Python audit independently recovers velocity from integrated face fluxes, splits increments into contributions from interior and physical boundary faces, and checks linear momentum and the quadratic energy identity over every pair of successive stored states. It also checks the power split. Where both adjacent time levels were saved, it validates the energy increment and independently evaluates pressure work from the grid face centroids and the stored pressure. See [the discrete work equations](../../../_Docs/03_关键算法.md#开放通道的离散功).

An optional `prepare --derived-coarse` selects every second node of the smaller mesh. It is labeled as a sensitivity test. To compare all three meshes on this common grid, specify the derived inputs and report as reference, the complete 45×21 case as candidate, and the complete 89×41 case with `--refined-inputs` and `--refined-report`. This supplemental result does not replace either full-mesh run.

### Full-mesh PETSc and HYPRE comparison

Prepare the complete meshes with `--outlet type4` as above. From `amrex_port`, retain the object files produced by `build.py`. The following example builds the correction to the J-face Jacobian, then creates a separate diagnostic executable. All source substitutions, hashes and compiler commands stay under the new build directories. The original VWiS checkout is unchanged.

```bash
source /data/avwis-env/activate.sh cpu
source /data/avwis-env/p6/petsc/activate.sh
r=tests/legacy_replay
work=$(mktemp -d /data/avwis-env/channel-native.XXXXXXXX)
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
