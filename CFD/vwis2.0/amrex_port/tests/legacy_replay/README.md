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
