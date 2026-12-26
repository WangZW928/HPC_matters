# Stationary LES and IBM stress in the regular CN driver

The default `legacy_cn` driver uses molecular viscosity only. Add
`ibm.regular_les=1` to use the constant Smagorinsky model from
`-use_les true -les 1` in VWiS. Add `ibm.regular_wall=integral` for
`-IB_wm 1` or `ibm.regular_wall=power` for the same option plus
`-powerlawwallmodel 1`. Omitting `ibm.regular_wall` leaves the immersed
stress disabled. The point profile `ibm.wallfunction` is a separate
algorithm and cannot be combined with the regular projection.

These settings require an equidistant Cartesian grid with periodic z,
a fixed closed body at the reference pose, positive molecular viscosity,
`legacy_regular`, `legacy_cn`, `legacy_faces`, `legacy_imm=1` and uniform
startup. Leave `regular_refresh`, `regular_symmetry`, roughness and all
motion controls off. For wall stresses the forced points must be at
least two cells from x and y exterior planes. The verified configuration
is an extruded cylinder at Reynolds numbers 100 and 10000.

## Run and restart

Use a compute allocation, a 3D double-precision build with IBM and
testing enabled, Python with NumPy, and absolute paths `port` and
`build`. Set `AVWIS_RUN_ROOT` to a writable directory outside the source.

```bash
set -euo pipefail
run=$(mktemp -d "${AVWIS_RUN_ROOT:?}/regular-wall.XXXXXXXX")
cmake --build "$build" --parallel 4 --target avwis_ibm_flow avwis_ibm_regular_momentum
cd "$run"
python3 -B "$port/cases/ibm/make_cylinder.py" cylinder.ucd
flow=("$build/avwis_ibm_flow" "$port/cases/ibm/static_cylinder.in"
      ibm.projection_scheme=legacy_regular ibm.momentum_scheme=legacy_cn
      ibm.load_scheme=legacy_faces ibm.regular_les=1
      ibm.regular_wall=integral ibm.viscosity=.0001)
"${flow[@]}" ibm.steps=2 ibm.output=early.csv ibm.checkpoint=step2
"${flow[@]}" ibm.steps=4 ibm.output=late.csv ibm.restart=step2 ibm.max_grid_size=8
"$build/avwis_ibm_regular_momentum"
python3 -B "$port/tests/ibm/regular_wall_restart.py" --work-root "$run" \
    --ranks 1 --exe "$build/avwis_ibm_flow"
```

The model signatures in the checkpoint header distinguish laminar,
LES alone, LES with integral stress and LES with power-law stress.
Both stress closures write a separate cell-centered `Friction` payload
in the integrity manifest. The seed stores zero everywhere. Each
accepted step stores the nonnegative friction velocity of that step
on tag 1 only. The integral law reads it on the next advance. The
power law records the same observable without using its previous value.
The inlet slab, pressure, face fluxes, and velocity retain their usual
restart formats. A failed nonlinear solve or rejected trial has no
effect on the accepted fields or friction history.

## Evaluate a candidate

At startup, keep the seed velocity at valid IBM points and zero rejected
points. With LES alone use the original no-slip seed interpolation.
Freeze the eddy viscosity from the accepted velocity for both CN
endpoints. The filter width is the cube root of the cell volume and
the squared Smagorinsky constant is 0.01. Use zero eddy viscosity for
the ordinary stress on a regular/forced face. The modeled wall stress
uses the adjacent regular-cell value instead.

Compute the wall traction once from the accepted pressure, velocity
and friction history. Reuse that immutable field on every nonlinear
iteration. For each traction component with magnitude below 1e-9,
use the current ordinary traction. Add the difference between selected
and ordinary traction with unit weight after averaging the old and
trial RHS. The old endpoint has no wall correction. The production
solver never carries a fallback between candidates. The
[operator comparison](WALL_STRESS.md) measures the original SNES
cache effect separately.

VWiS `FSI.C` integrates molecular viscous stress and pressure over
the regular/forced interfaces. The CSV uses this convention. Modeled
stress enters the momentum equation and affects reported loads through
the resulting flow fields.

## Compare native trajectories

Generate a probe directory at each Reynolds number with the commands in
[the operator replay](WALL_STRESS.md), including the diagnostic SNES
absolute tolerance of 5e-12. Set `probe` to one of those directories and
repeat the following command with a fresh work directory at each Re.
Use `--ranks 4` on a four-rank MPI allocation.

```bash
python3 -B "$port/tests/legacy_replay/regular_wall_trajectory.py" \
    --exe "$build/avwis_ibm_flow" --ranks 1 --probe "$probe" --work "$run/trajectory"
```

The audit checks the common initial field and mask, the initial friction
update, the flow budgets and solver stopping criteria. It independently
integrates force and moment on each saved field at times 0 through
3 dt. Original load text is checked at its printed precision. The
final flow state is at 4 dt. Each result includes the three final
face-flux differences, pressure differences after centering on the
common regular cells and friction-velocity differences. For the first step
the audit also reconstructs the unprojected candidate by adding the
pressure correction back to each regular pair. It reuses the startup
traction and eddy viscosity measured by the native probe and evaluates
the equation independently in NumPy. This checks the production wall
weight directly. It also evaluates the residual with a deliberately
halved wall term as a negative control. The two
nonlinear residual definitions differ, so the full trajectory report
uses `DIAGNOSTIC_ONLY`.

## Evidence from the four-step cylinder

The CPU, MPI (four ranks) and CUDA runs at Re=100 and Re=10000
covered a physical time interval of 0.02.
The cell counts were 5792 regular, 144 forced and 208 solid. Both
models kept the same startup velocities at all 112 valid and 32
rejected points. The independent initial old RHS agreed exactly.
The first CN residual was at most 1.09e-13, below the prescribed
1e-12 solver tolerance. With half the intended weight it was between
2.02e-4 and 4.08e-3.

The table reports upper bounds on the measured absolute component
differences, rounded outward. Velocity, centered pressure, integrated
face flux and friction velocity refer to the final checkpoint.
Loads include force and moment components from the four observation
times shared by both programs.

| Re | Model | Velocity | Pressure | Flux | Friction velocity | Loads |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 100 | Both | 1.904e-5 | 8.418e-5 | 2.983e-7 | 1.449e-6 | 7.323e-5 |
| 10000 | Integral | 7.522e-9 | 4.894e-8 | 1.231e-10 | 6.472e-8 | 2.407e-8 |
| 10000 | Power | 7.976e-9 | 4.844e-8 | 1.278e-10 | 2.504e-10 | 2.520e-8 |

These differences include the native residual's mutable cache and
the different nonlinear solvers. The operator checks use separate
acceptance tolerances.
Use the independent residual and the matched-input operator replay
to assess the implementation. Convergence of this short calculation
alone cannot validate a turbine, a moving wall or a physical stress
prediction at high Reynolds number.
