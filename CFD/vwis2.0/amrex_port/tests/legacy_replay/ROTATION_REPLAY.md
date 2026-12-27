# Rotation method replay

The rotating-node test measures how VWiS couples a moment to an angular
state and how it moves the surface. It runs without a flow solve. Set
`source` to the directory containing the original `vwis2.0` and `port`
to the AMReX port under test. Use a new output directory.

```sh
python3 -B "$port/tests/legacy_replay/rotation_replay.py" \
  --source "$source" --work "$job/rotation" --cxx "$CXX"
```

The script extracts `FSI::CalculateRotation`, `CalculateFSIRotation`,
`ElementMoveFSIRotation`, `RotateXYZ` and `CopyLastStep`, the original
structure types, and the AMReX `WallField`. The C++ harness uses the actual
`Rotor`, `Pose`, `advance_shaft` and `structure_trial` definitions. A
single-rank stand-in records the search calls and the two mask clears.
The PETSc logger writes to the real `ang_rfsi.dat` through stdio. The
harness defines the inactive angular scratch slots as zero and supplies
the missing return from `CopyLastStep`. See `adaptations.patch` and the
source hashes in `rotation.json`.

## What the comparisons measure

The grid and the surface use the same Cartesian frame. The fixture is
an oblique triangle around a nonzero center. Each coordinate axis is
tested at two step indices, with positive and negative prescribed rates,
a restart flag, and two torque-driven states with different input rates.
The history shift is explicit and single-body. `rotation.csv` separates
the solved angle and speed, the stored pair and the actual node angle.
The test covers the three vertices, inverse pose, face normal, area,
centroid, velocity at the nodes and startup velocity history.

* `angle_error` compares the angular equation and stored-state selection
  at identical numerical moment inputs. VWiS averages the current and
  previous moments, then adds the matching external moment once. Only x
  has damping. `red_vel` is absent from this equation. The optional
  internal relaxation is off here. See `structure_replay.py` for its
  separate measurements and the legacy stopping predicate.
* `fixed_rate_pose_error` compares VWiS positions against right-handed
  motion at constant input rate. `state_to_node_gap` instead uses the
  stored state. In `RotateXYZ`, all three branches replace the supplied
  angle with `angvel * dt * (ti + ti_lastsave)`. When prescribed rotation
  is off and `angvel=0`, VWiS can store changing angles while the nodes
  remain fixed. The same mismatch is possible on a prescribed restart
  at `ti=tistart`. The test exercises the first-step branch with the
  restart flag set, without loading a native flow checkpoint.
* `velocity_gap` compares the native node velocity with the analytical
  `omega × (x - center)` at the stored angle. The native centered
  difference has the scale `sin(theta)/theta` at the input-rate pose,
  with `theta=angvel*dt`. The initial `uold` uses the previous pose and
  `sin(1e-6*theta)/theta` because its denominator remains `2*dt`.
  `sinc_error` and `old_sinc_error` check those two identities. They do
  not change the default AMReX wall velocity. The opt-in
  `ibm.rotor_kinematics=vwis` uses the centered difference for the
  current wall. It does not reproduce the native startup history.
* `vwis_pose_error` and `vwis_wall_error` compare the production pose
  and wall field directly to the three vertices from the original code.
  These comparisons use the prescribed rate even in the cases that expose
  a discrepancy between the native stored state and the moving mesh.
* `opposite_moment_omega_gap` flips both fluid moments and leaves the
  external moment unchanged. This isolates a sign error from a change in
  time level. When replaying a recorded legacy grid-face moment, use
  `native_raw_moment_*` for the native equation. The AMReX motion solver
  uses right-handed physical moments. The signed external moment follows
  its axis and is independent of the grid-face convention.

## Native options and migration limits

| Native input | Observed behavior and AMReX interpretation |
| --- | --- |
| `-rfsi`, `-rfsi_noIBsearch` | The legacy step returns before moving any nodes unless the first flag is enabled and the second is disabled. The AMReX rotor updates its search geometry. |
| `-body`, `-rbody` | The legacy loop clears both masks, selects body 0 even when the rotating count is zero and selects subsequent bodies by index. The AMReX application configures each body separately. |
| `-rotdir` | VWiS defaults to 1. AMReX `ibm.rfsi=1` requires `ibm.rotdir=0/1/2` for x/y/z. The prescribed `ibm.rotor_omega` driver accepts the same selector and defaults to x. |
| `-x_c,-y_c,-z_c` and `-x_r,-y_r,-z_r` | The fresh native geometry uses the first triplet. Restart switches to the second. The native force routine uses the second for moments. Set both equal to `ibm.moment_center` in a paired run. |
| `-d_prescribed_rotation,-angvel,-ti_lastsave,-rs_fsi` | Prescribing the rate is on by default and `angvel` defaults to zero. The time offset enters the geometry even for torque-driven runs. AMReX `rfsi` advances both pose and wall speed using the solved angular state. |
| `-Mx_a,-My_a,-Mz_a` | The equation uses all three correct components. The legacy `ang_rfsi.dat` z column adds `Mx_applied`. For this fixture it prints 1.1 while the equation uses 1.6. |
| `-str`, `-str_tol` | The native angular convergence check reads the x pair for every axis and can overwrite its tolerance. The AMReX solver checks the active angular state against the trial load and commits history once. |

The harness calls the original functions directly. Its search counter
does not test actual IBM interpolation, and the three-body dispatch cases
use empty meshes. Agreement of the isolated methods does not establish
a coupled rotating-flow or turbine validation.

## Replay accepted shaft loads

Repeat `--shaft-history PATH` to feed a complete `surface-*.csv` or
`reaction-*.csv` from the trapezoidal starts into the original x-axis
equation. Each file has 144 or 288 steps to time 0.36 with the shaft held
through time 0.10. The fixture uses inertia 0.2 and generator damping
0.02, corresponding to native `mu_s=5` and `damp=0.05`. Input moments
are the two measured fluid values on successive accepted rows and the
signed applied moment on the current row.

Each replay starts at the preceding accepted angle and rate. The test
bounds the one-step difference using the unrelaxed residual and checks
its sign. The recorded reaction is already a step average. This test
checks only the angular equation for the supplied loads. The original
fluid solver does not run. See the per-file errors in `rotation.json`.

## AMReX prescribed speed

Set `ibm.rotor_angle=0` and choose `ibm.rotor_kinematics=indexed` or
`vwis` to compute the same angle at each absolute step. Both add
`ibm.rotor_step_offset` to the step index. The former uses the prescribed
instantaneous rate at the wall. The latter supplies the centered
difference rate. Both report `rotor_wall_omega` separately from the
prescribed shaft rate. The default `analytic` adds angular increments to
the previous angle and retains its existing output and restart format.

The prescribed shaft and load-driven FSI modes share one rigid pose and
wall field. Set `ibm.rotor_omega` for a prescribed angular speed. The
alternative `ibm.rfsi=1` takes `ibm.initial_omega` and advances it with
the measured and applied moments. The two inputs are mutually exclusive.

In a new working directory, rotate the non-axisymmetric blade mesh about
a fixed y-axis with a nonzero pivot.

```sh
python3 -B "$port/cases/ibm/make_rotor.py" rotor.ucd
"$build/avwis_ibm_flow" "$port/cases/ibm/rotor.in" \
  ibm.rotdir=1 ibm.rotor_omega=0.5 ibm.rotor_angle=0.07 \
  "ibm.moment_center=0.035 -0.023 0.017" ibm.reference_area=1.7 \
  ibm.steps=3 ibm.output=y.csv
```

The reference surface and pivot translate together by `ibm.offset`. At
physical time t the pose uses the right-handed angle
`rotor_angle + t * rotor_omega`. The wall field uses the signed
analytical angular velocity. The torque is the selected component of the
pressure plus viscous moment about the shifted pivot. The initial angle
is measured in radians and the speed in radians per unit time.

* Axis 0 retains the former x-axis convention, including the swept disk
  area check, x-axis turbine columns, generator options and old checkpoint
  signature. Both the omitted selector and explicit `ibm.rotdir=0` select
  this path.
* Axes 1 and 2 add only `rotor_angle`, `rotor_omega` and respectively
  `torque_y` or `torque_z` to the ordinary load report. The input
  `reference_area` must be positive and normalizes Cartesian x drag and y
  lift. It need not equal the swept disk area. These runs still enforce a
  positive swept radius, transverse clearance and tip motion of at most
  one cell per step. The driver rejects `rotor_inertia`,
  `generator_damping` and `rotor_hold_steps` for these axes. The inlet is
  along x, so the shaft is transverse to the inflow and turbine efficiency
  coefficients are omitted.

The `avwis_ibm_prescribed_axis` test compares rotation of the original
mesh with independently pre-rotated UCD nodes, exercises different block
layouts on restart and checks incompatible axes, pivots and options.
To test old x-axis checkpoints in both directions, use a build that
predates the new selector.

```sh
python3 -B "$port/tests/ibm/prescribed_axis_audit.py" \
  --exe "$build/avwis_ibm_flow" --legacy-x-exe "$old/avwis_ibm_flow" \
  --work-root "$job"
```
