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
  not set the moving-wall velocity in the AMReX driver.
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
| `-rotdir` | VWiS defaults to 1. AMReX `ibm.rfsi=1` requires `ibm.rotdir=0/1/2` for x/y/z. The prescribed `ibm.rotor_omega` driver uses x. |
| `-x_c,-y_c,-z_c` and `-x_r,-y_r,-z_r` | The fresh native geometry uses the first triplet. Restart switches to the second. The native force routine uses the second for moments. Set both equal to `ibm.moment_center` in a paired run. |
| `-d_prescribed_rotation,-angvel,-ti_lastsave,-rs_fsi` | Prescribing the rate is on by default and `angvel` defaults to zero. The time offset enters the geometry even for torque-driven runs. AMReX `rfsi` advances both pose and wall speed using the solved angular state. |
| `-Mx_a,-My_a,-Mz_a` | The equation uses all three correct components. The legacy `ang_rfsi.dat` z column adds `Mx_applied`. For this fixture it prints 1.1 while the equation uses 1.6. |
| `-str`, `-str_tol` | The native angular convergence check reads the x pair for every axis and can overwrite its tolerance. The AMReX solver checks the active angular state against the trial load and commits history once. |

The harness calls the original functions directly. Its search counter
does not test actual IBM interpolation, and the three-body dispatch cases
use empty meshes. Agreement of the isolated methods does not establish
a coupled rotating-flow or turbine validation.
