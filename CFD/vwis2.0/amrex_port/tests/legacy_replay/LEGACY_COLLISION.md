# Legacy cylinder collision diagnostic

`replay_legacy_collisions` in `AVWiSIBLegacyCollision.H` reproduces the
pair update in `FSI::CollisionDetectionOfCylinders` on a private copy of
the supplied states. Coordinates are the original VWiS axes. In the cylinder
replay the native x axis corresponds to the negative AMReX z direction.
The result lists the visited contacts and before/after second centers.
No fluid, geometry search or coupling code calls this procedure.

## Reproducing the comparison

Build and run the `avwis_ibm_legacy_collision` test with `BUILD_TESTING`
enabled, or run this command from the directory containing this file.
Supply a source root containing `vwis2.0` and a new work directory.

```sh
python3 -B collision_replay.py --source "$source" --work "$job/collision" --cxx "$CXX"
```

The script builds the independent unit test first. It then extracts the
original `FSInfo` declaration and the two unmodified methods for collision
and translation into the work directory. The standalone fixture provides
PETSc scalar aliases, a hook that records the ordered collision messages,
and one witness mesh vertex per body. That vertex starts at the stored
center and undergoes the same translation as every mesh vertex. The original
source tree stays read-only. `commands.json` records both builds, `results.csv`
contains the per-body values and `collision.json` records source hashes,
pair counts, center and mesh separations and unit-mass kinetic energies.

The comparison covers 18 cases. It checks the center, all three velocity
components, the unchanged displacement, mesh translation and pair order.
`MATCHED_NATIVE_METHODS` means agreement with the original arithmetic on
these inputs. It carries no claim of physical validity.

## Why the output must stay isolated

`FSI::CalculatePosition` first advances `S_new`, then runs pair detection
and finally translates nodes using `ElementMoveFSITranslation`.

1. **Stored coordinates.** The distance uses the stored centers before the
   displacement in `S_new` is applied. The initial constructor path assigns
   the same configured center to every body. A distinct mesh alone does not
   supply distinct collision centers. The cases `stale_far` and `stale_close`
   expose missed and spurious contact after displacement.
2. **Threshold and normal.** The trigger is a strict three-dimensional
   center distance `d < 1`. No radius, axis, mass, periodic image or time
   of impact enters the calculation. With `delta = center1 - center2` the
   direction is `n = (0, delta_y/d, delta_z/d)`. An axial offset can hide
   an overlap in the transverse plane. It also shortens the direction when
   a contact does trigger.
3. **Center sign.** The second center becomes `center1 + n`. With centers
   at y = 0 and 0.5, the stored second center jumps to y = -1. Both
   displacements stay unchanged, so the translated witness vertices remain
   0.5 apart. A correction to this stored center does not separate meshes.
4. **Velocity.** With equal axial positions the normal speeds are exchanged
   and each transverse tangent speed is retained. The code also exchanges
   normal speeds when the pair is separating. It clears both axial
   velocities. With an axial offset, transverse momentum is scaled by
   `|n|²` and transverse kinetic energy by `|n|⁴`. In `axial_offset` the
   transverse direction length is 0.8. The stored separation becomes 0.8
   and only 40.96% of transverse kinetic energy remains.
5. **Ordering.** Pairs are processed in increasing array order and each
   mutation immediately affects subsequent pairs. Swapping the input order
   can change the chosen center correction and the set of contacts. There
   is no repeated pass to ensure separation.

The diagnostic rejects nonfinite states, coincident centers, unrepresentable
distances or speeds and an active pair without any transverse direction.
It also checks for coincident centers created by earlier pair updates.
Those failure cases stay in the independent test to avoid a division by
zero or a degenerate normal in the original routine. The application still
rejects overlapping bodies and shared IBM forcing layers. This replay must
never be used as a clearance test or an instruction to accept a fluid step.
