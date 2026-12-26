# VWiS structural history tables

`src/ibm/AVWiSIBLegacyStructure.H` reads and writes the
`DATA_FSI%05d_%02d.dat` table from `FSI::WriteFSIOutput`.
The first index is the original time index and the second is the zero-based
body index. The widths are minima. Each body is selected once. This avoids
the second offset in the old `FSI::Restart` after `fsi = &d_fsi[ibi]`.

| Physical rows | Native values |
| --- | --- |
| 1 | `red_vel`, `damp`, `mu_s` |
| 2 | Reference center x, y, z |
| 3 | Structure input force x, y, z |
| 4 | Raw grid-face moment x, y, z |
| 5, 7, 9, 11, 13, 15 | Translation array indices 0 through 5 |
| 6, 8, 10, 12, 14, 16 | Rotation array indices 0 through 5 |

Translation and rotation each store pairs of coordinate and speed, in x,
y, z order. Rotation uses an angle in radians and its angular velocity.
Each of these twelve rows has four columns.

| Column | Translation | Rotation | Role in the old solver |
| --- | --- | --- | --- |
| 1 | `S_new` | `S_ang_n` | Latest structural state |
| 2 | `S_old` | `S_ang_o` | Previous coupling iteration |
| 3 | `S_real` | `S_ang_r` | Prior accepted physical state when correctly advanced |
| 4 | `S_realm1` | `S_ang_rm1` | Older physical state |

The stream reader checks row sizes, finite numbers and trailing content.
The writer uses round-trip precision in the same layout. A numerical round
trip preserves all 60 doubles. The original output uses six digits after
the decimal point in scientific notation, so the text may change. A single
file cannot recover any digits already lost on output.

## Converting one body

```cpp
using namespace avwis::ibm;
auto const table = read_legacy_structure(directory, time_index, body_index);
auto const axes = LegacyFrame::cylinder;
auto view = legacy_structure_view(table, axes, -1);
auto const& accepted = view.history.accepted;
auto const& previous = view.history.previous;
auto const copy = update_legacy_structure(table, view, axes, -1);
write_legacy_structure(output_stream, copy);
```

Use `LegacyFrame::same_axes` when both solvers share coordinates. For the
cylinder replay `LegacyFrame::cylinder` maps native `(I,J,K)` to AMReX
`(K,J,-I)`. Pass the native rotation axis 0, 1 or 2, or -1 to omit angular
motion. The cylinder maps native axis 0 to AMReX axis 2 with negated angle
and speed. Angles are not wrapped. The selected axis and frame define the
state conversion only. Any future structural solve must also check the
axis-dependent damping convention and all externally prescribed moments.

The view follows the shift in `FSI::Restart`. The accepted state takes
column 1 and the previous state takes column 3. The table retains all
columns, including unselected angular components. Updating a table requires
the original table so that the coupling iterate, older physical state,
unselected rotation channels and model parameters survive translation.

VWiS writes the force **after** applying `2/A` on axes where the projected
area exceeds `1e-6`. `view.structure_force` rotates that input without
another scaling. The file contains no per-axis areas. Reconstruction of
integrated forces requires a separate record of the matching areas.
`history.previous_moment` uses the right-hand moment about the reference
center. This is minus the rotated raw grid-face moment in `FSI.C`. The
geometric rotation of angle and speed uses only the coordinate transform.

## What can be checked

Build `avwis_ibm_legacy_structure` with tests enabled. Run it without
arguments for the manufactured test, or give a directory, number of files
starting at index zero and body index for an additional format check.

```sh
"$build/avwis_ibm_legacy_structure" "$native" 4 0
```

The optional probe prints translational diagnostics in the cylinder frame.
For consecutive outputs, `legacy_history_defect` reports the maximum
absolute difference between the preceding file's column 1 and this file's
column 3 on all selected channels. The original `main.C` advances fluid and
IBM histories without calling `FSI::CopyLastStep`. Consequently a real
table may contain a stale third column. The converter exposes this defect
and does not infer missing states. Check convergence in the native solver
logs separately. A valid table from a failed run supports format tests only.

These files contain no mesh, pressure, velocity, face-flux or coupled
checkpoint metadata. Keep the joint AMReX checkpoint and its matching
configuration for a driver restart. No standalone structure table is
accepted as `ibm.restart`.
