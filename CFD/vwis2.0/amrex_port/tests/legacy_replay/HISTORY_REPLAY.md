# Recorded-load structure replay

`history_replay.py` audits the four-step translating-cylinder experiment using
the recorded native structure inputs. Supply the directories produced by
`native_fsi.py` for the weak `-str 1` and strong `-str 4` configurations,
and the corresponding file produced by `native_fsi_compare.py`. The source
root contains `vwis2.0`. The work directory must be new.

```sh
python3 -B history_replay.py --source "$source" \
  --weak "$job/fsi-1_default" --strong "$job/fsi-4_1e-11" \
  --comparison "$paired/comparison.json" --work "$job/history" --cxx "$CXX"
```

Both native fluid audits must report `NATIVE_SOLVES_VERIFIED`. The script
cross-checks every recorded `F_z`, displacement and speed with the original
log and the force table. On steps with an output table it checks all four
translation time levels against `DATA_FSI`. Native z points along AMReX x.
The values in `Force_Coeff_SI00_0.dat` are already structure inputs. No
further force scaling is applied.

## Replaying the state updates

The isolated C++ harness uses `FSI::CopyToOld`, `FSI::CalculateFSIPosition`,
`FSI::CopyLastStep` and `StructSolver::CheckConvergence` extracted from the
native sources. An explicit return at the end of the original non-void
`CopyLastStep` is the only edit to the methods. The work directory contains
the extracted code and a patch. The source check includes the initial `data->CopyLastStep()` before the
time loop and the two calls on `data` and `ibm` inside it. The replay keeps
the original 23 sweeps
and the parameter values for this case. It reads the true number of
iterations from the verified record and holds the force sequence fixed.

* The original trajectory follows the calls in `main.C`. `CopyToOld`
  stores the preceding coupling iterate, including the transition from
  the last iterate of one physical step to the first of the next. `S_real`
  and `S_realm1` remain at rest because the main loop omits the structural
  history shift.
* The second trajectory calls `CopyLastStep` after the last recorded
  iterate of each physical step. Each iteration within a step starts
  from the same pair of accepted physical levels. The corresponding
  `structure_trial` result in the port is checked at every iteration.
* The weak case ends at the iteration limit with no structural table.
  In the strong case the original translational predicate returns false
  for `si < 2`, then returns true when a component change **exceeds**
  `str_tol`. The replay checks this predicate against the original write
  markers. It reports the usual small-change test separately. The logged
  `d_str_max` is a running maximum across iterations and steps.

The native text is printed with six digits after the decimal point in
scientific notation. For the unshifted oscillator the response is linear in
the current force. Its unit-force response propagates half the last printed
force digit to the output. Half the last printed state digit and 64 binary
units in the last place complete the bound. A printed zero has an exact
zero input bound. The replay refuses an ambiguous threshold comparison.

## Reading the output

`history.json` stores the original checks and both histories per iteration,
plus one `steps` entry for each physical step. The `x` and `speed` objects
each give four signed differences. Their sum is the measured AMReX value
minus the measured native value.

| Term | End value minus starting value |
| --- | --- |
| `text_rounding` | Replay of the printed native loads with the original time levels minus printed native state |
| `history` | Replay with physical history updates minus replay without them, holding the native loads fixed |
| `load_sequence` | Response to the measured AMReX loads minus response to the native loads, both advancing their own physical histories |
| `remaining` | Measured AMReX state minus the sequential structural response to the measured AMReX loads |

`local_amrex_gap` uses the measured AMReX physical history and the current
recorded load. This is checked against the independent structural defect in
`comparison.json`. It differs from `remaining`, which can accumulate prior
acceptance errors. Both the weak and strong AMReX force sequences use the
load time level already selected by the paired comparison.

The raw CSV files include the AMReX terminal force response for every
iteration as a computational convenience. Only physical-step endpoints
use that response in the JSON report. The native and shifted comparisons
retain the entire recorded per-iteration load sequence. No flow, new
fluid loads or moving geometry are computed. The history term measures the response under prescribed loads. A corrected
coupled solve would also have to update the fluid and recompute the loads.

## Four-step reference result

Run 1954581 used the native `fsi-1_default` and `fsi-4_1e-11` records
from 1954394 and the CPU `comparison.json` from 1954477. All four weak
and twelve strong observations passed. The largest absolute differences
from the native log were `5.730e-12` in position and `1.474e-9` in speed,
rounded upward. Each was within the bound from the printed force and state.
At equal force and time levels the maximum absolute difference between the
original structure function with explicit commits and the port was zero.

The native strong loop stopped at `si = 2` on every step. Its replayed final
iterate changes were `9.05419e-6`, `4.89604e-6`, `3.61871e-7` and
`8.97930e-8`. All exceed `str_tol = 1e-9`. The maximum absolute differences
between successive output files' new and real states were `5.448768e-3`,
`1.908520e-5` and `1.953742e-5`. Fluid convergence and the legacy write
flag do not establish structural convergence or continuity of the saved
time levels.

The following speed terms apply at the end of physical step 4. The order of
the prescribed-load substitutions matters for interpreting these terms.

| Quantity | Weak | Strong |
| --- | ---: | ---: |
| Measured AMReX minus native | 0.02206597451 | 0.004189467882 |
| Printed force and state rounding | −2.342994e-12 | 1.375880e-13 |
| Carry accepted history, same native loads | 0.007882385409 | 0.008083034881 |
| Replace native loads with measured AMReX loads | 0.01418358910 | −0.003893566904 |
| Remaining difference | 3.469447e-18 | −9.483391e-11 |

For the strong run, advancing history with native loads changes the final
replayed speed from `1.972490e-5` to `8.102760e-3`. Using the measured
AMReX loads with that update rule gives `4.209193e-3`. The opposing signs
of these two terms partially cancel in the overall speed difference.
