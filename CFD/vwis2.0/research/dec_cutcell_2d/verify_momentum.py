"""Separate velocity transfer error from changes of the full-cell index set."""
import argparse
import csv
from pathlib import Path

from hybrid import check
from verify_transport import round_trip


def verify(exe, full):
    for n in ([16, 32] if full else [16]):
        for vortex, refinements in [(False, [1]), (True, [1, 2, 4] if full else [1])]:
            for factor in refinements:
                runs = []
                for incremental in (False, True):
                    rows = list(round_trip(exe, n, vortex, substeps=factor,
                                           incremental=incremental, budget=True))
                    runs.append(rows)
                    for previous, row in zip(rows, rows[1:]):
                        for axis in 'xy':
                            check(abs(previous['end_'+axis]-row['start_'+axis]) < 1.e-13,
                                  "relative momentum changed between steps")
                    print(n, vortex, factor, incremental, rows[-1]['velocity_rms'], flush=True)
                direct, updated = runs
                check(len(direct) == len(updated) == n//4*factor, "trajectory length")
                for a, b in zip(direct, updated):
                    check(all(a[k] == b[k] for k in ('donors', 'end_cells', 'entered', 'retired')),
                          "different geometry")
                # Both paths project exactly the same first prediction. Only
                # persistent cells may subsequently carry different velocities.
                check(direct[0]['entered_max'] == updated[0]['entered_max'], "first new cell")
                if vortex:
                    check(updated[-1]['velocity_rms'] < direct[-1]['velocity_rms'],
                          "no reduction in end velocity error")
                for label, records in zip(('full', 'increment'), runs):
                    for row in records:
                        yield dict(scheme=label, substeps=factor, **row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    rows = list(verify(args.exe.resolve(), args.full))
    if args.output:
        with args.output.open('x', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
