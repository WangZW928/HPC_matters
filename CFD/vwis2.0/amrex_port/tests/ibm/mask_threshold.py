"""Straddle the first cylinder mask transition at a prescribed turning point."""
import argparse
import json
from pathlib import Path
import sys

from cylinder_audit import CASES, PERIOD, polygon_mask, run
from load_audit import read_history, require
from transition_audit import verify_motion


def first_transition():
    # On the default grid the first crossing occurs before a shift of 0.03.
    initial = polygon_mask(0)[0]
    low, high = 0., 0.03
    require(polygon_mask(high)[0] != initial, "no transition in bracket")
    for _ in range(44):
        mid = (low+high)/2
        if polygon_mask(mid)[0] == initial:
            low = mid
        else:
            high = mid
    return (low+high)/2


def pair(exe, work, steps, threshold, offset, persistent=False):
    dt = PERIOD/steps
    turn = steps//4
    histories = []
    for sign in (-1, 1):
        amplitude = threshold+sign*offset
        name = f"m{steps}-{offset}-{sign}"
        run([str(exe), str(CASES/"oscillating_cylinder.in"), f"ibm.dt={dt}",
             f"ibm.steps={turn+1}", f"ibm.motion_amplitude=0 {amplitude} 0",
             f"ibm.output={name}.csv"] + (["ibm.persistent_increment=1"] if persistent else []),
            work, name)
        history, _, _ = read_history(work/f"{name}.csv")
        require(len(history) == turn+2, "incomplete trajectory")
        changes = verify_motion(history, steps, amplitude)
        expected = [turn, turn+1] if sign > 0 else []
        require([i for i, changed in enumerate(changes) if changed] == expected,
                "expected an isolated switch and return only above threshold")
        histories.append(history)

    low, high = histories
    result = dict(steps=steps, dt=dt, offset=offset, turn=turn,
                  revealed=high[turn]['newly_revealed'], covered=high[turn]['newly_covered'],
                  max_divergence=max(r['divergence'] for series in histories for r in series))
    for field in ('Cl', 'Cd', 'pressure_force_y', 'viscous_force_y', 'initial_divergence'):
        delta = [b[field]-a[field] for a, b in zip(low, high)]
        result[field] = dict(before=delta[turn-1], at_turn=delta[turn], after=delta[turn+1],
                             impulse=dt*(delta[turn]+delta[turn+1]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True, help='new output directory')
    parser.add_argument('--persistent-increment', action='store_true')
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir()
    run([sys.executable, '-B', str(CASES/'make_cylinder.py'), 'cylinder.ucd'], work, 'surface')
    threshold = first_transition()
    results = []
    for steps in (64, 128, 256):
        for offset in (1e-6, 1e-7):
            row = pair(args.exe.resolve(), work, steps, threshold, offset, args.persistent_increment)
            print(steps, offset, row['Cl'], flush=True)
            results.append(row)
    with (work/'threshold.json').open('x') as out:
        json.dump(dict(threshold=threshold, persistent_increment=args.persistent_increment,
                       results=results), out, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
