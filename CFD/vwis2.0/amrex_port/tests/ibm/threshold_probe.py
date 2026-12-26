"""Separate geometry and pressure contributions at an isolated mask transition."""
import argparse
import csv
import math
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, run
from load_audit import require
from face_budget import check_budget
from mask_threshold import first_transition, pair


COLUMNS = ('persistent', 'steps', 'step', 'revealed', 'revealed_speed_max',
           'forced_flux_gap', 'initial_divergence_gap', 'field', 'sampling', 'total')


def measure(exe, probe, root, full, budgets, faces):
    threshold = first_transition()
    for persistent in (False, True):
        work = root / ('increment' if persistent else 'default')
        work.mkdir()
        run([sys.executable, '-B', str(CASES/'make_cylinder.py'), 'cylinder.ucd'], work, 'surface')
        for steps in ((64, 128, 256) if full else (64,)):
            control = pair(exe, work, steps, threshold, 1e-7, persistent)
            label = f'probe-{steps}'
            run([str(probe), f'threshold={threshold}', f'steps={steps}',
                 f'persistent={int(persistent)}', 'split_flux=1'], work, label)
            lines = (work/f'{label}.log').read_text().splitlines()
            rows = [line.split(',')[1:] for line in lines if line.startswith('probe,')]
            require(len(rows) == 3, 'need three probe snapshots')
            totals, records = check_budget(lines, rows, int(persistent), steps, threshold)
            budgets.extend(totals)
            faces.extend(records)
            for i, (row, phase) in enumerate(zip(rows, ('before', 'at_turn', 'after'))):
                require(len(row) == len(COLUMNS) and all(math.isfinite(float(x)) for x in row),
                        'bad probe output')
                require(list(map(int, row[:4])) == [int(persistent), steps, steps//4+i-1, 8 if i == 1 else 0],
                        'wrong phase or mask')
                speed, flux, divergence, field, sampling, total = map(float, row[4:])
                require((speed > 0 if i == 1 else speed == 0) and flux >= 0 and divergence >= 0,
                        'invalid local diagnostics')
                require(abs(field+sampling-total) < 1e-13, 'load split')
                require(abs(total-control['pressure_force_y'][phase]) < 1e-9,
                        'probe disagrees with independent application run')
                yield row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    root = Path(tempfile.mkdtemp(prefix='ibm-switch-', dir=args.work_root.resolve()))
    print(root, flush=True)
    budgets, faces = [], []
    rows = list(measure(args.exe.resolve(), args.probe.resolve(), root, args.full, budgets, faces))
    for name, data in [('pressure_budget', budgets), ('switch_faces', faces)]:
        with (root/(name+'.csv')).open('x', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    with (root/'pressure_split.csv').open('x', newline='') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(COLUMNS)
        writer.writerows(rows)
