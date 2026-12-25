"""Reproduce static, translating and reversing pressure projections."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
from hybrid import check, experiment


def run(exe, full):
    origin = np.array([0.503, 0.497])
    velocity = np.array([0.71, 0.34])
    for case, speed in [('fixed', velocity*0), ('moving', velocity)]:
        previous = None
        for n in ([16, 32, 64, 128] if full else [16, 32]):
            dt = 0.8/n
            row = experiment(exe, n, origin, dt*speed, 3, dt)
            if previous:
                for name in ['p_l2', 'q_hodge', 'diagonal_q']:
                    rate = math.log2(previous[name]/row[name])
                    print(case, n, name, f'{rate:.4f}')
                    check(rate > 0, "refinement")
            check(row['q_hodge'] < row['diagonal_q'], "two-point comparison")
            low = experiment(exe, n, origin, dt*speed, 3, dt, order=1)
            check(low['dofs'] == row['dofs'], "trace mismatch")
            check(abs(low['diagonal_q']-row['diagonal_q']) < 1e-12, "baseline mismatch")
            yield dict(case=case, step=0, **low)
            previous = row
            yield dict(case=case, step=0, **row)

    # Prescribe a closed path. Each slab receives independent manufactured data.
    center = origin.copy()
    increments = [velocity, velocity, -velocity, -velocity]
    for step, speed in enumerate(increments):
        dt = 1/16
        shift = dt*speed
        row = experiment(exe, 24, center, shift, 2, dt)
        check(max(row['p_l2'], row['q_hodge']) < 1e-9, "quadratic reproduction")
        yield dict(case="reverse", step=step, **row)
        center += shift
    check(np.linalg.norm(center-origin) < 1e-14, "path")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('exe', type=Path)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    records = []
    for row in run(args.exe.resolve(), args.full):
        check(all(math.isfinite(x) for k, x in row.items() if k != 'case'), "finite")
        check(row['patch'] < 1e-7 and row['linear'] < 1e-10, "operator")
        check(row['jump'] < 1e-10 and row['balance'] < 1e-9, "local balance")
        check(max(row['gcl'], row['uniform_change']) < 1e-10, "uniform translation")
        if row['case'] != 'fixed':
            check(row['omitted'] > 0.01, "negative control")
        records.append(row)
    if args.output:
        with args.output.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)


if __name__ == '__main__':
    main()
