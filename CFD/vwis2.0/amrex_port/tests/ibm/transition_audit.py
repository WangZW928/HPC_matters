"""Localize load increments around mask changes in the oscillating cylinder."""
import argparse
import json
import math
from pathlib import Path

from cylinder_audit import AMPLITUDE, H, NX, NY, NZ, PERIOD, polygon_mask
from load_audit import read_history, require


def increment_stats(values, active):
    """Include the increment into and out of a changed state exactly once."""
    require(len(values) == len(active)+1 and active, "misaligned events")
    jumps = [b-a for a, b in zip(values, values[1:])]
    total = math.fsum(x*x for x in jumps)
    selected = math.fsum(x*x for x, flag in zip(jumps, active) if flag)
    return dict(peak=max(map(abs, jumps)), near_fraction=selected/total if total else None)


def verify_motion(history, steps, amplitude):
    # Check reported counts against the polygon, including swaps at
    # constant solid count. The motion repeats, so cache one cycle of masks.
    masks = {}
    previous = None
    changes = []
    for k, row in enumerate(history):
        phase = k % steps
        angle = math.tau*phase/steps
        shift = amplitude*math.sin(angle)
        speed = amplitude*(math.tau/PERIOD)*math.cos(angle)
        require(abs(row["time"]-k*PERIOD/steps) < 1e-12 and
                row['position_x'] == row['velocity_x'] == row['velocity_z'] == 0 and
                row['position_z'] == 0.25 and
                abs(row['position_y']-shift) < 1e-12 and abs(row['velocity_y']-speed) < 1e-11,
                f"unexpected time or cylinder trajectory at step {k}")
        if phase not in masks:
            masks[phase] = polygon_mask(shift)[0]
        solid = masks[phase]
        covered = len(solid-previous)*NZ if previous is not None else 0
        revealed = len(previous-solid)*NZ if previous is not None else 0
        require(row['solid'] == len(solid)*NZ and row['newly_covered'] == covered and
                row['newly_revealed'] == revealed, f"mask change mismatch at step {k}")
        changes.append(covered + revealed > 0)
        previous = solid

    return changes


def analyze(path, skip_cycles):
    history, times, cells = read_history(path)
    steps = round(PERIOD/times[1])
    require(cells == NX*NY*NZ and steps >= 16, "expected default cylinder grid and resolved period")
    cycles, remainder = divmod(len(history)-1, steps)
    require(not remainder and 0 <= skip_cycles < cycles, "need complete cycles after startup")
    changes = verify_motion(history, steps, AMPLITUDE)
    # Exclude the initialization impulse even when analyzing only one cycle.
    start = max(1, skip_cycles*steps)
    window = history[start:]
    active = [a or b for a, b in zip(changes[start:], changes[start+1:])]
    result = dict(steps_per_cycle=steps, first_step=start, last_step=len(history)-1,
                  intervals=len(active), near_intervals=sum(active), changed_steps=sum(changes[start+1:]),
                  mask_volume_range=H**3*(max(r['solid'] for r in window)-min(r['solid'] for r in window)))
    # For sinusoidal translation the position also tracks the phase of
    # the acceleration, up to a constant. It is a smooth control signal.
    for field in ('pressure_force_y', 'viscous_force_y', 'position_y', 'Cl', 'Cd', 'initial_divergence'):
        result[field] = increment_stats([row[field] for row in window], active)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='+', type=Path)
    parser.add_argument('--skip-cycles', type=int, default=1)
    args = parser.parse_args()
    print(json.dumps([analyze(path, args.skip_cycles) for path in args.csv], indent=2, allow_nan=False))
