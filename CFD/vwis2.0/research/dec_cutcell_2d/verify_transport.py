"""Pass projected velocities between swept slabs of a translating cavity."""
import argparse
import csv
from pathlib import Path

import numpy as np

from hybrid import check, experiment
from verify_predictor import (CENTER, RADIUS, SPEED, STRENGTH, balancing_force,
                              convective_rate, envelope, rotate, trace_velocity)


def swirl(points):
    r = points-CENTER
    return STRENGTH*envelope(r)[:, None]**5*rotate(r)


def round_trip(exe, n, vortex):
    # Two straight legs, duration 0.05 each. The wall reverses at a slab
    # boundary. A spatially constant impulse reverses the uniform component.
    check(n >= 16 and n % 8 == 0, "grid must resolve each leg")
    leg = n//8
    dt = .05/leg
    h = 1/n
    check(RADIUS+.05*np.linalg.norm(SPEED)+h < .36*np.cos(np.pi/(4*n)),
          "vortex must remain clear of the wall")
    state = None
    first_keys = None
    previous = SPEED
    center = CENTER.copy()
    changes = 0
    for k in range(2*leg):
        speed = SPEED if k < leg else -SPEED
        old = set()

        def predict(centers, velocity, step):
            nonlocal first_keys
            keys = np.floor(centers*n).astype(int)
            ordered = list(map(tuple, keys))
            old.update(ordered)
            check(len(old) == len(ordered), "duplicate donor")
            if state is None:
                first_keys = old.copy()
                initial = np.broadcast_to(velocity, centers.shape).copy()
                if vortex:
                    initial += swirl(centers)
            else:
                check(old == state.keys(), "end/start donor mismatch")
                initial = np.array([state[key] for key in ordered]) + (velocity-previous)
            if vortex:
                # Outside the fully wet region the manufactured vortex is zero.
                # The exterior extension supplies only the convective stencil.
                grid = np.broadcast_to(velocity, (n, n, 2)).copy()
                idx = tuple(keys.T)
                grid[idx] = initial
                force = balancing_force(centers, velocity) - convective_rate(grid, h)[idx]
            else:
                x, y = centers.T
                force = -np.column_stack((2*x+y, 2*y+x))
            return trace_velocity(centers, initial+step*force, h, 2)

        result = experiment(exe, n, center, speed*dt, 3 if vortex else 2, dt,
                            predictor=predict, potential_scale=dt, return_velocity=True)
        state = result.pop('velocity')
        check(np.isfinite(list(result.values())).all(), "nonfinite projection")
        check(result['jump'] < 1e-10 and result['balance'] < 1e-9 and
              result['gcl'] < 1e-10 and result['linear'] < 1e-10, "slab balance")
        entered = state.keys()-old
        retired = old-state.keys()
        changes += len(entered)
        points = (np.array(list(state))+.5)*h
        exact = speed + (swirl(points) if vortex else 0.)
        errors = np.array(list(state.values()))-exact
        rms = float(np.sqrt(np.mean(errors**2)))
        peak = float(np.max(abs(errors)))
        check(np.isfinite(peak) and (vortex or peak < 1e-9), "uniform state drift")
        if vortex:
            check(1.e-10 < rms < .05, "vortex transport error")
        fresh = max((np.max(abs(state[key]-speed)) for key in entered), default=0.)
        if entered and vortex:
            check(np.max(abs(swirl((np.array(list(entered))+.5)*h))) == 0,
                  "new donor enters compact support")
        center += speed*dt
        previous = speed
        yield dict(case='vortex' if vortex else 'uniform', n=n, step=k+1, dt=dt,
                   donors=len(old), end_cells=len(state), entered=len(entered), retired=len(retired),
                   velocity_rms=rms, velocity_max=peak, entered_max=fresh, balance=result['balance'],
                   gcl=result['gcl'], jump=result['jump'])
    check(changes > 0 and state.keys() == first_keys and
          np.max(abs(center-CENTER)) < 1e-14, "round trip geometry")


def verify(exe, full):
    previous = None
    for n in ([16, 32, 64] if full else [16]):
        for vortex in (False, True):
            records = list(round_trip(exe, n, vortex))
            print(records[-1], flush=True)
            if vortex:
                final = records[-1]['velocity_rms']
                if previous is not None:
                    check(final < previous, "vortex refinement")
                previous = final
            yield from records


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
