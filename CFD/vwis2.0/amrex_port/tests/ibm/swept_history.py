"""Moving-cylinder Euler patch with a translating annular vortex and pressure history."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from cylinder_audit import AMPLITUDE, H, NX, NY, PERIOD, RADIUS, SIDES, SPAN
from load_audit import require
from mask_threshold import first_transition
from swept_cylinder import columns, solid_areas
from swept_projection import (LEFT, RIGHT, VERTICAL_FLOW, net, poisson, surface_force,
                              weights)

AREA = .5*SIDES*RADIUS**2*math.sin(math.tau/SIDES)
SPLIT = (NX-1)*NY
R0, R1 = .75, 1.6


def vortex(shift, omega):
    """Exact face mean relative velocity from streamfunction differences."""
    x = (np.arange(NX+1)*H-2.)[None, :]
    y = (np.arange(NY+1)*H-2.-shift)[:, None]
    width = R1**2-R0**2
    t = np.clip((x*x+y*y-R0**2)/width, 0., 1.)
    # d psi / dr = omega*r*16*t^2*(1-t)^2 on the annulus.
    psi = 8*omega*width*t**3*(1/3-t/2+t*t/5)
    return np.concatenate([-np.diff(psi, axis=0)[:, 1:-1].ravel(),
                           np.diff(psi, axis=1)[1:-1, :].ravel()])/H


def advection(relative, speed):
    """Centered MAC predictor. The outer boundary translates with the body."""
    u = np.pad(relative[:SPLIT].reshape(NY, NX-1), ((1, 1), (1, 1)))
    v = np.pad(relative[SPLIT:].reshape(NY-1, NX), ((1, 1), (1, 1)))+speed
    v_at_u = .25*(v[1:, 1:]+v[1:, :-1]+v[:-1, 1:]+v[:-1, :-1])
    u_at_v = .25*(u[1:, 1:]+u[1:, :-1]+u[:-1, 1:]+u[:-1, :-1])
    ax = (u[1:-1, 1:-1]*(u[1:-1, 2:]-u[1:-1, :-2])
          + v_at_u[:, 1:-1]*(u[2:, 1:-1]-u[:-2, 1:-1]))
    ay = (u_at_v[1:-1, :]*(v[1:-1, 2:]-v[1:-1, :-2])
          + v[1:-1, 1:-1]*(v[2:, 1:-1]-v[:-2, 1:-1]))
    return np.concatenate([ax.ravel(), ay.ravel()])/(2*H)


def project(w, change, outer, predictor, pressure, dt):
    # Both terms use the same current aperture, also on newly opened faces.
    qstar = dt*H*w*predictor
    provisional = qstar+dt**2*w*(pressure[LEFT]-pressure[RIGHT])
    phi, wet, count = poisson(w, -(change+outer+net(provisional))/dt**2)
    p = pressure+phi
    p[~wet] = 0.
    p[wet] -= p[wet].mean()
    accepted = provisional+dt**2*w*(phi[LEFT]-phi[RIGHT])
    residual = np.max(abs(change+outer+net(accepted)))/H**2
    require(residual < 1.e-10 and np.isfinite(p).all(), 'incremental swept projection')
    return p, wet, accepted, residual, count


def trajectory(steps, amplitude, cycles, omega, *, turn_only=False, heun=False):
    dt = PERIOD/steps
    polygons = columns()
    relative = vortex(0., omega)
    pressure = np.zeros(NX*NY)
    speed = amplitude*math.sin(math.tau/steps)/dt
    old = solid_areas(polygons, 0.)
    start = 0.
    turn = steps//4
    for k in range(1, (turn+1 if turn_only else cycles*steps)+1):
        end = amplitude*math.sin(math.tau*(k % steps)/steps)
        w = weights(polygons, start, end)
        new = solid_areas(polygons, end)
        change = np.zeros_like(pressure)
        for i, j in old:
            change[j*NX+i] = old[i, j]-new[i, j]
        next_speed = (end-start)/dt
        outer = np.zeros_like(change)
        outer[:NX], outer[-NX:] = -H*(end-start), H*(end-start)
        convective = advection(relative, speed)
        predictor = relative+speed*VERTICAL_FLOW-dt*convective
        p, wet, q, residual, iterations = project(w, change, outer, predictor, pressure, dt)
        if heun:
            # Project the Euler stage first. Re-evaluate advection on those
            # faces and correct the original predictor, with the same geometry
            # and old pressure. Only the second solution enters the history.
            stage = q/(dt*H)-w*next_speed*VERTICAL_FLOW
            second = advection(stage, next_speed)
            predictor = relative+speed*VERTICAL_FLOW-.5*dt*(convective+second)
            p, wet, q, final_residual, additional = project(
                w, change, outer, predictor, pressure, dt)
            residual = max(residual, final_residual)
            iterations += additional
        # Check a fresh total-pressure solve at a reversal, a return, and
        # the periodic seam. Keep the accepted state for the next step.
        dp = dq = 0.
        control = k % steps in (0, turn, turn+1)
        if control:
            direct, _, q0, _, _ = project(w, change, outer, predictor, np.zeros_like(p), dt)
            dp = np.max(abs(p-direct))
            dq = np.max(abs(q-q0))/H**2
            require(dp < 1.e-6 and dq < 1.e-10, 'pressure history changes total solution')
        # Carry open-area-weighted relative velocity on the full face.
        # A covered face stores zero and a tiny aperture is never a divisor.
        relative = q/(dt*H)-w*next_speed*VERTICAL_FLOW
        acceleration = (next_speed-speed)/dt
        _, force = surface_force(p, wet, w, .5*(start+end))
        expected = acceleration*SPAN*AREA
        error = np.max(abs(force-[0., expected]))
        velocity_rms = np.sqrt(np.mean((relative-vortex(end, omega))**2))
        require(np.isfinite(velocity_rms) and np.isfinite(error), 'nonfinite history')
        yield dict(method='heun' if heun else 'euler', steps=steps, amplitude=amplitude,
                   omega=omega, step=k,
                   wet=int(wet.sum()), iterations=iterations, residual=residual,
                   convection=np.max(abs(convective)), velocity_rms=velocity_rms,
                   force_x=force[0], force_y=force[1], expected_y=expected,
                   force_error=error, control=int(control), dp=dp, dq=dq)
        old, start, speed, pressure = new, end, next_speed, p


def summarize(name, cycle, rows):
    require(all(np.isfinite(list(r.values())[1:]).all() for r in rows), 'nonfinite series')
    last = rows[-1]
    return dict(case=name, steps=last['steps'], amplitude=last['amplitude'], cycle=cycle,
                samples=len(rows), controls=sum(r['control'] for r in rows),
                peak_velocity_rms=max(r['velocity_rms'] for r in rows),
                final_velocity_rms=last['velocity_rms'],
                max_force_error=max(r['force_error'] for r in rows),
                force_y=last['force_y'], expected_y=last['expected_y'],
                **{key: max(r[key] for r in rows) for key in ('residual', 'convection', 'dp', 'dq')})


def verify(steps, cycles):
    uniform = list(trajectory(steps, AMPLITUDE, 1, 0.))
    reference = summarize('uniform', 1, uniform)
    require(reference['peak_velocity_rms'] < 1.e-10 and reference['max_force_error'] < 1.e-8,
            'accelerating translation')
    yield reference, uniform
    threshold = first_transition()
    for offset in (1.e-6, 1.e-7):
        pair = []
        for sign in (-1, 1):
            series = list(trajectory(steps, threshold+sign*offset, 1, .35, turn_only=True, heun=True))
            pair.append(series)
            # Retain both the turning step and the first step back.
            yield summarize('turn', 1, series[:-1]), series[:-1]
            yield summarize('return', 1, series[-1:]), series[-1:]
        for low, high in zip(pair[0][-2:], pair[1][-2:]):
            expected = high['expected_y']-low['expected_y']
            require(abs(high['force_y']-low['force_y']-expected) < .01*abs(expected),
                    'threshold force discontinuity')

    for heun in (False, True):
        rows = []
        for row in trajectory(steps, AMPLITUDE, cycles, .35, heun=heun):
            rows.append(row)
            if row['step'] % steps:
                continue
            result = summarize(row['method'], row['step']//steps, rows)
            require(result['controls'] == 3 and result['convection'] > 1.
                    and result['peak_velocity_rms'] < .1 and result['max_force_error'] < .05,
                    'vortex history')
            yield result, rows
            rows = []


def write_csv(path, rows):
    with path.open('x', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, choices=(64, 128, 256), default=64)
    parser.add_argument('--full', action='store_true', help='six periods of each vortex run')
    parser.add_argument('--summary', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    summaries, records = [], []
    for summary, history in verify(args.steps, 6 if args.full else 1):
        summaries.append(summary)
        records.extend(history)
        print(summary['case'], summary['cycle'], summary['peak_velocity_rms'],
              summary['max_force_error'], flush=True)
    if args.summary:
        write_csv(args.summary, summaries)
    if args.output:
        write_csv(args.output, records)
