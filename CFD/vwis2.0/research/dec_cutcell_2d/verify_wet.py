"""Transport both momentum components on every swept cell using the projected flux."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from hybrid import check, experiment
from verify_predictor import (CENTER, RADIUS, SPEED, convective_rate, trace_velocity,
                              vortex_advection)
from verify_transport import swirl


def source(points, speed, vortex):
    # p=-(x^2+xy+y^2). Balance its gradient and (optionally) the advection
    # of a steady compact vortex. The constant translation changes on reversal.
    x, y = points.T
    force = -np.column_stack([2*x+y, x+2*y])
    if vortex:
        force += vortex_advection(points, speed)
    return force


def advance(slab, initial, body, h, centered):
    """Implicit upwind in space-time. Include cells even if their end area is zero."""
    count = len(slab.ids)
    wall = np.zeros(2)
    pressure = np.zeros_like(initial)
    donors = {}
    for i, sides in enumerate(slab.sides):
        for edge, sign in sides:
            impulse = sign*slab.impulse[edge]
            pressure[i] += impulse
            if edge < 0:
                wall += impulse
            elif sign*slab.flux[edge] > 0:
                donors[edge] = i
    full = (slab.old >= (1.-1.e-12)*h*h) & (slab.new >= (1.-1.e-12)*h*h)
    change = np.zeros_like(initial)
    row, col, val = [], [], []
    for i, sides in enumerate(slab.sides):
        for edge, sign in sides:
            if edge >= 0 and slab.flux[edge] != 0.:
                donor = donors[edge]
                if centered and donor != i and full[i] and full[donor]:
                    # Apply the old-time centered-minus-upwind flux once,
                    # on the receiver side. Cut cells remain implicit upwind.
                    q = abs(slab.flux[edge])
                    delta = .5*q*(initial[i]/slab.old[i]-initial[donor]/slab.old[donor])
                    change[i] += delta
                    change[donor] -= delta
                row.append(i)
                col.append(donor)
                val.append(sign*slab.flux[edge])
    # There is only one transported state per edge. Use the same matrix
    # for both components. Do not divide an impulse by a vanishing end area.
    transport = coo_matrix((val, (row, col)), shape=(count, count)).tocsc()
    matrix = transport.copy()
    matrix.setdiag(matrix.diagonal()+slab.new)
    check(np.min(matrix.diagonal()) > 0, 'isolated space-time cell')
    velocity = splu(matrix).solve(initial+body+pressure+change)
    final = slab.new[:, None]*velocity
    residual = final-initial+transport @ velocity-pressure-body-change
    check(np.max(abs(residual)) < 1.e-12, 'local momentum')
    check(np.max(abs(pressure.sum(axis=0)-wall)) < 1.e-12, 'internal pressure traction')
    return final, velocity, wall


def round_trip(exe, n, substeps, vortex, centered, *, control=None, face_history=False):
    leg = n//8*substeps
    h, dt = 1/n, .05/leg
    check(RADIUS+.05*np.linalg.norm(SPEED)+h < .36*np.cos(np.pi/(4*n)), 'vortex near wall')
    center, previous = CENTER.copy(), SPEED.copy()
    relative_faces = None
    momentum = np.zeros((n*n, 2))
    area = np.zeros(n*n)
    for k in range(2*leg):
        speed = SPEED if k < leg else -SPEED

        def predict(centers, translation, step):
            # Only full cells supply the pressure predictor stencil. The
            # transport solve below carries momentum on all cut cells too.
            i, j = np.floor(centers*n).astype(int).T
            ids = i+n*j
            if k:
                check(np.max(abs(area[ids]/h**2-1)) < 1.e-10, 'donor not full')
                old = momentum[ids]/area[ids, None]+(translation-previous)
            else:
                old = np.broadcast_to(translation, centers.shape).copy()
                if vortex:
                    old += swirl(centers)
            grid = np.broadcast_to(translation, (n, n, 2)).copy()
            grid[i, j] = old
            rate = source(centers, translation, vortex)-convective_rate(grid, h)[i, j]
            base = old if relative_faces is None else translation
            return trace_velocity(centers, base+step*rate, h, 2)

        data = experiment(exe, n, center, speed*dt, 2, dt, predictor=predict,
                          potential_scale=dt, return_transport=True, relative_faces=relative_faces)
        s = data.pop('transport')
        check(np.isfinite(list(data.values())).all() and data['balance'] < 1.e-9
              and data['jump'] < 1.e-10 and data['gcl'] < 1.e-10, 'projection')
        check(len(set(s.ids)) == len(s.ids), 'repeated cell')
        points = (np.column_stack([s.ids % n, s.ids // n])+.5)*h
        exact = speed+(swirl(points) if vortex else np.zeros_like(points))
        if not k:
            area[s.ids] = s.old
            momentum[s.ids] = s.old[:, None]*exact
            start = area.copy()
        old = np.zeros_like(area)
        old[s.ids] = s.old
        check(np.max(abs(area-old)) < 1.e-11*h*h, 'area continuity')
        # Carry integral momentum, adding the prescribed reversal impulse.
        initial = momentum[s.ids]+s.old[:, None]*(speed-previous)
        body = dt*s.volumes[:, None]*source(s.centroids, speed, vortex)
        if control is not None:
            s = control(s, speed, dt, h)
        final, velocity, wall = advance(s, initial, body, h, centered)
        relative_before = momentum.sum(axis=0)-previous*area.sum()
        relative_after = final.sum(axis=0)-speed*s.new.sum()
        defect = relative_after-relative_before-wall-body.sum(axis=0)
        check(np.max(abs(defect)) < 1.e-12 and np.linalg.norm(wall) > 1.e-4,
              'wall impulse or global momentum')
        error = velocity-exact
        rms = np.sqrt(np.sum(s.new[:, None]*error**2)/(2*s.new.sum()))
        wet = s.new > 0
        peak = np.max(abs(error[wet]))
        check(np.isfinite(peak) and np.isfinite(rms), 'velocity')
        if not vortex:
            check(peak < 1.e-9 and rms < 1.e-10, f'uniform flow {peak}, {rms}')
        else:
            check(1.e-10 < rms < .05, f'vortex error {rms}')
        area.fill(0.)
        momentum.fill(0.)
        area[s.ids] = s.new
        momentum[s.ids] = final
        if face_history:
            # Subtract the translation before the reversal. Normalize by
            # the full grid edge, so vanishing apertures cannot amplify noise.
            relative_faces = {}
            for edge, q in s.flux.items():
                f = s.faces[edge]
                normal = (q/dt-f.weights.sum()*(f.normal @ speed))/h
                relative_faces[edge] = normal*f.normal
        previous = speed
        center += dt*speed
        yield dict(case='vortex' if vortex else 'uniform', n=n, steps=2*leg, step=k+1,
                   wet=int(wet.sum()), entered=int(((s.old == 0) & wet).sum()),
                   retired=int(((s.old > 0) & ~wet).sum()), velocity_rms=rms, peak=peak,
                   balance=data['balance'], wall_x=wall[0], wall_y=wall[1],
                   body_x=body[:, 0].sum(), body_y=body[:, 1].sum(),
                   relative_x=relative_after[0], relative_y=relative_after[1],
                   defect_x=defect[0], defect_y=defect[1])
    check(np.max(abs(area-start)) < 1.e-11*h*h, 'return geometry')


def verify(exe, full, centered, face_history=False):
    for n in ([16, 32, 64] if full else [16]):
        for substeps in ([1, 2, 4] if full and n < 64 else [1]):
            for vortex in (False, True):
                rows = list(round_trip(exe, n, substeps, vortex, centered,
                                       face_history=face_history))
                check(sum(r['entered'] for r in rows) == sum(r['retired'] for r in rows) > 0,
                      'missing changes to wet set')
                print(rows[-1], flush=True)
                yield from rows


def report_refinement(rows):
    # The trip duration is fixed. At fixed grid size, more steps reduce dt.
    # At fixed step count, a larger grid also refines the polygonal wall.
    endpoints = [row for row in rows if row['case'] == 'vortex' and row['step'] == row['steps']]
    status = {}
    for axis, fixed, refined in (('time', 'n', 'steps'), ('space', 'steps', 'n')):
        groups = {}
        for row in endpoints:
            groups.setdefault(row[fixed], []).append((row[refined], row['velocity_rms']))
        trends = []
        for level, series in sorted(groups.items()):
            if len(series) < 2:
                continue
            series.sort()
            decreasing = all(a[0] < b[0] and a[1] > b[1] for a, b in zip(series, series[1:]))
            trends.append(decreasing)
            values = ', '.join(f'{refined}={size} RMS={error:.9g}' for size, error in series)
            trend = 'decreasing' if decreasing else 'not decreasing'
            print(f'face-history {axis} refinement at fixed {fixed}={level}, {values}, {trend}',
                  flush=True)
        if not trends:
            print(f'face-history {axis} refinement has no comparable levels', flush=True)
        status[axis] = bool(trends) and all(trends)
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--face-history', action='store_true',
                        help='carry projected relative flux into the next predictor')
    parser.add_argument('--centered', action='store_true',
                        help='add an explicit correction between full cells')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--strict-refinement', choices=('time', 'space', 'both'),
                        help='require strictly decreasing final vortex RMS in each comparable series')
    args = parser.parse_args(argv)
    if args.strict_refinement and not (args.face_history and args.full):
        parser.error('--strict-refinement requires --full and --face-history')
    rows = list(verify(args.exe.resolve(), args.full, args.centered, args.face_history))
    if args.output:
        with args.output.open('x', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    if args.face_history:
        status = report_refinement(rows)
        if args.strict_refinement:
            axes = ('time', 'space') if args.strict_refinement == 'both' else (args.strict_refinement,)
            failed = [axis for axis in axes if not status[axis]]
            if failed:
                print('strict face-history refinement failed for ' + ', '.join(failed), file=sys.stderr)
                return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
