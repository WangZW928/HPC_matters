"""One explicit momentum predictor followed by a swept cut-cell projection."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from hybrid import check, experiment


CENTER = np.array([0.503, 0.497])
RADIUS = 0.19
STRENGTH = 3.
SPEED = np.array([0.71, 0.34])


def rotate(v):
    return np.stack((-v[..., 1], v[..., 0]), axis=-1)


def envelope(r):
    return np.maximum(1-np.sum(r*r, axis=-1)/RADIUS**2, 0.)


def vortex_advection(points, speed):
    # Prescribed source cancels the continuous material acceleration of
    # U + w(r) J r. The predictor must still evaluate discrete convection.
    r = points-CENTER
    a = envelope(r)
    omega = STRENGTH*a**5
    transport = -10*STRENGTH*a**4*(r @ speed)/RADIUS**2
    return (omega[:, None]*rotate(speed) + transport[:, None]*rotate(r)
            - (omega**2)[:, None]*r)


def balancing_force(points, speed):
    advection = vortex_advection(points, speed)
    x, y = points.T
    return advection - np.column_stack((3*x*x+y, 3*y*y+x))


def convective_rate(velocity, h):
    # Compact support leaves a uniform buffer at the array boundary.
    rate = np.zeros_like(velocity)
    for axis in range(2):
        face = 0.5*(velocity+np.roll(velocity, -1, axis=axis))
        flux = face*face[..., axis, None]
        rate += (flux-np.roll(flux, 1, axis=axis))/h
    return rate


def trace_velocity(centers, predicted, h, fit):
    """Fit both components to the same fully wet, old-time cell centers."""
    check(fit in (1, 2) and len(centers) >= 20, "insufficient predictor stencil")
    tree = cKDTree(centers)

    def polynomial(points):
        x, y = points.T
        columns = [np.ones_like(x), x, y]
        if fit == 2:
            columns.extend((x*x, x*y, y*y))
        return np.column_stack(columns)

    def sample(points, weights):
        origin = np.average(points, axis=0, weights=weights)
        # Include ties so opposite faces use the same support on regular grids.
        radius = tree.query(origin, k=20)[0][-1]
        indices = sorted(tree.query_ball_point(origin, radius+1e-12*h))
        design = polynomial((centers[indices]-origin)/h)
        coefficients, _, rank, _ = np.linalg.lstsq(design, predicted[indices], rcond=None)
        check(rank == design.shape[1], "rank-deficient predictor stencil")
        return polynomial((points-origin)/h) @ coefficients

    return sample


def run(exe, n, speed, fit, vortex=False):
    h = 1/n
    dt = 0.8*h
    metrics = dict(peak_advection=0., momentum_defect=0.)
    if vortex:
        check(RADIUS+np.linalg.norm(speed)*dt+h < 0.36*math.cos(math.pi/(4*n)),
              "vortex must not reach any cut face")

    def predict(centers, velocity, step):
        # Uniform initial velocity: advection and viscous diffusion vanish.
        # Use only the prescribed volume force at old-time donor centers.
        x, y = centers.T
        force = -np.column_stack((3*x*x+y, 3*y*y+x))
        return trace_velocity(centers, velocity+step*force, 1/n, fit)

    def predict_vortex(centers, velocity, step):
        # Only fully wet cells carry the vortex. Outside these donors the
        # manufactured field has the same uniform velocity as the wall.
        r = centers-CENTER
        initial = np.broadcast_to(velocity, (n, n, 2)).copy()
        cells = tuple(np.floor(centers*n).astype(int).T)
        initial[cells] += STRENGTH*envelope(r)[:, None]**5*rotate(r)
        rate = convective_rate(initial, h)
        metrics['peak_advection'] = float(np.max(np.abs(rate)))
        metrics['momentum_defect'] = float(np.max(abs(rate[cells].sum(axis=0)))*h*h)
        predicted = initial[cells]+step*(balancing_force(centers, velocity)-rate[cells])
        return trace_velocity(centers, predicted, h, fit)

    def vortex_flux(face):
        # On every face meeting the compact support, the whole edge is
        # open over the slab. The oriented flux is the streamfunction jump.
        def stream(r):
            return STRENGTH*RADIUS**2*envelope(r)**6/12

        midpoint = np.average(face.points, axis=0, weights=face.weights)-CENTER
        half = 0.5*h*rotate(face.normal)
        return stream(midpoint+half)-stream(midpoint-half)

    predictor = predict_vortex if vortex else predict
    row = experiment(exe, n, CENTER, speed*dt, 3, dt,
                     predictor=predictor if fit else None, potential_scale=dt,
                     reference_flux=vortex_flux if vortex else None)
    if vortex:
        check(metrics['peak_advection'] > 0.1 and metrics['momentum_defect'] < 1e-12,
              "conservative advection")
    check(all(math.isfinite(v) for v in row.values()), "nonfinite projection")
    check(row['patch'] < 1e-7 and row['linear'] < 1e-10, "operator")
    check(row['jump'] < 1e-10 and row['balance'] < 1e-9, "local balance")
    check(max(row['gcl'], row['uniform_change']) < 1e-10, "uniform flow")
    if np.any(speed):
        check(row['omitted'] > 0.01, "volume-change control")
    # The velocity correction potential is dt times the force potential.
    return dict(n=n, fit=fit, donors=row.get('donors', 0), wall_rms=row.get('wall_rms', 0.),
                p_error=row['p_l2']/dt, flux_error=row['q_hodge']/dt,
                balance=row['balance'], jump=row['jump'], gcl=row['gcl'], **metrics)


def verify(exe, full):
    grids = [16, 32, 64, 128] if full else [16, 32]
    for name, speed in [('fixed', np.zeros(2)), ('moving', SPEED)]:
        previous = None
        for n in grids:
            reference, linear, quadratic = [run(exe, n, speed, fit) for fit in (0, 1, 2)]
            check(linear['donors'] == quadratic['donors'], "donor mismatch")
            check(quadratic['wall_rms'] < 1e-10 and linear['wall_rms'] > 1e-10, "wall control")
            for key in ('p_error', 'flux_error'):
                check(abs(reference[key]-quadratic[key]) < 1e-10, "quadratic reconstruction")
            if previous:
                for key in ('wall_rms', 'p_error', 'flux_error'):
                    check(linear[key] < previous[key], "linear fit refinement")
            previous = linear
            for row in (reference, linear, quadratic):
                print(name, row, flush=True)
                yield dict(case=name, **row)

    previous = None
    for n in grids:
        row = run(exe, n, SPEED, 2, vortex=True)
        if previous:
            for key in ('p_error', 'flux_error'):
                check(row[key] < previous[key], "vortex refinement")
        previous = row
        print('vortex', row, flush=True)
        yield dict(case='vortex', **row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    records = list(verify(args.exe.resolve(), args.full))
    if args.output:
        with args.output.open('x', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
