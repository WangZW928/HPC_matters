"""Moving-cylinder pressure patch on one Cartesian cross section, unit density."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from cylinder_audit import AMPLITUDE, H, NX, NY, PERIOD, RADIUS, SIDES, SPAN
from face_budget import aperture
from load_audit import require
from mask_threshold import first_transition
from swept_cylinder import columns, solid_areas


def mean_open(i, j, direction, start, end, knots):
    """Mean open fraction. The clipped chord is linear between crossings."""
    low, high = sorted((start, end))
    points = [low]+sorted({s for s in knots if low < s < high})+[high]
    values = [aperture(i, j, direction, -1, s) for s in points]
    if low == high:
        return values[0]
    integral = math.fsum((b-a)*(u+v)/2 for a, b, u, v in
                         zip(points, points[1:], values, values[1:]))
    return integral/(high-low)


def weights(polygons, start, end):
    # Face (i,j,d) is the low face of cell (i,j). Only interior faces
    # belong to the pressure solve. The outer boundary flux is prescribed.
    wx = np.ones((NY, NX-1))
    wy = np.ones((NY-1, NX))
    for i, poly in polygons.items():
        bottom, top = min(y for x, y in poly), max(y for x, y in poly)
        chord = [y for x, y in poly if abs(x-(-2+i*H)) < 1.e-14]
        for j in range(1, NY):
            y = -2+j*H
            if y+H < bottom+min(start, end) or y > top+max(start, end):
                continue
            # Horizontal chord changes slope at vertices of the clipped
            # column. A vertical chord translates past the two face ends.
            wy[j-1, i] = mean_open(i, j, 1, start, end, (y-v for _, v in poly))
            wx[j, i-1] = mean_open(i, j, 0, start, end,
                                    (u-v for u in (y, y+H) for v in chord))
    result = np.concatenate([wx.ravel(), wy.ravel()])
    require(np.min(result) >= -1.e-13 and np.max(result) <= 1+1.e-13, 'aperture range')
    result[abs(result) < 1.e-14] = 0.
    return result


def graph():
    ids = np.arange(NX*NY).reshape(NY, NX)
    left = np.concatenate([ids[:, :-1].ravel(), ids[:-1].ravel()])
    right = np.concatenate([ids[:, 1:].ravel(), ids[1:].ravel()])
    return left, right


LEFT, RIGHT = graph()
VERTICAL_FLOW = RIGHT-LEFT == NX


def net(flux):
    return (np.bincount(LEFT, weights=flux, minlength=NX*NY)
            - np.bincount(RIGHT, weights=flux, minlength=NX*NY))


def poisson(w, rhs):
    """Jacobi-preconditioned CG on the wet graph, with a floating constant."""
    diag = np.bincount(LEFT, weights=w, minlength=NX*NY)+np.bincount(RIGHT, weights=w)
    wet = diag > 0
    require(abs(rhs.sum()) < 1.e-8 and np.max(abs(rhs[~wet]), initial=0.) < 1.e-8,
            'incompatible moving-volume source')
    r = np.where(wet, rhs, 0.)
    r[wet] -= r[wet].mean()
    diag[~wet] = 1.
    p = np.zeros_like(r)
    z = r/diag
    d = z.copy()
    for k in range(501):
        if np.max(abs(r)) < 1.e-12:
            return p, wet, k
        ad = net(w*(d[LEFT]-d[RIGHT]))
        rz = r @ z
        alpha = rz/(d @ ad)
        p += alpha*d
        r -= alpha*ad
        z = r/diag
        d = z+((r @ z)/rz)*d
    raise ValueError('pressure iteration limit')


def surface_force(p, wet, w, shift):
    """Pressure on the solid. The linear reference load is translation invariant."""
    # Piecewise constant pressure times the solid normal integrated over each
    # cut cell. The normals follow from closure of the blocked face segments.
    normals = np.column_stack([net((1-w)*(VERTICAL_FLOW == d)) for d in (False, True)])
    check_normal = np.max(abs(normals.sum(axis=0)))
    require(check_normal < 1.e-12, 'surface does not close')
    constant = SPAN*H*(p @ normals)

    # Independently sample at the midpoint of each polygon side at midstep.
    # Fit to active pressure degrees of freedom only, without imposing the
    # reference gradient. Midpoint integration is exact for a linear trace.
    theta = math.tau*np.arange(SIDES)/SIDES
    a = RADIUS*np.column_stack([np.cos(theta), np.sin(theta)])+[0., shift]
    edge = np.roll(a, -1, axis=0)-a
    j, i = np.divmod(np.flatnonzero(wet), NX)
    centers = -2.+H*(np.column_stack([i, j])+.5)
    values = p[wet]
    samples = []
    for midpoint in a+.5*edge:
        delta = (centers-midpoint)/H
        distance = np.einsum('ij,ij->i', delta, delta)
        # Include ties for the eight nearest active Cartesian centers.
        near = distance <= np.partition(distance, 7)[7]+1.e-12
        matrix = np.column_stack([np.ones(near.sum()), delta[near]])
        fit, _, rank, _ = np.linalg.lstsq(matrix, values[near], rcond=None)
        require(rank == 3, 'deficient wall pressure fit')
        samples.append(fit[0])
    force = -SPAN*(np.asarray(samples) @ np.column_stack([edge[:, 1], -edge[:, 0]]))
    return constant, force


def project(polygons, start, end, dt):
    w = weights(polygons, start, end)
    old, new = [solid_areas(polygons, s) for s in (start, end)]
    change = np.zeros(NX*NY)
    for i, j in old:
        change[j*NX+i] = old[i, j]-new[i, j]
    # Check the volume source independently of the chord quadrature.
    shift = end-start
    outer = np.zeros_like(change)
    outer[:NX], outer[-NX:] = -shift*H, shift*H
    uniform = H*shift*VERTICAL_FLOW*w
    gcl = np.max(abs(change+outer+net(uniform)))/H**2
    require(gcl < 1.e-12, 'moving uniform flow')

    # Manufacture a gradient in the tentative velocity, then recover the
    # pressure from the entire swept-volume constraint, including the wall.
    provisional = uniform+dt**2*H*w*np.where(VERTICAL_FLOW, -3., 2.)
    p, wet, iterations = poisson(w, -(change+outer+net(provisional))/dt**2)
    accepted = provisional+dt**2*w*(p[LEFT]-p[RIGHT])
    y, x = np.divmod(np.arange(NX*NY), NX)
    error = (p-H*(2*x-3*y))[wet]
    p_rms = np.std(error)
    residual = np.max(abs(change+outer+net(accepted)))/H**2
    flux_error = np.max(abs(accepted-uniform))/H**2
    omitted = np.max(abs(outer+net(accepted)))/H**2
    require(p_rms < 1.e-8 and residual < 1.e-11 and flux_error < 1.e-11, 'pressure patch')
    constant, force = surface_force(p, wet, w, .5*(start+end))
    area = SIDES*RADIUS**2*math.sin(math.tau/SIDES)/2
    reference = -SPAN*area*np.array([2., -3.])
    require(np.max(abs(force-reference)) < 1.e-8, 'wall pressure force')
    return dict(wet=int(wet.sum()), iterations=iterations, gcl=gcl, pressure_rms=p_rms,
                volume_residual=residual, flux_error=flux_error, omitted=omitted,
                constant_x=constant[0], constant_y=constant[1],
                fitted_x=force[0], fitted_y=force[1],
                force_error=np.max(abs(force-reference))), w


def verify(quick):
    polygons = columns()
    threshold = first_transition()
    for steps in (64, 128, 256):
        dt = PERIOD/steps
        previous = None
        for offset in (1.e-6, 1.e-7):
            pair = []
            for sign in (-1, 1):
                end = threshold+sign*offset
                start = end*math.cos(math.tau/steps)
                pair.append(project(polygons, start, end, dt))
            delta = np.max(abs(pair[1][1]-pair[0][1]))
            require(delta > 0 and (previous is None or abs(previous/delta-10) < 1.e-4),
                    'pressure couplings at first threshold')
            previous = delta
            for sign, (row, _) in zip((-1, 1), pair):
                yield dict(steps=steps, step=steps//4, offset=sign*offset, delta_w=delta, **row)
        indices = (1, steps//4, steps//4+1, steps//2) if quick else range(1, steps+1)
        for k in indices:
            start, end = (AMPLITUDE*math.sin(math.tau*j/steps) for j in (k-1, k))
            row, _ = project(polygons, start, end, dt)
            require(row['omitted'] > 1.e-5, 'omission control did not respond')
            yield dict(steps=steps, step=k, offset=0., delta_w=0., **row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    rows = list(verify(args.quick))
    for steps in (64, 128, 256):
        cases = [r for r in rows if r['steps'] == steps]
        print(steps, {key: max(r[key] for r in cases) for key in list(rows[0])[3:]})
    if args.output:
        with args.output.open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
