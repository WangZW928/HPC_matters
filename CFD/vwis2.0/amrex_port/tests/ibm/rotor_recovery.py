"""Recover the starting velocity at a newly exposed synthetic rotor cell."""

import math

import numpy as np


# Vertices in each image plane, in cyclic order around its center.
RING = ((-1, -1), (0, -1), (1, -1), (1, 0),
        (1, 1), (0, 1), (-1, 1), (-1, 0))


def recovered_velocity(i, j, k, offset, h, wall, eligible, u):
    """Interpolate along the outward ray using old velocities at shared donors.

    Addresses are in (x, y, z) order, field storage is (z, y, x[, component]).
    Only z is periodic. The instantaneous wall velocity is evaluated at the hit.
    """
    wall = np.asarray(wall, dtype=float)
    gap = math.hypot(*offset)
    if not gap:
        return wall.copy()
    ray = np.asarray(offset)/gap
    nz, ny, nx = eligible.shape

    def donor(dx, dy, dz):
        x, y, z = i+dx, j+dy, (k+dz) % nz
        if 0 <= x < nx and 0 <= y < ny and eligible[z, y, x]:
            return u[z, y, x]
        return None

    def blend(sample, distance):
        return (wall*distance+sample*gap)/(distance+gap)

    # Sort the six intersections by physical distance. In each plane solve
    # the two-coordinate barycentric system for the ring and center vertices.
    planes = [(radius*h/abs(ray[d]), radius, d)
              for radius in (1, 2) for d in range(3) if ray[d] != 0.]
    tol = 32*np.finfo(float).eps
    for dist, radius, d in sorted(planes):
        a, b = (d+1) % 3, (d+2) % 3
        xy = ray[[a, b]]/abs(ray[d])
        if np.max(np.abs(xy)) > 1+tol:
            continue
        for left, right in zip(RING, RING[1:]+RING[:1]):
            p, q = np.linalg.solve(np.array([left, right]).T, xy)
            weights = (p, q, 1-p-q)
            if min(weights) < -tol:
                continue
            point = [0, 0, 0]
            point[d] = radius if ray[d] > 0 else -radius
            value = np.zeros(3)
            for weight, (x, y) in zip(weights, (left, right, (0, 0))):
                point[a], point[b] = radius*x, radius*y
                sample = donor(*point)
                if sample is None:
                    break
                value += weight*sample
            else:
                return blend(value, dist)

    # On the nearest shell prefer the largest positive ray projection.
    candidates = []
    for dk in range(-2, 3):
        for dj in range(-2, 3):
            for di in range(-2, 3):
                sample = donor(di, dj, dk)
                outward = h*(di*ray[0]+dj*ray[1]+dk*ray[2])
                if sample is not None and outward > 0:
                    candidates.append((di*di+dj*dj+dk*dk, -outward, sample))
    if not candidates:
        return wall.copy()
    _, projection, sample = min(candidates, key=lambda item: item[:2])
    return blend(sample, -projection)
