"""Compare matched logical cells and clocks on the paired bump grids."""
from pathlib import Path
import argparse

import numpy as np

from bump import profile, refine
from sections import load, snapshot, volumes


def total(a, ratios):
    nz, ny, nx = a.shape
    rz, ry = ratios
    return a.reshape(nz//rz, rz, ny//ry, ry, nx).sum((1, 3))


def restrict(field, volume, ratios):
    return total(field*volume, ratios)/total(volume, ratios)


def geometry(nodes, refined, volume, ratios):
    parent = volumes(nodes)
    delta = abs(total(volume, ratios)/parent-1.)
    np.testing.assert_array_equal(restrict(np.ones_like(volume), volume, ratios), 1.)
    # The solver evaluates center samples at the average of the eight vertices.
    def centers(a):
        for d in range(3):
            a = .5*(np.take(a, range(1, a.shape[d]), axis=d)
                    + np.take(a, range(a.shape[d]-1), axis=d))
        return a
    fine = centers(refined)
    offset = np.stack([restrict(x, volume, ratios) for x in np.moveaxis(fine, -1, 0)], axis=-1)
    distance = np.linalg.norm(offset-centers(nodes), axis=-1)
    print("max relative volume change", delta.max(), "max center offset", distance.max(),
          "end cells", delta[[0, -1]].max(), distance[[0, -1]].max())
    if not (np.isfinite(distance).all() and np.isfinite(delta).all()
            and delta[[0, -1]].max() < 1e-12 and distance[[0, -1]].max() < 1e-12):
        raise ValueError("mismatched end sections")


def shear(xyz, w):
    # The extended inlet and outlet are straight. Estimate the inward
    # derivative of w at the bottom by a no-slip quadratic fit.
    ends = xyz[[0, -1]]
    y = ends[:, :, 0, 1]
    np.testing.assert_allclose(ends[..., 1]-y[..., None], 0., atol=1.e-13)
    dx = np.diff(ends[:, 0, :, 0])
    a, b = (.5*(y[:, 1:3]+y[:, :2])-y[:, :1]).T
    u, v = ((w[[0, -1], :2]*dx[:, None, :]).sum(2)/dx.sum(1)[:, None]).T
    return .01*(b*u/a-a*v/b)/(b-a)


def compare(nodes, a, b):
    vol = volumes(nodes)
    for key in ("pressure", "u", "v", "w"):
        delta = b[key]-a[key]
        if key == "pressure":
            delta -= np.average(delta, weights=vol)
        print(key, "weighted rms", np.sqrt(np.average(delta**2, weights=vol)))
    for fields in (a, b):
        print("end-section drop", profile(fields["pressure"], nodes)[0])


def study(grid, coarse, fine, half, step, axes):
    nodes = load(grid, True)
    refined = refine(nodes, axes)

    def read(folder, xyz, s, dt):
        return snapshot(folder/f"s.{s}.h5", xyz, True, s, "balance", dt)[0]

    a = read(coarse, nodes, step, .0002)
    b = read(fine, refined, step, .0002)
    before = read(half, nodes, 2*step-1, .0001)
    middle = read(half, nodes, 2*step, .0001)
    middle["pressure"] = .5*(before["pressure"]+middle["pressure"])
    print("half dt")
    compare(nodes, a, middle)
    print("space")
    volume = volumes(refined)
    print("bottom shear / density at end cells", shear(nodes, a["w"]), shear(refined, b["w"]))
    ratios = (2 if 0 in axes else 1, 2 if 1 in axes else 1)
    geometry(nodes, refined, volume, ratios)
    compare(nodes, a, {key: restrict(b[key], volume, ratios) for key in ("pressure", "u", "v", "w")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("grid", "coarse", "fine", "half"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--step", type=int, default=256)
    cli.add_argument("--axis", choices=("y", "z", "both"), default="both")
    args = cli.parse_args()
    axes = {"y": (1,), "z": (0,), "both": (0, 1)}
    study(args.grid, args.coarse, args.fine, args.half, args.step, axes[args.axis])
