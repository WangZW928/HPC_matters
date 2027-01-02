"""Prepare a constant-flow experiment from a frozen MAC velocity or a polynomial."""
import argparse
import hashlib
from pathlib import Path
import struct

import numpy as np


def from_channel(path, full):
    # Only import velocities. In particular do not transfer the old SGS history,
    # forcing, pressure gauge, clock, or budget into the new integration.
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != "bb5523dc8fa4f6fa212e245903480773e8021964fe0b101e756a976b9e875d32":
        raise ValueError("expected the archived full512 step 192000")
    offset = struct.calcsize("<8sI3i7dQiiIQiiiQQ")
    a = np.memmap(path, dtype="<f8", mode="r", offset=offset, shape=(3, 290, 98, 514))
    x = np.linspace(0., 8*np.pi, 513)
    y = 1+np.tanh(np.linspace(-1.8, 1.8, 97))/np.tanh(1.8)
    z = np.linspace(0., 3*np.pi, 289)
    x[0] = y[0] = z[0] = 0.
    if np.any(a[1, 1:-1, [1, -1], 1:-1]):
        raise ValueError("nonzero wall flux")
    velocity = a[:, 1:-1, 1:-1, 1:-1]
    bulk = np.dot(velocity[0].mean(axis=(0, 2)), np.diff(y))*.5
    if not np.isclose(bulk, 15.507912238606085, rtol=0., atol=1e-11):
        raise ValueError("unexpected channel bulk")
    print("source bulk", bulk)
    if full:
        return (x, y, z), velocity/bulk
    # Restrict the integrated flux on every fourth x,z and every second y face.
    u, v, w = velocity
    weights = np.diff(y).reshape(48, 2)
    def average(face):
        pairs = np.asarray(face).reshape(72, 4, 48, 2, 128)
        return (pairs.mean(axis=1)*weights[None, :, :, None]).sum(2)/weights.sum(1)[None, :, None]
    u = average(u[:, :, ::4])
    w = w[::4].reshape(72, 48, 2, 128, 4).mean(axis=4)
    w = (w*weights[None, :, :, None]).sum(2)/weights.sum(1)[None, :, None]
    v = v[:, ::2].reshape(72, 4, 48, 128, 4).mean(axis=(1, 4))
    return (x[::4], y[::2], z[::4]), np.stack((u, v, w))/bulk


def laminar():
    x, y, z = (np.linspace(0., length, n+1) for length, n in ((8*np.pi, 16), (2, 16), (3*np.pi, 8)))
    velocity = np.zeros((3, 8, 16, 16))
    mid = .5*(y[1:]+y[:-1])
    shape = mid*(2-mid)
    velocity[0] = (shape/shape.mean())[None, :, None]
    return (x, y, z), velocity


def prepare(path, axes, velocity, steps, interval, box):
    path.mkdir(parents=True)
    x, y, z = axes
    nx, ny, nz = [len(a)-1 for a in axes]
    if not (np.isfinite(velocity).all() and velocity.shape == (3, nz, ny, nx)):
        raise ValueError("invalid initial faces")
    grid = path/"axes"
    with grid.open("w") as f, (path/"axes.seed").open("wb") as seed:
        print(nx+1, ny+1, nz+1, file=f)
        for d, axis in enumerate(axes):
            for value in axis:
                point = [0, 0, 0]
                point[d] = value
                print(*point, file=f)
            axis.tofile(seed)
        velocity.tofile(seed)
    (path/"inputs").write_text(f"""avwis.n_cell = {nx} {ny} {nz}
avwis.periodic = 1 0 1
avwis.max_grid_size = {box}
avwis.grid_format = xyz
avwis.grid_file = {grid}
avwis.bc.ylo = wall
avwis.bc.yhi = wall
avwis.run.integrator = midpoint
avwis.run.dt = 0.00390625
avwis.run.nu = 0.00035
avwis.run.steps = {steps}
avwis.run.interval = {interval}
avwis.run.snapshot = {path}/s
""")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seed", type=Path)
    cli.add_argument("--full", action="store_true")
    cli.add_argument("--steps", type=int, default=8)
    cli.add_argument("--interval", type=int, default=4)
    cli.add_argument("--box", type=int, default=32)
    opts = cli.parse_args()
    if opts.full and not opts.seed:
        cli.error("--full requires --seed")
    axes, velocity = from_channel(opts.seed, opts.full) if opts.seed else laminar()
    prepare(opts.output.resolve(), axes, velocity, opts.steps, opts.interval, opts.box)
