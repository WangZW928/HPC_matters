"""One exact midpoint impulse. Pass output directory, then launcher and avwis."""
from pathlib import Path
import math
import struct
import sys

import numpy as np

from channel import geometry, read, run
from check_nodes import setup


def measure(folder, cmd, n, walls, shear):
    folder.mkdir(parents=True)
    config = setup(folder, n, n//2, walls)
    grid = folder/"nodes.dat"
    if walls:
        # The physical y walls are at +/-1/2, so both u and f vanish there.
        k, j, i = np.indices((n+1,)*3)
        x = i/n + .025*np.sin(math.tau*(k % n)/n)
        y = j/n - .5 + .035*np.sin(math.tau*(i % n)/n)*np.sin(math.pi*j/n)
        with grid.open("wb") as f:
            f.write(struct.pack("=4i", 1, n+1, n+1, n+1))
            # A transverse z displacement makes the y work nonzero next
            # to both walls while preserving the same physical solution.
            z = k/n + shear*np.sin(math.pi*j/n)
            np.stack((x, y, z)).tofile(f)
    xyz = np.fromfile(grid, dtype="=f8", offset=16).reshape(3, n+1, n+1, n+1)
    center, volume = geometry(np.moveaxis(xyz, 0, -1))
    dt = .01
    prefix = folder/"fields"
    run(cmd, config, 1, dt, prefix, nu=0, source="user", rate="0 0 1")
    state = read(prefix, 1, dt)
    velocity = np.stack([state[c] for c in "uvw"])/(.5*dt**2)
    force = 1+np.cos(math.tau*center[..., 1])
    # The exact solution has no pressure gradient or advective derivative.
    # Compare to the sampled impulse and its work on the mean velocity.
    error = velocity.copy()
    error[2] -= force
    rms = np.sqrt(np.mean(np.sum(error**2, axis=0)))
    impulse = np.max(abs(np.sum(error*volume, axis=(1, 2, 3))))
    work = .5*np.sum(volume*(np.sum(velocity**2, axis=0)-force*velocity[2]))
    near = np.sqrt(np.mean(np.sum(error[:, :, (0, -1), :]**2, axis=0)))
    print("walls", walls, n, "rms", rms, "momentum", impulse, "energy", work,
          "shear", shear, "edge rms", near, flush=True)
    if walls and np.any(state["qy"][:, (0, -1), :] != 0):
        raise ValueError("wall leakage")
    if not (impulse <= (1/n**2 if walls else 5e-12) and abs(work) <= 1/n**2):
        raise ValueError("impulse or work defect")
    return rms, near


if __name__ == "__main__":
    for wall, shear in ((False, 0), (True, 0), (True, .025)):
        data = [measure(Path(sys.argv[1])/f"{wall}-{shear}-{n}", sys.argv[2:], n, wall, shear)
                for n in (8, 16, 32, 64)]
        for column in range(2 if shear else 1):
            errors = [row[column] for row in data]
            orders = [math.log2(a/b) for a, b in zip(errors, errors[1:])]
            print("edge orders" if column else "orders", orders)
            if not all(order >= 1.8 for order in orders):
                raise ValueError(orders)
