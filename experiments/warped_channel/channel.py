"""The 2b9d441 WarpedChannel from rest. Nodal and cell arrays use k,j,i."""
from pathlib import Path
import struct
import sys
import numpy as np
import h5py

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tests/integration"))
from process_check import run_checked


def grid(path, n):
    k, j, i = np.indices((n+1,)*3)
    x, y, z = i/n, j/n, k/n
    wall = np.sin(np.pi*y)
    a = wall*np.cos(2*np.pi*x)*np.sin(2*np.pi*z)
    b = wall*np.sin(2*np.pi*x)*np.cos(2*np.pi*z)
    xyz = np.stack((x+.024*a, y+.018*a, z+.020*b), axis=-1)
    with path.open("wb") as f:
        f.write(struct.pack("=4i", 1, n+1, n+1, n+1))
        xyz.transpose(3, 0, 1, 2).tofile(f)
    return xyz


def inputs(folder, n=6, box=4):
    folder.mkdir(parents=True, exist_ok=True)
    nodes = folder/"channel.dat"
    xyz = grid(nodes, n)
    file = folder/"inputs"
    file.write_text(f"""avwis.n_cell = {n} {n} {n}
avwis.max_grid_size = {box}
avwis.periodic = 1 0 1
avwis.bc.ylo = wall
avwis.bc.yhi = wall
avwis.grid_format = binary
avwis.grid_file = {nodes}
avwis.run.force = 0.01 0 0
avwis.run.nu = 0.01
avwis.run.dt = 0.01
avwis.run.steps = 4
avwis.run.integrator = midpoint
""")
    return file, xyz


def geometry(nodes):
    # Volumes from the six tetrahedra sharing the body diagonal.
    import itertools
    p = nodes[:-1, :-1, :-1]
    c = nodes[1:, 1:, 1:] - p
    center = np.zeros_like(p)
    volume = np.zeros(p.shape[:-1])
    for corner in itertools.product((0, 1), repeat=3):
        off = tuple(slice(x, x+len(p)) for x in corner)
        center += nodes[off]/8
    for d in range(3):
        q = np.roll(nodes, -1, axis=d)[:-1, :-1, :-1] - p
        for r in ((d+1) % 3, (d+2) % 3):
            v = np.roll(nodes, (-1, -1), axis=(d, r))[:-1, :-1, :-1] - p
            volume += abs((np.cross(q, v)*c).sum(axis=-1))/6
    if not np.all(volume > 0) or not abs(volume.sum()-1) < 1.e-12:
        raise ValueError("invalid channel geometry")
    return center, volume


def run(cmd, file, count, dt, prefix, method="midpoint", **extra):
    opts = dict(steps=count, dt=dt, integrator=method, snapshot=prefix, **extra)
    args = [*cmd, "--run", str(file), *(f"avwis.run.{k}={v}" for k, v in opts.items())]
    result = run_checked(args, timeout=600)
    Path(str(prefix)+".log").write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(result.stdout[-1600:])
    rows = [dict(w.split("=", 1) for w in line.split()[2:])
            for line in result.stdout.splitlines() if line.startswith("AVWiS step ")]
    if not rows or int(rows[-1]["step"]) != count:
        raise ValueError("missing final step")
    for r in rows:
        if method == "imex" and (int(r["diffusion_iterations"]) < 1 or
                                 not 0 <= float(r["diffusion_residual"]) <= 1.e-12):
            raise ValueError(r)
        if (not 0 <= float(r["divergence"]) <= 5e-11 or not abs(float(r["mass"])) <= 5e-11
                or not 0 <= float(r["relative_residual"]) <= 1e-12):
            raise ValueError(r)
    return rows


def read(prefix, step, dt):
    with h5py.File(f"{prefix}.{step}.h5") as f:
        if not np.array_equal(f["clock"][:], [step, step*dt, dt, (step-.5)*dt]):
            raise ValueError("clock")
        fields = {key: f[key][:] for key in ("qx", "qy", "qz", "u", "v", "w", "pressure")}
    if not all(np.all(np.isfinite(value)) for value in fields.values()):
        raise ValueError("nonfinite field")
    return fields
