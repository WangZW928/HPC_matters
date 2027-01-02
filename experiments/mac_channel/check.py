"""Check both stages on a steady forced parabola and reject invalid seeds."""
from pathlib import Path
import re
import sys
import tempfile

import h5py
import numpy as np

from prepare import laminar, prepare
from profiles import audit, DT, NU
from field_checks import checksum

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tests/integration"))
from process_check import run_checked


def check_model(app, root, wall):
    # A plane-parallel flow isolates the two tangential stresses. Put
    # the two walls on different branches of the wall law.
    x, y, z = laminar()[0]
    axes = x[::2], 1+.5*(y-1+(y-1)**3), z[::2]
    dx, h, dz = (np.diff(a) for a in axes)
    y = .5*(axes[1][1:]+axes[1][:-1])
    u = np.stack((1.+.95*(y-1.), .1*(y-1.)))
    data = np.zeros((3, len(dz), len(h), len(dx)))
    data[[0, 2]] = u[:, None, :, None]
    path = root/("wall" if wall else "les")
    prepare(path, axes, data, 2, 1, 8)
    scale = np.minimum(.1*np.cbrt(dx[0]*h*dz[0]), .41*np.minimum(y, 2.-y))
    branches = set()

    def acceleration(v):
        rate = np.diff(np.c_[-v[:, 0], v, -v[:, -1]])/np.r_[h[0], np.diff(y), h[-1]]
        nut = scale**2*np.linalg.norm(.5*(rate[:, 1:]+rate[:, :-1]), axis=0)
        edge = (nut[:-1]*h[1:]+nut[1:]*h[:-1])/(h[1:]+h[:-1])
        sgs = rate*np.r_[0., edge, 0.]
        if np.sum(v*np.diff(sgs)) > 0.:
            raise ValueError("positive subgrid work")
        stress = NU*rate+sgs
        for end, sign in ((0, 1), (-1, -1)):
            a, b = v[:, ::sign].T[:2]
            d, e = y[:2]
            drag = NU*(e*a/d-d*b/e)/(e-d)
            if wall:
                speed = np.linalg.norm(a)
                viscous = np.sqrt(NU*speed/d)
                law = ((speed/8.3)**7*NU/d)**(1/8)
                outer = max(law, viscous)*d/NU > 12.
                branches.add(outer)
                drag = (law if outer else viscous)**2*a/speed
            stress[:, end] = sign*drag
        rhs = np.diff(stress)/h
        np.testing.assert_allclose(rhs@h, stress[:, -1]-stress[:, 0], atol=1e-14, rtol=0.)
        rhs[0] -= rhs[0]@h/2
        return rhs

    flag = "--wall" if wall else "--les"
    cmd = [app, flag, "--run", str(path/"inputs")]
    result = run_checked([*cmd, f"avwis.run.checkpoint={path}/c"], timeout=90)
    result.check_returncode()
    for i in (1, 2):
        u += DT*acceleration(u+.5*DT*acceleration(u))
        with h5py.File(path/f"s.{i}.h5") as f:
            for key, expected in zip(("u", "w"), u):
                np.testing.assert_allclose(f[key][:]-expected[None, :, None], 0., atol=5e-13)
    if wall and branches != {False, True}:
        raise ValueError("wall law not exercised")
    restart = [f"avwis.run.restart={path}/c.1.h5", "avwis.max_grid_size=4"]
    (path/"axes.seed").unlink()
    for box in (4, 8, 16):
        result = run_checked([*cmd, restart[0], f"avwis.max_grid_size={box}",
                              f"avwis.run.snapshot={path}/r{box}"], timeout=90)
        if result.returncode:
            raise RuntimeError(result.stdout)
        row, = (line for line in result.stdout.splitlines() if line.startswith("AVWiS step "))
        record = dict(token.split("=", 1) for token in row.split()[2:])
        if not (int(record["step"]) == 2 and 0 <= float(record["relative_residual"]) <= 1e-12):
            raise ValueError(row)
        print(flag, "restart Box", box, "iterations", record["iterations"])
        with h5py.File(path/"s.2.h5") as a, h5py.File(path/f"r{box}.2.h5") as b:
            for key in ("u", "v", "w", "qx", "qy", "qz", "pressure", "clock", "metadata"):
                np.testing.assert_allclose(a[key][:], b[key][:], atol=5e-12, rtol=0.)
    restart.append(f"avwis.run.snapshot={path}/bad")
    run_checked([app, *cmd[2:], *restart], timeout=60, rejection="metadata mismatch")
    run_checked([app, "--les" if wall else "--wall", *cmd[2:], *restart],
                timeout=60, rejection="metadata mismatch")
    with h5py.File(path/"c.1.h5", "r+") as f:
        f["qy"][-1, -1 if wall else 0, -1] = .25
        f["checksums"][2] = checksum(f["qy"][:], 1)
    run_checked([*cmd, *restart], timeout=60, rejection="nonzero channel wall flux")


def check(app, path):
    axes, velocity = laminar()
    prepare(path, axes, velocity, 4, 2, 8)
    cmd = [app, "--run", str(path/"inputs")]
    result = run_checked(cmd, timeout=90)
    if result.returncode:
        raise RuntimeError(result.stdout)
    values = re.findall(r"channel step=(\d+) acceleration=(\S+)", result.stdout)
    if [int(s) for s, _ in values] != [1, 2, 3, 4]:
        raise ValueError(result.stdout)
    y = axes[1]
    centers = (y[:-1]+y[1:])/2
    expected = 2*NU/np.mean(centers*(2-centers))
    # The flow-rate summation error is divided by dt in the diagnostic.
    np.testing.assert_allclose([float(a) for _, a in values], expected, atol=1e-12, rtol=0.)
    audit(path, axes, 4, 2)
    seed = path/"axes.seed"
    data = np.fromfile(seed, dtype=np.float64)
    data[:-1].tofile(seed)
    run_checked(cmd, timeout=60, rejection="incomplete channel seed")
    data[-2*velocity[0].size] = 1.
    data.tofile(seed)
    run_checked(cmd, timeout=60, rejection="invalid channel seed velocity")
    axes[0][1] += .01
    prepare(path/"shift", axes, velocity, 1, 1, 8)
    run_checked([app, "--wall", "--run", str(path/"shift/inputs")],
                timeout=60, rejection="invalid channel axes")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        check(sys.argv[1], Path(root)/"case")
        for wall in (False, True):
            check_model(sys.argv[1], Path(root), wall)
