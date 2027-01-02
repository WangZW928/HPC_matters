"""Pressure projection on a warped torus and an extruded wavy channel."""
from array import array
import math
from pathlib import Path
import struct
import tempfile

from check_mapped_momentum import warp
from process_check import run_checked


def channel(file, n):
    shifts = [.035 * math.sin(math.tau * (i % n) / n) for i in range(n+1)]
    with file.open("wb") as f:
        f.write(struct.pack("=4i", 1, n+1, n+1, n+1))
        for d in range(3):
            array("d", ((i/n, j/n + shifts[i], k/n)[d]
                        for k in range(n+1) for j in range(n+1) for i in range(n+1))).tofile(f)


def small_grid(path, point):
    with (path/"nodes.dat").open("wb") as f:
        f.write(struct.pack("=4i", 1, 5, 5, 5))
        for d in range(3):
            array("d", (point(i, j, k)[d] for k in range(5)
                        for j in range(5) for i in range(5))).tofile(f)


def setup(path, n, box, walls):
    grid = path/"nodes.dat"
    inputs = path/"inputs"
    (channel if walls else warp)(grid, n)
    bc = "avwis.bc.ylo = wall\navwis.bc.yhi = wall\n" if walls else ""
    inputs.write_text(f"avwis.n_cell = {n} {n} {n}\navwis.max_grid_size = {box}\n"
                      f"avwis.periodic = 1 {int(not walls)} 1\navwis.grid_format = binary\n"
                      f"avwis.grid_file = {grid}\n{bc}")
    return str(inputs)


def execute(cmd, failure=None):
    p = run_checked(cmd, timeout=240, rejection=failure)
    print(p.stdout, flush=True)
    if failure is None:
        p.check_returncode()
    return p.stdout.splitlines()


def formats(path, *coordinates):
    axes = path/"xyz"
    with axes.open("w") as f:
        print(5, 5, 5, file=f)
        for d, points in enumerate(coordinates):
            for x in points:
                print(*(x if a == d else 0 for a in range(3)), file=f)
    return (("xyz", axes), ("binary", path/"nodes.dat"))


def pressure(path, ranks, cmd, sizes):
    inputs = setup(path, 4, 2, False)
    # Identical control volumes and zero net impulse across a periodic width jump.
    z = (0, 1, 2, 4, 6)
    small_grid(path, lambda i, j, k: (i, j, z[k]))
    for kind, grid in formats(path, range(5), range(5), z):
        lines = execute([*cmd, "--check", inputs, "avwis.grid_format="+kind, "avwis.grid_file="+str(grid)])
        column, = [s for s in lines if s.startswith("AVWiS check ")]
        row = dict(item.split("=", 1) for item in column.split()[2:])
        if int(row["ranks"]) != ranks or not 0 <= float(row["column"]) <= 5.e-12:
            raise ValueError((kind, row))
    # A linear pressure cannot distinguish incorrect weights shared with
    # geometry. Keep the center lines straight to isolate spacing changes.
    inputs = setup(path, 4, 2, True)
    for nodes in ((0, 1, 2, 7, 8), (0, 1, 7, 8, 9)):
        small_grid(path, lambda i, j, k: (i+.125*nodes[j], nodes[j], k))
        lines = execute([*cmd, "--check", inputs])
        line, = [s for s in lines if s.startswith("AVWiS check ")]
        row = dict(item.split("=", 1) for item in line.split()[2:])
        if int(row["ranks"]) != ranks or not 0 <= float(row["quadratic"]) <= 5.e-12:
            raise ValueError(row)
    for walls in (False, True):
        previous = None
        for n in sizes:
            inputs = setup(path, n, min(8, n//2), walls)
            lines = execute([*cmd, "--check", inputs])
            line, = [s for s in lines if s.startswith("AVWiS check ")]
            row = dict(x.split("=", 1) for x in line.split()[2:])
            errors = [float(row[key]) for key in ("pressure", "incremental", "face")]
            if (row["app"] != "mapped_nodes" or int(row["nx"]) != n or int(row["ranks"]) != ranks
                    or row["precision"] != "fp64" or not 0 < int(row["iterations"]) <= 200
                    or not 0 <= float(row["residual"]) <= 1.e-12
                    or not all(0 < e <= bound*(32/n)**2 for e, bound in zip(errors, (.04,.04,.25)))):
                raise ValueError(row)
            if previous:
                last_n, last = previous
                orders = [math.log(a/b)/math.log(n/last_n) for a, b in zip(last, errors)]
                print("walls", walls, n, "orders", orders, flush=True)
                if min(orders) < 1.8:
                    raise ValueError(orders)
            previous = n, errors


def free_stream(path, prefix, n, velocity):
    import h5py
    import numpy as np
    nodes = np.fromfile(path/"nodes.dat", dtype="=f8", offset=16)
    xyz = nodes.reshape(3, n+1, n+1, n+1).transpose(3, 2, 1, 0)
    with h5py.File(str(prefix)+".2.h5") as f:
        if not np.max(abs(f["pressure"][:])) < 5.e-11:
            raise ValueError("free-stream pressure")
        for d, key in enumerate("uvw"):
            a, b = (d+1) % 3, (d+2) % 3
            high = np.roll(xyz, -1, axis=a)
            low = np.roll(xyz, -1, axis=b)
            area = .5*np.cross(np.roll(high, -1, axis=b) - xyz, low - high)
            exact = (area[:n, :n, :n] @ velocity).T
            if (not np.max(abs(f[key][:]-velocity[d])) < 5.e-12
                    or not np.max(abs(f["q"+"xyz"[d]][:]-exact))*n*n < 5.e-12):
                raise ValueError(("free stream", key))


def shear_step(path, cmd):
    import h5py
    import numpy as np
    # The first step drives only the wall cell. For the second step the
    # first interior flux crosses a center distance of 1.5 into a cell of width 2.
    y = (0, 1, 3, 5, 6)
    inputs = setup(path, 4, 2, True)
    small_grid(path, lambda i, j, k: (i, y[j], k))
    for kind, grid in formats(path, range(5), y, range(5)):
        prefix = path/("shear-"+kind)
        execute([*cmd, "--run", inputs, "avwis.grid_format="+kind, "avwis.grid_file="+str(grid),
                 "avwis.bc.ylo.velocity=0 0 1", "avwis.run.dt=0.1", "avwis.run.nu=1",
                 "avwis.run.steps=2", "avwis.run.snapshot="+str(prefix), "avwis.run.interval=1"])
        for step, expected in ((1, .25), (2, .1*.25/1.5/2)):
            with h5py.File(f"{prefix}.{step}.h5") as f:
                w = f["w"][:, step-1, :]
                print("shear", kind, step, w.mean(), flush=True)
                if not np.max(abs(w-expected)) < 5.e-14:
                    raise ValueError(("interior viscous flux", kind, w, expected))


def stretched_walls(path, cmd, hdf5):
    # At the lower wall the first two center distances have ratio 1:3.
    # Mirror the stretch and pass through the zero of the uniform stencil.
    for case, nodes in enumerate(((0, 1, 2, 7, 8), (0, 1, 7, 8, 9))):
        inputs = setup(path, 4, 2, True)
        small_grid(path, lambda i, j, k: (i, nodes[j], k))
        for kind, grid in formats(path, range(5), nodes, range(5)):
            static_column(path, cmd, inputs, kind, grid, nodes, f"wall-{case}-{kind}", hdf5)
        # The transverse term on a tilted x-face is nonzero even for p=y.
        small_grid(path, lambda i, j, k: (i+.125*nodes[j], nodes[j], k))
        static_column(path, cmd, inputs, "binary", path/"nodes.dat", nodes, f"tilt-{case}", hdf5)


def static_column(path, cmd, inputs, kind, grid, nodes, label, hdf5):
    prefix = path/label
    options = ["avwis.run.snapshot="+str(prefix)] if hdf5 else []
    execute([*cmd, "--run", inputs, "avwis.grid_format="+kind, "avwis.grid_file="+str(grid),
             "avwis.run.force=0 1 0", "avwis.run.dt=0.01", "avwis.run.nu=0",
             "avwis.run.steps=1", *options])
    if hdf5:
        import h5py
        import numpy as np
        centers = .5*(np.array(nodes[:-1])+nodes[1:])
        with h5py.File(f"{prefix}.1.h5") as f:
            error = np.max(abs(f["pressure"][:] - (centers-centers.mean())[None, :, None]))
            flux = np.max([np.max(abs(f[q][:])) for q in ("qx", "qy", "qz")])
            if not (error < 5.e-11 and flux < 5.e-12):
                raise ValueError((label, error, flux))
            print("stretched wall", label, error, flux, flush=True)


def periodic_impulse(path, cmd):
    import h5py
    import numpy as np
    # The example source samples cos(2 pi y). At these centers it equals
    # cos(2 pi z), hence its oscillatory part is a periodic pressure gradient.
    for n, sign in ((4, -1), (8, 1)):
        inputs = setup(path, n, n//2, False)
        k, j, i = np.indices((n+1,)*3)
        shift = sign*.125*np.sin(math.tau*(k % n)/n)
        with (path/"nodes.dat").open("wb") as f:
            f.write(struct.pack("=4i", 1, n+1, n+1, n+1))
            np.stack((i/n+shift, j+k/n-.5, k/n)).tofile(f)
        prefix = path/f"impulse-{n}"
        execute([*cmd, "--run", inputs, "avwis.run.steps=2", "avwis.run.dt=0.01",
                 "avwis.run.nu=0", "avwis.run.force=0 0 -0.01", "avwis.run.rate=0 0 1",
                 "avwis.run.source=user", "avwis.run.snapshot="+str(prefix)])
        with h5py.File(str(prefix)+".2.h5") as f:
            # Euler applies a uniform z impulse on step one and a pure gradient on step two.
            u = np.stack([f[c][:] for c in "uvw"])
            u[2] += 1.e-4
            if not (np.max(abs(u)) < 5.e-12 and abs(math.fsum(f["qx"][:,:,0].ravel())) < 5.e-12):
                raise ValueError(("periodic gradient", n, np.max(abs(u))))

    # Triangular map with two shears. V = dx*dy*dz even on unequal cells.
    # Integrate the actual sampled source, independently of the pressure solve.
    inputs = setup(path, 4, 2, False)
    shift = np.array([0., .035, .015, -.02, 0.])
    y = np.array([0., .2, .5, .7, 1.])
    z = np.array([0., .3, .45, .7, 1.])
    small_grid(path, lambda i, j, k: (i/4+shift[k], y[j]+shift[i], z[k]))
    yc = .5*(y[1:]+y[:-1])[:, None] + .5*(shift[1:]+shift[:-1])
    volume = .25*np.diff(z)[:, None, None]*np.diff(y)[None, :, None]
    rate = np.sum(volume*(1+np.cos(math.tau*yc)))
    for method in ("euler", "midpoint", "rk3", "imex"):
        prefix = path/("momentum-"+method)
        execute([*cmd, "--run", inputs, "avwis.run.steps=3", "avwis.run.dt=0.01",
                 "avwis.run.integrator="+method, "avwis.run.nu=0.01", "avwis.run.rate=0 0 1",
                 "avwis.run.source=user", "avwis.run.snapshot="+str(prefix)])
        with h5py.File(str(prefix)+".3.h5") as f:
            expected = rate*(3 if method == "euler" else 4.5)*.01**2
            total = np.array([math.fsum((volume*f[c][:]).ravel()) for c in "uvw"])
            if not np.max(abs(total-[0, 0, expected])) < 5.e-13:
                raise ValueError(("periodic momentum", method, total, expected))


def open_channel(path, cmd):
    import h5py
    import numpy as np
    n = 8
    cfg = setup(path, n, 4, True)
    k, j, i = np.indices((n+1,)*3)
    y = (j/n)**1.5

    def grid(height):
        bump = height*np.sin(np.pi*k/n)**2
        with (path/"nodes.dat").open("wb") as f:
            f.write(struct.pack("=4i", 1, n+1, n+1, n+1))
            np.stack((i/n, y+(1-y)*bump, k/n)).tofile(f)

    args = [*cmd, "--run", cfg, "avwis.periodic=1 0 0", "avwis.bc.zlo=inlet",
            "avwis.bc.zlo.velocity=0 0 1", "avwis.run.integrator=midpoint",
            "avwis.run.steps=2", "avwis.run.dt=0.001", "avwis.run.nu=0"]
    pressure = ["avwis.bc.zhi=pressure", "avwis.bc.zhi.pressure=2"]
    balance = ["avwis.bc.zhi=balance"]
    # A uniform Cartesian velocity and the streamfunction seed differ on
    # a duct sheared in x. Never silently replace an explicit initial speed.
    with (path/"nodes.dat").open("wb") as f:
        f.write(struct.pack("=4i", 1, n+1, n+1, n+1))
        np.stack((i/n+k/(8*n), j/n, k/n)).tofile(f)
    for outlet in (pressure, balance):
        execute([*args, *outlet, "avwis.velocity=0 0 1"], "invalid mapped inlet")
    grid(0)
    # Constant axial forcing balanced exactly by a linear pressure,
    # including the half-cell at the nonzero Dirichlet exit.
    execute([*args, *pressure, "avwis.run.force=0 0 1", f"avwis.run.snapshot={path}/linear"])
    with h5py.File(path/"linear.2.h5") as f:
        p = 1+(np.arange(n)+.5)/n
        if not (np.max(abs(f["pressure"][:]-p[:, None, None])) < 5e-10
                and np.max(abs(f["w"][:]-1)) < 5e-12):
            raise ValueError("incorrect outlet trace or increment")

    grid(.04)
    profile = ["avwis.run.initial=poiseuille", "avwis.run.inlet=parabolic", "avwis.run.nu=.01"]
    execute([*args, *profile, *pressure, "avwis.run.integrator=imex"], "invalid mapped inlet")
    eta = y[0, :, 0]
    inlet = np.diff(eta**2*(3-2*eta))/n
    execute([*cmd, "--check", *args[len(cmd)+1:], *profile, *balance])
    for exit_args in (pressure, balance):
        prefix = path/exit_args[0].split("=")[1]
        run = [*args, *profile, *exit_args]
        execute([*run, f"avwis.run.snapshot={prefix}", f"avwis.run.checkpoint={prefix}-c",
                 "avwis.run.interval=1"])
        execute([*run, f"avwis.run.restart={prefix}-c.1.h5", "avwis.max_grid_size=8",
                 f"avwis.run.snapshot={prefix}-continued"])
        with h5py.File(f"{prefix}.2.h5") as f, h5py.File(f"{prefix}-continued.2.h5") as g:
            x, v, z = (f[c][:] for c in ("qx", "qy", "qz"))
            net = np.roll(x, -1, axis=2)-x + np.diff(v, axis=1) + np.diff(z, axis=0)
            if not (np.max(abs(z[0]-inlet[:, None])) < 5e-15
                    and np.max(abs(z.sum(axis=(1, 2))-1)) < 5e-12
                    and np.all(v[:, (0, -1)] == 0) and np.max(abs(net)) < 5e-14):
                raise ValueError("open section flux")
            for key in ("qx", "qy", "qz", "pressure", "u", "v", "w", "clock"):
                if not np.max(abs(f[key][:]-g[key][:])) < 5e-10:
                    raise ValueError(("open restart", key))
    execute([*args, *profile, *pressure, "avwis.run.restart="+str(path/"balance-c.1.h5")],
            "metadata mismatch")
    with (path/"nodes.dat").open("wb") as f:
        f.write(struct.pack("=4i", 1, n+1, n+1, n+1))
        np.stack((i/n, y, k/n+.005*y)).tofile(f)
    execute([*args, *pressure], "rectangular z inlet")

    # A straight duct can have different strip areas at adjacent sections.
    # Copying the donor discharge preserves total flow but corrupts free stream.
    eta = j/n
    with (path/"nodes.dat").open("wb") as f:
        f.write(struct.pack("=4i", 1, n+1, n+1, n+1))
        np.stack((i/n, eta+.125*(k/n)*eta*(1-eta), k/n)).tofile(f)
    for exit_args, level in ((pressure, 2), (balance, 0)):
        for dt in (.001, .0005):
            prefix = path/f"free-{level}-{dt}"
            execute([*args, *exit_args, "avwis.run.steps=1", f"avwis.run.dt={dt}",
                     f"avwis.run.snapshot={prefix}"])
            with h5py.File(f"{prefix}.1.h5") as f:
                for name, exact in (("u", 0), ("v", 0), ("w", 1), ("pressure", level)):
                    if not np.max(abs(f[name][:]-exact)) < 5e-12:
                        raise ValueError(("free stream at outlet", name, dt))

    # Subtracting two cumulative integrals would erase the last strip.
    eps = 2.**-30
    setup(path, 4, 4, True)
    small_grid(path, lambda i, j, k: (i/4, (0., .25, .5, 1-eps, 1.)[j], k/4))
    execute([*args, *pressure, *profile, "avwis.run.nu=0", "avwis.run.steps=1",
             f"avwis.run.snapshot={path}/thin"])
    with h5py.File(path/"thin.1.h5") as f:
        top = .25*eps**2*(3-2*eps)
        if not np.max(abs(f["qz"][:, -1, :]/top-1)) < 5e-12:
            raise ValueError("lost top strip discharge")


def advance(path, ranks, cmd, hdf5, custom_udf=False):
    stretched_walls(path, cmd, hdf5)
    if hdf5:
        open_channel(path, cmd)
    n = 12
    dt = .00025
    nu = .01
    inputs = setup(path, n, 4, True)
    run = [*cmd, "--run", inputs, f"avwis.run.dt={dt}", f"avwis.run.nu={nu}"]

    def steps(count, *args, reuses=0):
        lines = execute([*run, f"avwis.run.steps={count}", *args])
        rows = [dict(item.split("=", 1) for item in s.split()[2:])
                for s in lines if s.startswith("AVWiS step ")]
        if len(rows) != count:
            raise ValueError(lines)
        for i, r in enumerate(rows, 1):
            if (int(r["ranks"]) != ranks or int(r["step"]) != i or int(r["pressure_reuses"]) != reuses
                    or float(r["time"]) != i*dt or float(r["pressure_time"]) != (i-.5)*dt
                    or not 0 <= float(r["divergence"]) <= 5.e-11
                    or not abs(float(r["mass"])) <= 5.e-11
                    or not 0 <= float(r["relative_residual"]) <= 1.e-12):
                raise ValueError(r)
        return rows[-1]

    # At rest, only the two moving walls supply z momentum. The chord slope
    # enters twice, via area and the inverse distance to the wall.
    speed = "0 0 1"
    row = steps(1, "avwis.bc.ylo.velocity="+speed, "avwis.bc.yhi.velocity="+speed)
    slope = 2*.035*n*math.sin(math.pi/n)
    expected = dt * nu * 2 * (8/3) * n * (1 + .5*slope**2)
    if not math.isclose(float(row["mean_w"]), expected, rel_tol=1.e-12):
        raise ValueError((row, expected))

    for method in ("midpoint", "rk3"):
        prefix = path/method
        args = ["avwis.run.snapshot="+str(prefix)] if hdf5 else []
        row = steps(3, "avwis.run.integrator="+method, "avwis.run.force=1 0 0.25", *args)
        if not (int(row["iterations"]) > 0 and 0 < float(row["mean_w"]) < 3*dt*.25):
            raise ValueError(row)
        if hdf5:
            import h5py
            import numpy as np
            with h5py.File(str(prefix)+".3.h5") as f:
                qx, qy, qz = (f[key][:] for key in ("qx", "qy", "qz"))
                div = ((np.roll(qx, -1, axis=2) - qx) + np.diff(qy, axis=1)
                       + (np.roll(qz, -1, axis=0) - qz))
                if (np.any(qy[:, (0, -1), :] != 0.) or not np.max(np.abs(div))*n**3 <= 5.e-11
                        or not abs(f["pressure"][:].mean()) < 1.e-12
                        or not np.max(np.abs(f["pressure"][:])) > 1.e-4):
                    raise ValueError("wall flux, divergence or pressure")

    for arg, reason in (("avwis.bc.ylo.velocity=1 0 0", "tangential"),
                        ("avwis.bc.yhi=slip", "no-slip"),
                        ("avwis.run.initial=poiseuille", "uniform initial")):
        execute([*run, "avwis.run.steps=1", arg], reason)
    execute([*run, "avwis.run.steps=1", "avwis.run.force=1 0 0", "avwis.run.max_iter=1"],
            "rejected at step=0")
    # Under a constant force a closed box should develop exactly the linear
    # physical pressure. Exercise z walls, corners and two-layer boundary Boxes.
    if hdf5:
        file = Path(inputs)
        file.write_text(file.read_text().replace("1 0 1", "0 0 0")
                        + "avwis.bc.xlo=wall\navwis.bc.xhi=wall\n"
                        + "avwis.bc.zlo=wall\navwis.bc.zhi=wall\n")
        prefix = path/"closed"
        steps(1, "avwis.run.force=1 -0.5 0.25", "avwis.max_grid_size=2",
              "avwis.run.snapshot="+str(prefix))
        with h5py.File(str(prefix)+".1.h5") as f:
            k, j, i = np.indices((n,n,n))
            shift = .035*np.sin(math.tau*(i+.5)/n)*math.cos(math.pi/n)
            exact = (i+.5)/n - .5*((j+.5)/n + shift) + .25*(k+.5)/n
            error = np.max(abs(f["pressure"][:] - (exact-exact.mean())))
            if not error < 5.e-11 or not all(np.max(abs(f[c][:])) < 5.e-12 for c in "uvw"):
                raise ValueError(("linear hydrostatic pressure", error))
            print("hydrostatic", error, flush=True)

        # Check the actual stage pressure, independently of the logged time.
        m = 6
        setup(path, m, 2, True)
        file.write_text(file.read_text().replace("1 0 1", "0 0 0")
                        + "avwis.bc.xlo=wall\navwis.bc.xhi=wall\n"
                        + "avwis.bc.zlo=wall\navwis.bc.zhi=wall\n")
        k, j, i = np.indices((m, m, m))
        x = (i+.5)/m
        y = (j+.5)/m + .035*np.sin(math.tau*x)*math.cos(math.pi/m)
        z = (k+.5)/m
        for method in ("midpoint", "rk3", "imex"):
            prefix = path/("rate-"+method)
            # Only the IMEX half step has an inner pressure for this full predictor.
            steps(2, "avwis.run.integrator="+method, "avwis.run.force=1 -0.5 0.25",
                  "avwis.run.rate=2 1 -3", "avwis.run.snapshot="+str(prefix),
                  "avwis.run.interval=1", reuses=int(method == "imex"))
            for step in (1, 2):
                t = (step-.5)*dt
                exact = (1+2*t)*x + (-.5+t)*y + (.25-3*t)*z
                with h5py.File(f"{prefix}.{step}.h5") as f:
                    error = np.max(abs(f["pressure"][:] - (exact-exact.mean())))
                    if (not error < 5.e-11 or not all(np.max(abs(f[q][:])) < 5.e-12
                                                     for q in ("qx", "qy", "qz"))):
                        raise ValueError((method, step, error))
                    print("stage pressure", method, step, error, flush=True)

        velocity = (.5, -.25, .125)
        for box in (8, 4):
            setup(path, 8, box, False)
            prefix = path/f"free-{box}"
            steps(2, "avwis.velocity="+" ".join(map(str, velocity)),
                  "avwis.run.integrator=midpoint", "avwis.run.snapshot="+str(prefix))
            free_stream(path, prefix, 8, velocity)

        shear_step(path, cmd)
        if not custom_udf:
            periodic_impulse(path, cmd)

    # A constant Cartesian force must also work without physical walls.
    setup(path, n, 4, False)
    row = steps(2, "avwis.run.integrator=rk3", "avwis.run.force=0 0 1")
    if not math.isclose(float(row["mean_w"]), 2*dt, rel_tol=1.e-11):
        raise ValueError(row)

    setup(path, 4, 2, True)
    for origin in (0., float(2**52)):
        small_grid(path, lambda i, j, k: (i, origin+3*j, k))
        row = steps(1, "avwis.bc.ylo.velocity="+speed, "avwis.bc.yhi.velocity="+speed)
        if not math.isclose(float(row["mean_w"]), dt*nu*2*(8/9)/12, rel_tol=1.e-12):
            raise ValueError((origin, row))

    # Equal and opposite normal velocities at the edge would cancel in div.
    def edge(i, j, k):
        delta = (0., .125, 0., -.125, 0.)[i] if j == k == 0 else 0.
        return i, j+delta, k-delta

    small_grid(path, edge)
    execute([*run, "avwis.periodic=1 0 0", "avwis.bc.zlo=wall", "avwis.bc.zhi=wall",
             "avwis.run.steps=1", "avwis.velocity=1 0 0"], "initial velocity must be tangential")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--hdf5", action="store_true")
    parser.add_argument("--custom-udf", action="store_true")
    parser.add_argument("ranks", type=int)
    parser.add_argument("probe")
    parser.add_argument("app")
    parser.add_argument("prefix", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        pressure(root, args.ranks, [*args.prefix, args.probe],
                 (12, 16, 20) if args.debug else (16, 24, 32))
        if args.run:
            advance(root, args.ranks, [*args.prefix, args.app], args.hdf5, args.custom_udf)
