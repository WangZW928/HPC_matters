"""Exercise the application, including nonzero projections and a changed restart layout."""
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from process_check import run_checked

app, pilot, cases, io, ranks, *launcher = sys.argv[1:]


def run(case, *args, fail=None, single=False, accepted=0):
    options = [a if a.startswith("avwis.") else "avwis.run." + a for a in args]
    command = [app, "--run", str(Path(cases) / case), *options]
    result = run_checked(command if single else [*launcher, *command], timeout=120, rejection=fail)
    text = result.stdout
    rows = [dict(field.split("=", 1) for field in line.split()[2:])
            for line in text.splitlines() if line.startswith("AVWiS step ")]
    if fail:
        if [int(r["step"]) for r in rows] != list(range(1, accepted+1)):
            raise ValueError(text)
        return
    if result.returncode or not rows or text.count("AVWiS run ") != 1:
        raise ValueError(text)
    method = next((s.split("=")[1] for s in options if s.startswith("avwis.run.integrator=")), "euler")
    report, = [line for line in text.splitlines() if line.startswith("AVWiS run ")]
    check("integrator="+method in report.split(), report)
    for row in rows:
        if (not all(math.isfinite(float(v)) for v in row.values())
                or int(row["ranks"]) != (1 if single else int(ranks))
                or not 0 <= float(row["divergence"]) <= 5.e-11
                or abs(float(row["mass"])) > 5.e-12
                or not 0 <= float(row["relative_residual"]) <= 1.e-12
                or float(row["seconds"]) <= 0 or int(row["peak_fab_bytes"]) <= 0):
            raise ValueError(row)
    return rows


def check(ok, data):
    if not ok:
        raise ValueError(data)


def compare(left, right):
    import h5py
    import numpy as np
    with h5py.File(left) as a, h5py.File(right) as b:
        for k in ("pressure", "qx", "qy", "qz", "u", "v", "w"):
            check(a[k].shape == b[k].shape == (16, 16, 16), k)
            err = np.max(np.abs(a[k][:] - b[k][:]))
            check(err <= 5.e-11, (k, err))
        check(np.array_equal(a["clock"][:], b["clock"][:]), left)
        check(abs(a["pressure"][:].mean()) < 5.e-12, left)
        div = sum(np.roll(a[k][:], -1, axis=d) - a[k][:] for d, k in enumerate(("qz", "qy", "qx")))
        check(np.max(np.abs(div)) * 16**3 <= 5.e-11, left)


def check_multistage(directory, name):
    import h5py
    import numpy as np
    directory = directory / name
    directory.mkdir()
    method = "integrator=" + name
    n = 16
    theta = 2*math.pi/n
    center = (np.arange(n)+.5)*theta
    # At fixed mesh spacing compare to the continuous-time discrete modes.
    # Projecting the vortex removes its quadratic advection exactly. The
    # pressure still contains the center interpolation factors. The face
    # Laplacian acts on q directly, with no normal averaging in viscosity.
    c2 = math.cos(theta/2)**2
    diffusion = -.04*n*n*math.sin(theta/2)**2
    shear = diffusion - 1j*n*math.sin(theta)
    decay = 2*diffusion
    mode = np.cos(2*center)
    pressure = .25*c2*math.cos(theta)*(mode[:, None]+mode[None, :])
    errors = []
    for steps in (4, 8, 16):
        t = .032
        dt = t/steps
        path = str(directory / f"rk{steps}")
        args = [method, f"steps={steps}", f"dt={dt}"]
        run("vortex", *args, "initial=shear", "snapshot="+path)
        with h5py.File(f"{path}.{steps}.h5") as f:
            v = np.exp(1j*center+shear*t).imag
            shear_error = np.max(np.abs(f["v"][:]-v))
        run("vortex", *args, "snapshot="+path+"-vortex")
        with h5py.File(f"{path}-vortex.{steps}.h5") as f:
            amp = math.exp(decay*t)
            u = amp*np.cos(center[:, None])*np.sin(theta*np.arange(n))
            p = math.exp(2*decay*(t-.5*dt))*pressure
            errors.append([shear_error, np.max(np.abs(f["qx"][:]*n*n-u)),
                           np.max(np.abs(f["pressure"][:]-p))])
    order = np.log2(np.array(errors[:-1])/np.array(errors[1:]))
    print(name, "errors (shear, vortex face speed, pressure)", errors, "orders", order)
    lower = [2.9, 2.9, 1.9] if name == "rk3" else [1.9]*3
    check(np.all(np.isfinite(order)) and np.all(order > lower), (errors, order))

    direct = str(directory / "direct")
    split = str(directory / "half")
    resume = str(directory / "resume")
    run("vortex", method, "snapshot="+direct)
    run("vortex", method, "steps=2", "checkpoint="+split, single=True)
    restart_path = "restart="+split+".2.h5"
    run("vortex", method, restart_path, "avwis.max_grid_size=4", "snapshot="+resume)
    compare(direct+".4.h5", resume+".4.h5")
    run("vortex", restart_path, fail="metadata")
    if name == "rk3":
        run("vortex", "integrator=midpoint", restart_path, fail="metadata")
        # With this ramp q1 is at rest and q2 exceeds the limit.
        run("vortex", method, "initial=uniform", "dt=.1", "force=0 0 0", "rate=0 0 40",
            "max_cfl=.15", "checkpoint="+str(directory / "cfl"), "interval=1",
            fail="rejected at step=0 advective CFL exceeds run.max_cfl at stage=2")
        # Here the full-step integral vanishes, but q1 violates the bound.
        run("vortex", method, "initial=uniform", "dt=.1", "force=0 0 2", "rate=0 0 -40",
            "steps=1", "max_cfl=.15", "checkpoint="+str(directory / "cfl"),
            fail="rejected at step=0 advective CFL exceeds run.max_cfl at stage=1")
        check(not list(directory.glob("cfl*")), directory)
    # First stage is finite. The following source evaluation overflows.
    reject = directory / "rejected"
    run("vortex", method, "initial=uniform", "dt=4", "force=0 0 0", "rate=0 0 1e308",
        "checkpoint="+str(reject), "interval=1", fail="rejected at step=0")
    check(not list(directory.glob("rejected*")), reject)


def restart(directory):
    import h5py
    base = str(directory / "direct")
    split = str(directory / "split")
    resumed = str(directory / "resumed")
    run("vortex", "snapshot="+base)
    run("vortex", "checkpoint="+split, "steps=2", "interval=1", single=True)
    src = split+".2.h5"
    run("vortex", "integrator=midpoint", "restart="+src, fail="metadata")
    check(Path(split+".1.h5").is_file(), split)
    rows = run("vortex", "avwis.max_grid_size=4", "restart="+src, "snapshot="+resumed)
    check([int(d["step"]) for d in rows] == [3, 4], rows)
    compare(base+".4.h5", resumed+".4.h5")
    # Restart reads the full state, independent of the seed used on step zero.
    changed = str(directory / "changed")
    run("vortex", "restart="+src, "initial=uniform", "avwis.velocity=1 2 3", "snapshot="+changed,
        "checkpoint="+changed+"-chk", "interval=1")
    compare(base+".4.h5", changed+".4.h5")
    with h5py.File(src) as origin, h5py.File(base+".4.h5") as direct:
        with h5py.File(changed+"-chk.3.h5") as checkpoint, h5py.File(changed+".4.h5") as snapshot:
            check(bytes(checkpoint["metadata"][:]) == bytes(origin["metadata"][:]), changed)
            check(bytes(snapshot["metadata"][:]) == bytes(direct["metadata"][:]), changed)
    # One Box leaves an empty rank. A size of six creates 27 Boxes with
    # uneven ownership. Both layouts must reconstruct shared and periodic faces.
    one = str(directory / "one")
    uneven = str(directory / "uneven")
    run("vortex", "avwis.max_grid_size=16", "steps=2", "checkpoint="+one)
    run("vortex", "avwis.max_grid_size=6", "restart="+one+".2.h5", "steps=3",
        "rtol=5e-13", "max_iter=250", "div_tol=4e-11", "checkpoint="+uneven)
    run("vortex", "avwis.max_grid_size=16", "restart="+uneven+".3.h5", "snapshot="+one)
    compare(base+".4.h5", one+".4.h5")
    with h5py.File(one+".2.h5", "r+") as f:
        meta = f["metadata"]
        raw = bytes(meta[:])
        check(raw.startswith(b"avwis-euler-v2 "), raw)
        meta[raw.index(b" bc=")+4] = ord("1")
    run("vortex", "restart="+one+".2.h5", fail="metadata")
    # Overwriting a completed output would lose the previous restart point.
    previous = Path(split+".1.h5").read_bytes()
    run("vortex", "checkpoint="+split, "steps=1", fail="cannot publish")
    check(Path(split+".1.h5").read_bytes() == previous, split)
    check(not list(directory.glob("*.partial.*")), directory)
    run("vortex", "restart="+base+".4.h5", "steps=5", fail="metadata")
    run("vortex", "restart="+src, "nu=0.02", fail="metadata")
    run("vortex", "restart="+src, "steps=1", fail="clock")
    run("vortex", "restart="+src, "force=0 0 0", fail="metadata")
    with h5py.File(src, "r+") as f, h5py.File(split+".1.h5") as first:
        original_clock = f["clock"][:]
        f["clock"][:] = first["clock"][:]
    run("vortex", "restart="+src, fail="checksum")
    with h5py.File(src, "r+") as f:
        n = 2**26
        f["clock"][:] = [n, (n+1)*.001, .001, (n-.5)*.001]
    run("vortex", "restart="+src, "steps="+str(n), fail="clock")
    with h5py.File(src, "r+") as f:
        f["clock"][:] = original_clock
        original = f["pressure"][0, 1, 2]
        f["pressure"][0, 1, 2] = original + .5
    run("vortex", "restart="+src, fail="checksum")
    with h5py.File(src, "r+") as f:
        f["pressure"][0, 1, 2] = original
        f["qx"][0, 1, 2] = float("nan")
    run("vortex", "restart="+src, fail="invalid field or transfer")
    run("inlet", "snapshot="+split)
    with h5py.File(split+".3.h5") as f:
        check(f["qz"].shape == (9, 16, 8) and f["qy"].shape == (8, 17, 8), list(f))
        for j in range(16):
            y = (j+.5)/16
            for k in (0, -1):
                check(max(abs(f["qz"][k, j, :]*128 - 6*y*(1-y))) < 5.e-12, (j, k))


def check_geometry(directory):
    import h5py
    import numpy as np
    # Non-unit channel, shifted walls and explicit axes. The inlet depends
    # on wall distance, not the coordinate origin or the number of Boxes.
    xyz = directory / "channel.xyz"
    axes = [np.linspace(0, 4, 9), np.linspace(-1, 1, 17), np.linspace(0, 3, 9)]
    def write_grid():
        with xyz.open("w") as f:
            print(9, 17, 9, file=f)
            for d, axis in enumerate(axes):
                for value in axis:
                    print(*(value if q == d else 0 for q in range(3)), file=f)
    write_grid()
    grid = ["avwis.grid_format=xyz", "avwis.grid_file="+str(xyz)]
    out = str(directory / "channel")
    run("inlet", *grid, "steps=1", "force=0 0 0.03", "checkpoint="+out)
    run("inlet", *grid, "restart="+out+".1.h5", "force=0 0 0.03", "avwis.max_grid_size=4",
        "initial=uniform", "avwis.velocity=1 2 3", "snapshot="+out)
    run("inlet", *grid, "restart="+out+".1.h5", "force=0 0 0.03", "initial=uniform",
        "bulk=2", "avwis.bc.zlo.velocity=0 0 2", "avwis.bc.zhi.velocity=0 0 2", fail="metadata")
    with h5py.File(out+".3.h5") as f:
        for d, key in enumerate(("x_nodes", "y_nodes", "z_nodes")):
            check(np.array_equal(f[key][:], axes[d]), key)
        eta = (np.arange(16)+.5)/16
        expected = 6*eta*(1-eta)
        for k in (0, -1):
            check(np.max(np.abs(f["qz"][k, :, :]*16-expected[:, None])) < 5.e-12, k)
    axes[1][1] += .01
    write_grid()
    run("inlet", *grid, "restart="+out+".1.h5", "force=0 0 0.03", fail="coordinate mismatch")
    shifted = ["avwis.length=4 2 3", "avwis.origin=0 -1 0"]
    run("inlet", *shifted, "steps=1", "force=0 0 0.03", "checkpoint="+out+"-analytic")
    run("inlet", *shifted, "avwis.length=4 3 3", "force=0 0 0.03",
        "restart="+out+"-analytic.1.h5", fail="metadata")

    # Here a half-width is below the resolution of the absolute coordinate.
    # All nodes are exact. Translating the grid must preserve both sections.
    origin = 2**48
    axes[:] = [np.arange(9)/8, origin + np.arange(17)/16, np.arange(9)/8]
    write_grid()
    for prefix, params in (("translated", [f"avwis.origin=0 {origin} 0"]), ("imported", grid)):
        path = str(directory / prefix)
        run("inlet", *params, "steps=1", "snapshot="+path)
        with h5py.File(path+".1.h5") as f:
            for k in (0, -1):
                check(np.all(f["qz"][k, :, :]*128 == expected[:, None]), (prefix, k))

    # A moving lid drives positive tangential flow and a nontrivial pressure.
    rows = run("lid", "snapshot="+out)
    check(int(rows[-1]["iterations"]) > 0, rows)
    with h5py.File(out+".2.h5") as f:
        check(np.mean(f["u"][:, -1, :]) > 0, "missing lid shear")
        for key, d in (("qx", 2), ("qy", 1)):
            check(np.all(np.take(f[key][:], [0, -1], axis=d) == 0), key)
    run("lid", "avwis.bc.yhi.velocity=0 1 0", fail="tangential")


# Roundoff from a different multiplication order on the end sections
# is amplified by the short axial spacing when computing divergence.
rows = run("inlet", "avwis.n_cell=8 8 8", "avwis.max_grid_size=4",
           "avwis.length=1.5 1 1e-5", "bulk=1.1",
           "avwis.bc.zlo.velocity=0 0 1.1", "avwis.bc.zhi.velocity=0 0 1.1",
           "nu=0", "force=0 0 0", "dt=1e-8")
check(all(float(row["divergence"]) == 0 for row in rows), rows)

for speed in ("-1", "0"):
    run("inlet", "bulk="+speed, "avwis.bc.zlo.velocity=0 0 "+speed,
        "avwis.bc.zhi.velocity=0 0 "+speed, fail="positive bulk")

if not launcher:
    for key in ("nu=0", "steps=11", "dt=0.01", "force=0 0 1", "max_cfl=1e-8"):
        run_checked([pilot, "--check", str(Path(cases).parent/"laminar_channel"/"periodic"),
                     "avwis.run."+key], timeout=45, rejection="unsupported research fixture")

rows = run("vortex")
check([int(d["step"]) for d in rows] == [1, 2, 3, 4], rows)
check(int(rows[0]["iterations"]) > 0, rows)
check([int(d["pressure_reuses"]) for d in rows] == [0, 1, 1, 1], rows)
run("vortex", "integrator=unknown", fail="run.integrator")
for method in ("midpoint", "rk3", "imex"):
    for row in run("vortex", "integrator="+method, "max_cfl=.05"):
        t = int(row["step"])*.001
        check(abs(float(row["mean_w"]) - (.25*t+t*t)) < 5.e-12, row)
        check(abs(float(row["pressure_time"]) - (t-.0005)) < 1.e-15, row)
        check(int(row["iterations"]) > 0, row)
    run("lid", "integrator="+method)
    if method == "imex":
        run("inlet", "integrator=imex", fail="imex requires periodic")
    else:
        run("inlet", "integrator="+method)
run("vortex", "max_cfl=0", fail="run.max_cfl")
run("vortex", "max_cfl=.001", fail="advective CFL")
check([int(r["step"]) for r in run("vortex", "log_interval=3")] == [3, 4], rows)
run("vortex", "log_interval=0", fail="log_interval")
run("vortex", "bulk=1", fail="run.bulk")
run("vortex", "log_interval=3", "max_iter=1", fail="rejected at step=0")
for i, row in enumerate(rows, 1):
    expected = sum(.001*(.25+2*j*.001) for j in range(i))
    check(abs(float(row["mean_w"]) - expected) <= 5.e-12, row)
    check(abs(float(row["pressure_time"]) - (i-.5)*.001) < 1.e-15, row)
for row in run("inlet"):
    for k in ("inflow", "outflow"):
        check(abs(float(row[k]) - (1+.5/16**2)) <= 5.e-12, row)
short = run("vortex", "stop_time=.002")
check(len(short) == 2 and float(short[-1]["time"]) == .002, short)
run("vortex", "stop_time=.0025", fail="stop_time")
run("vortex", "dt=0", fail="dt")
run("vortex", "avwis.shear=0.1", fail="orthogonal")
run("vortex", "typo=1", fail="unknown input")
run("vortex", "max_iter=1", fail="rejected at step=0")
with TemporaryDirectory() as tmp:
    if io == "ON":
        run("vortex", "max_iter=1", "checkpoint="+tmp+"/bad", fail="rejected at step=0")
        check(not list(Path(tmp).iterdir()), tmp)
        # A finite source at t=0 overflows at the next left endpoint.
        run("vortex", "initial=uniform", "dt=2", "force=0 0 0", "rate=0 0 1e308",
            "checkpoint="+tmp+"/last", "interval=1", fail="rejected at step=1", accepted=1)
        check([p.name for p in Path(tmp).iterdir()] == ["last.1.h5"], tmp)
        restart(Path(tmp))
        check_geometry(Path(tmp))
        for method in ("midpoint", "rk3", "imex"):
            check_multistage(Path(tmp), method)
    else:
        run("vortex", "snapshot="+tmp+"/bad", fail="HDF5")
