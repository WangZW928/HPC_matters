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
    result = run_checked(command if single else [*launcher, *command], timeout=120)
    text = result.stdout
    rows = [dict(field.split("=", 1) for field in line.split()[2:])
            for line in text.splitlines() if line.startswith("AVWiS step ")]
    if fail:
        if (result.returncode != 2 or "AVWiS error" not in text or fail not in text
                or [int(r["step"]) for r in rows] != list(range(1, accepted+1))):
            raise ValueError(text)
        return
    if result.returncode or not rows or text.count("AVWiS run ") != 1:
        raise ValueError(text)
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


def restart(directory):
    import h5py
    base = str(directory / "direct")
    split = str(directory / "split")
    resumed = str(directory / "resumed")
    run("vortex", "snapshot="+base)
    run("vortex", "checkpoint="+split, "steps=2", "interval=1", single=True)
    src = split+".2.h5"
    check(Path(split+".1.h5").is_file(), split)
    rows = run("vortex", "avwis.max_grid_size=4", "restart="+src, "snapshot="+resumed)
    check([int(d["step"]) for d in rows] == [3, 4], rows)
    compare(base+".4.h5", resumed+".4.h5")
    # Restart reads the full state, independent of the seed used on step zero.
    changed = str(directory / "changed")
    run("vortex", "restart="+src, "initial=uniform", "avwis.velocity=1 2 3", "snapshot="+changed)
    compare(base+".4.h5", changed+".4.h5")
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
    for key in ("nu=0", "steps=11", "dt=0.01", "force=0 0 1"):
        result = run_checked([pilot, "--check", str(Path(cases).parent/"laminar_channel"/"periodic"),
                              "avwis.run."+key], timeout=45)
        check(result.returncode == 2 and "unsupported research fixture" in result.stdout, result.stdout)

rows = run("vortex")
check([int(d["step"]) for d in rows] == [1, 2, 3, 4], rows)
check(int(rows[0]["iterations"]) > 0, rows)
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
    else:
        run("vortex", "snapshot="+tmp+"/bad", fail="HDF5")
