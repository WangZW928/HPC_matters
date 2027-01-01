"""Fixed-mesh time studies are in check_runtime. Here refine x,y at fixed dt.

Ghia, Ghia & Shin, JCP 48 (1982), Tables I and II, Re=100.
https://doi.org/10.1016/0021-9991(82)90058-4
Data cross-checked against Sandia SIERRA/Fuego 5.22, Table 22.1-1.
Marchi, Suero & Araki, J. Braz. Soc. Mech. Sci. Eng. 31 (2009),
The lid-driven square cavity flow, Table 6, Re=100 (interior samples).
"""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from process_check import run_checked

HERE = Path(__file__).resolve().parent
CASES = HERE.parents[1] / "cases/runtime"
FIELDS = ("u", "v", "w", "qx", "qy", "qz", "pressure")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify_log(folder, steps, dt):
    status = folder / "returncode"
    check(status.is_file() and status.read_text().strip() == "0", f"unsuccessful run in {folder}")
    log = (folder / "steps").read_text().splitlines()
    summaries = [line for line in log if line.startswith("AVWiS run ")]
    check(len(summaries) == 1 and "integrator=midpoint" in summaries[0].split()
          and f"steps={steps}" in summaries[0].split(), f"incomplete run in {folder}")
    summary = dict(pair.split("=", 1) for pair in summaries[0].split()[2:])
    backend, ranks = summary["backend"], int(summary["ranks"])
    check(backend in ("serial", "mpi", "cuda") and ranks > 0
          and (backend != "serial" or ranks == 1) and summary["precision"] == "fp64"
          and float(summary["time"]) == steps*dt and float(summary["dt"]) == dt, summary)
    rows = [dict(pair.split("=", 1) for pair in line.split()[2:])
            for line in log if line.startswith("AVWiS step ")]
    check([int(r["step"]) for r in rows] == list(range(1, steps+1)), "step sequence")
    check(all(int(r["ranks"]) == ranks and float(r["time"]) == i*dt
              and float(r["pressure_time"]) == (i-.5)*dt
              for i, r in enumerate(rows, start=1)), "inconsistent stage clock or rank count")
    check(all(float(r["dt"]) == dt and abs(float(r["mass"])) <= 5.e-11
              and 0 <= float(r["divergence"]) <= 5.e-11
              and 0 <= float(r["relative_residual"]) <= 1.e-12 for r in rows), "step limits")
    return backend, ranks, rows


def advance(app, folder, case, n, box, dt, steps, interval):
    # Never reuse a previous completion record or snapshot after a failed launch.
    folder.mkdir(parents=True, exist_ok=False)
    prefix = folder / f"{case}{n}"
    args = [app, "--run", str(CASES / case), f"avwis.n_cell={n} {n} 4",
            f"avwis.max_grid_size={box}", "avwis.run.integrator=midpoint",
            f"avwis.run.dt={dt}", f"avwis.run.steps={steps}",
            f"avwis.run.interval={interval}", "avwis.run.snapshot="+str(prefix)]
    if case == "vortex":
        args.extend(["avwis.run.force=0 0 0", "avwis.run.rate=0 0 0"])
    proc = run_checked(args, timeout=7200 if steps > 100 else 300)
    (folder / "steps").write_text(proc.stdout)
    (folder / "returncode").write_text(f"{proc.returncode}\n")
    check(proc.returncode == 0, proc.stdout[-1200:])
    verify_log(folder, steps, dt)
    return prefix


def verify_case(metadata, lid):
    label, kind, *tokens = metadata.split()
    check((label, kind) == ("avwis-midpoint-v1", "snapshot"), metadata)
    entries = [word.split("=", 1) for word in tokens if "=" in word]

    def numbers(key):
        return [float.fromhex(v) for k, v in entries if key == k]

    check(numbers("nu") == [.01] and numbers("initial") == [0 if lid else 3], metadata)
    check(numbers("periodic") == ([0, 0, 1] if lid else [1, 1, 1]), metadata)
    check(not any(k in ("length", "origin", "grid") for k, _ in entries), metadata)
    check(numbers("user_source") == [0], metadata)
    for key in ("velocity", "stretch", "force", "rate"):
        check(numbers(key) == [0.]*3, metadata)
    if lid:
        check(numbers("bc") == [1, 1, 1, 1, 0, 0], metadata)
        check(numbers("u") == [0.]*9+[1.]+[0.]*8, metadata)


def snapshot(prefix, n, step, dt, lid=False, row=None):
    with h5py.File(f"{prefix}.{step}.h5") as f:
        verify_case(f["metadata"][:].tobytes().decode(), lid)
        clock = f["clock"][:]
        check(np.array_equal(clock, [step, step*dt, dt, (step-.5)*dt]), clock)
        values = {k: f[k][:] for k in FIELDS}
    for k, field in values.items():
        expected = (4, n+int(lid and k == "qy"), n+int(lid and k == "qx"))
        check(field.shape == expected and np.isfinite(field).all(), (prefix, k, field.shape))
    net = np.zeros((4, n, n))
    for axis, key, component, area in ((2, "qx", "u", 1/(4*n)), (1, "qy", "v", 1/(4*n)),
                                       (0, "qz", "w", 1/(n*n))):
        q = values[key]
        if lid and axis:
            check(np.max(np.abs(q.take([0, -1], axis=axis))) == 0, "normal wall flux")
            lo = q.take(range(n), axis=axis)
            hi = q.take(range(1, n+1), axis=axis)
        else:
            lo, hi = q, np.roll(q, -1, axis=axis)
        net += hi-lo
        check(np.max(np.abs(values[component]-.5*(lo+hi)/area)) <= 5.e-12,
              f"inconsistent center velocity {component}")
    divergence = np.max(np.abs(net))*4*n*n
    check(divergence <= 5.e-11, "snapshot divergence")
    if row is not None:
        # These power-of-two meshes have exactly representable cell volumes.
        check(divergence == float(row["divergence"]), "log and snapshot divergence differ")
    check(abs(values["pressure"].mean()) < 5.e-12, "pressure gauge")
    if lid:
        check(max(np.max(np.abs(x-x[:1])) for x in values.values()) < 5.e-10,
              "spanwise asymmetry")
        check(np.max(np.abs(values["w"])) < 5.e-11, "spanwise flow")
    return values


def rms(values):
    return np.sqrt(np.mean(values**2))


def taylor_green(app, folder, steps):
    dt = .001
    errors = []
    for n in (16, 32, 64):
        prefix = advance(app, folder / f"tg{n}", "vortex", n, 16, dt, steps, steps)
        f = snapshot(prefix, n, steps, dt)
        node = np.arange(n)*2*math.pi/n
        c = node + math.pi/n
        # Face point samples. Evaluate pressure at its own half step.
        decay = 8*math.pi**2*.01
        a = math.exp(-decay*steps*dt)
        u = a*np.cos(c[:, None])*np.sin(node)
        v = -a*np.sin(node[:, None])*np.cos(c)
        p = .25*math.exp(-2*decay*(steps-.5)*dt)*(np.cos(2*c[:, None])+np.cos(2*c))
        energy = .5*sum(np.mean(f[k]**2) for k in ("u", "v", "w"))
        errors.append([rms(f["qx"]*4*n-u), rms(f["qy"]*4*n-v), rms(f["pressure"]-p),
                       abs(energy-.25*a*a)])
        check(max(np.abs(f[k]).max() for k in ("w", "qz")) < 5.e-11, "out-of-plane motion")
    errors = np.array(errors)
    check(np.all(errors > 0) and np.isfinite(errors).all(), errors)
    orders = np.log2(errors[:-1]/errors[1:])
    print("Taylor-Green t", steps*dt, "errors (u face, v face, p, energy)", errors, "orders", orders)
    check(np.min(orders) > 1.9 and np.max(errors[-1]) < .003, orders)


def transient_lid(app, folder):
    snapshots = []
    for box in (8, 16):
        prefix = advance(app, folder / f"box{box}", "lid", 32, box, .005, 8, 8)
        f = snapshot(prefix, 32, 8, .005, lid=True)
        check(f["u"][:, -1, 15:17].mean() > 0 and np.min(f["u"]) < 0, "lid forcing")
        snapshots.append(f)
    difference = max(np.max(np.abs(snapshots[0][k]-snapshots[1][k])) for k in FIELDS)
    print("lid Box 8 vs 16 max difference", difference)
    check(difference <= 5.e-11, difference)


def centerlines(f, n, reference):
    half = slice(n//2-1, n//2+1)
    uc = f["u"][:, :, half].mean(axis=(0, 2))
    vc = f["v"][:, half, :].mean(axis=(0, 1))
    # Include prescribed tangential wall velocities to bracket the outer samples.
    xy = np.r_[0., (np.arange(n)+.5)/n, 1.]
    u = np.interp(reference["y"], xy, np.r_[0., uc, 1.])
    v = np.interp(reference["x"], xy, np.r_[0., vc, 0.])
    return np.stack([u, v])


def compare_profiles(profiles, source):
    reference = np.genfromtxt(HERE / f"{source}_re100.csv", delimiter=",", names=True)
    check(len(reference) == 17, source)
    target = np.stack([reference["u"], reference["v"]])
    samples = np.array([centerlines(f, n, reference) for n, f in profiles])
    delta = np.abs(samples-target)
    # Endpoints are prescribed and do not count as independent data.
    errors = np.sqrt(np.mean(delta[:, :, 1:-1]**2, axis=2))
    maxima = np.max(delta, axis=(1, 2))
    temporal = np.max(np.abs(samples[1]-samples[2]))
    print(source, "RMS (u,v)", errors, "max", maxima, "32 time refinement", temporal, flush=True)
    check(temporal < 1.e-4, temporal)
    check(maxima[-1] < .02, maxima)
    return errors[[0, 1, 3]]


def steady(directories):
    profiles = []
    layouts = set()
    for folder, (n, rate) in zip(directories, LONG):
        dt = 1/rate
        backend, ranks, rows = verify_log(folder, 20*rate, dt)
        layouts.add((backend, ranks))
        check(len(layouts) == 1, f"mixed backends or rank counts: {layouts}")
        prefix = folder / f"lid{n}"
        a, b, f = [snapshot(prefix, n, t*rate, dt, lid=True, row=rows[t*rate-1])
                   for t in (18, 19, 20)]
        drift = [max(np.abs(hi[k]-lo[k]).max() for k in ("u", "v", "w"))
                 for lo, hi in ((a, b), (b, f))]
        profiles.append((n, f))
        print("lid", backend, ranks, n, dt, "drift", drift, flush=True)
        check(max(drift) < 1.e-5, drift)
    # Ghia's tabulation is an independent profile comparison. Its v errors
    # are nonmonotone. Use the finer extrapolated data for convergence.
    ghia = compare_profiles(profiles, "ghia")
    print("Ghia RMS changes", np.diff(ghia, axis=0))
    errors = compare_profiles(profiles, "marchi")
    check(np.all(errors > 0), errors)
    orders = np.log2(errors[:-1]/errors[1:])
    print("Marchi RMS orders", orders)
    check(np.all(orders > 1.5), orders)


LONG = ((16, 200), (32, 200), (32, 400), (64, 400))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("app", type=Path, nargs="?")
    parser.add_argument("--wave-steps", type=int, choices=(2, 32), default=32,
                        help="two steps for instrumented builds, 32 for spatial verification")
    parser.add_argument("--full", type=Path, help="also compute long lid cases in a new directory")
    parser.add_argument("--verify", nargs=4, type=Path, help="check archived long lid outputs")
    args = parser.parse_args()
    if args.verify:
        if args.full or args.app:
            parser.error("--verify takes only the four output directories")
        steady(args.verify)
        return
    if not args.app:
        parser.error("provide the avwis executable")
    app = str(args.app.resolve())
    with TemporaryDirectory() as d:
        taylor_green(app, Path(d), args.wave_steps)
        transient_lid(app, Path(d))
    if args.full:
        args.full.mkdir(parents=True, exist_ok=False)
        folders = []
        for n, rate in LONG:
            folder = args.full / f"lid{n}-{rate}"
            advance(app, folder, "lid", n, 32 if n == 64 else 16, 1/rate, 20*rate, rate)
            folders.append(folder)
        steady(folders)


if __name__ == "__main__":
    main()
