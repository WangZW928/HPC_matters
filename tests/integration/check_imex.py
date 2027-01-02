"""Independent modal and no-slip checks of the projected three-dimensional IMEX stage."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from process_check import run_checked


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def simulate(cmd, root, prefix, n, dt, count, nu, mode, method="imex", fail=False):
    wall = mode == "wall"
    case = root/"inputs"
    case.write_text(f"""avwis.n_cell = {n} {n} {n}
avwis.max_grid_size = 8
avwis.periodic = 1 {int(not wall)} 1
avwis.run.initial = {"uniform" if wall else mode}
avwis.run.dt = {dt}
avwis.run.steps = {count}
avwis.run.nu = {nu}
avwis.run.integrator = {method}
""" + ("""avwis.bc.ylo = wall
avwis.bc.yhi = wall
avwis.bc.yhi.velocity = 1 0 0
""" if wall else ""))
    args = [*cmd, "--run", str(case)]
    if prefix:
        args.append(f"avwis.run.snapshot={root/prefix}")
    if mode == "uniform":
        args.append("avwis.run.force=1e-200 0 0")
    if fail:
        args.extend(["avwis.run.max_iter=1", f"avwis.run.checkpoint={root/'bad-state'}"])
    result = run_checked(args, timeout=240)
    if fail:
        check(result.returncode and "rejected at step=0 implicit diffusion did not converge"
              in result.stdout and not list(root.glob("bad*")), result.stdout[-1600:])
        return
    check(result.returncode == 0, result.stdout[-1600:])
    rows = [dict(s.split("=", 1) for s in line.split()[2:])
            for line in result.stdout.splitlines() if line.startswith("AVWiS step ")]
    check([int(r["step"]) for r in rows] == list(range(1, count+1)), rows)
    for r in rows:
        check(0 <= float(r["relative_residual"]) <= 1.e-12
              and 0 <= float(r["diffusion_residual"]) <= 1.e-12
              and 0 <= float(r["divergence"]) <= 5.e-11 and abs(float(r["mass"])) <= 5.e-11
              and (int(r["diffusion_iterations"]) > 0) == (method == "imex" and nu > 0), r)
    if not prefix:
        return sum(float(r["seconds"]) for r in rows)
    with h5py.File(root/f"{prefix}.{count}.h5") as f:
        check(np.array_equal(f["clock"][:], [count, count*dt, dt, (count-.5)*dt]), prefix)
        return {name: f[name][:] for name in ("u", "v", "w", "pressure")}


def wall_flow(cmd, root):
    # Quadratic wall derivative plus the interior difference. With no advection
    # the complete step on this subspace is the Crank-Nicolson update.
    n, dt, nu = 8, .05, .1
    lap = np.diag([-2.]*n) + np.eye(n, k=1) + np.eye(n, k=-1)
    lap[0, :2] = lap[-1, -1:-3:-1] = [-4, 4/3]
    force = np.zeros(n)
    force[-1] = 8/3
    scale = nu*dt*n*n
    expected = np.linalg.solve(np.eye(n)-.5*scale*lap, scale*force)
    fields = simulate(cmd, root, "wall", n, dt, 1, nu, "wall")
    error = np.max(abs(fields["u"]-expected[None, :, None]))
    check(error < 5.e-11, error)
    print("moving wall", error, flush=True)
    simulate(cmd, root, "bad", n, dt, 1, nu, "wall", fail=True)


def stiff(cmd, root):
    # Default UDF: w(y)=sin(2*pi*y), no advection. Set nu*lambda*dt=-4.096.
    n, z = 8, -4.096
    dt = -z/(4*n*n*np.sin(np.pi/n)**2)
    y = 2*np.pi*(np.arange(n)+.5)/n
    for method, gain in (("imex", (1+z/2)/(1-z/2)), ("rk3", 1+z+z*z/2+z**3/6)):
        fields = simulate(cmd, root, method, n, dt, 1, 1., "user", method)
        error = np.max(abs(fields["w"]-gain*np.sin(y)[None, :, None]))
        check(error < 5.e-11, (method, error))
        print("stiff", method, "gain", gain, "error", error, flush=True)


def shear(cmd, root, cost):
    n, t = 16, .08
    x = 2*np.pi*(np.arange(n)+.5)/n
    transport = -1j*n*np.sin(2*np.pi/n)
    diffusion = -.4*n*n*np.sin(np.pi/n)**2
    initial = np.exp(1j*x)
    exact = (initial*np.exp(t*(transport+diffusion))).imag
    errors = []
    for count in (4, 8, 16):
        dt = t/count
        a, d = dt*transport, dt*diffusion
        gain = 1+(a+d)*(1+a/2)/(1-d/2)
        fields = simulate(cmd, root, f"adv{count}", n, dt, count, .1, "shear")
        check(np.max(abs(fields["v"]-(initial*gain**count).imag)) < 5.e-11, count)
        errors.append(np.max(abs(fields["v"]-exact)))
    order = np.log2(np.array(errors[:-1])/errors[1:])
    check(np.all(order > 1.9), order)
    print("shear", errors, "orders", order, flush=True)
    pure = simulate(cmd, root, "pure", n, t/8, 8, 0., "shear")
    a = transport*t/8
    check(np.max(abs(pure["v"]-(initial*(1+a+a*a/2)**8).imag)) < 5.e-11, "nu=0")
    if cost:
        # First passing step count on the same refinement ladder. Separate accuracy
        # snapshots from the three runs timed without any field output.
        for method in ("midpoint", "rk3", "imex"):
            for count in (4, 8, 16, 32, 64):
                args = (n, t/count, count, .1, "shear", method)
                fields = simulate(cmd, root, f"cost{method}{count}", *args)
                error = np.max(abs(fields["v"]-exact))
                if error <= 2.e-4:
                    times = [simulate(cmd, root, None, *args) for _ in range(3)]
                    print("cost", method, count, error, times, "median", np.median(times),
                          flush=True)
                    break
            else:
                raise ValueError("target accuracy not reached")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--custom-udf", action="store_true")
    cli.add_argument("--cost", action="store_true")
    cli.add_argument("cmd", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    with TemporaryDirectory() as directory:
        root = Path(directory)
        tiny = simulate(args.cmd, root, "tiny", 4, 1., 1, .01, "uniform")
        check(np.max(abs(tiny["u"]/1.e-200-1)) < 5.e-12, "underflow in residual products")
        wall_flow(args.cmd, root)
        if not args.custom_udf:
            stiff(args.cmd, root)
        shear(args.cmd, root, args.cost)
