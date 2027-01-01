"""Compare the executable's periodic shear with a one-dimensional IMEX study."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from process_check import run_checked

CASE = Path(__file__).resolve().parents[2] / "cases/runtime/vortex"
N = 16
X = 2*np.pi*(np.arange(N)+.5)/N


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def amplification(app, directory):
    # Pure centered transport, v_t = -D_x v. Compare the whole field with
    # the complex stability polynomial after 100 steps, including phase.
    dt, steps = .01, 100
    z = -1j*N*np.sin(2*np.pi/N)*dt
    factors = {"euler": 1+z, "midpoint": 1+z+z*z/2, "rk3": 1+z+z*z/2+z**3/6}
    gain = {}
    for method, factor in factors.items():
        prefix = directory / method
        result = run_checked([app, "--run", str(CASE), "avwis.n_cell=16 16 4",
                              "avwis.run.initial=shear", "avwis.run.nu=0",
                              "avwis.run.force=0 0 0", "avwis.run.rate=0 0 0",
                              "avwis.run.integrator="+method, f"avwis.run.steps={steps}",
                              f"avwis.run.dt={dt}", "avwis.run.max_cfl=.4",
                              "avwis.run.log_interval=100", "avwis.run.snapshot="+str(prefix)],
                             timeout=180)
        check(result.returncode == 0, result.stdout[-1200:])
        with h5py.File(f"{prefix}.{steps}.h5") as f:
            v = f["v"][:]
            check(np.array_equal(f["clock"][:], [steps, steps*dt, dt, (steps-.5)*dt]), method)
            check(np.max(np.abs(f["u"][:]-1)) < 5.e-12, method)
        reference = np.imag(np.exp(1j*X)*factor**steps)
        error = np.max(np.abs(v-reference))
        check(error < 5.e-11, (method, error))
        gain[method] = np.sqrt(2*np.mean(v*v))
        print(method, "100-step gain", gain[method], "max field error", error, flush=True)
    check(gain["euler"] > gain["midpoint"] > 1 > gain["rk3"], gain)


def imex_midpoint(q, a, d, dt):
    # Stage diffusion is implicit. Only the previous state enters explicit transport.
    half = np.linalg.solve(np.eye(len(q))-.5*dt*d, q+.5*dt*(a @ q))
    return q + dt*((a+d) @ half)


def viscosity_study():
    # Periodic finite differences on physical samples, independent of the
    # eigenvalues below. This small solve only models the shear subspace.
    identity = np.eye(N)
    plus = np.roll(identity, -1, axis=0)
    a = -.5*N*(plus-plus.T)
    d = .1*N*N*(plus+plus.T-2*identity)
    errors = []
    for steps in (4, 8, 16):
        t = .08
        q = np.sin(X)
        for _ in range(steps):
            q = imex_midpoint(q, a, d, t/steps)
        eigenvalue = -.4*N*N*np.sin(np.pi/N)**2-1j*N*np.sin(2*np.pi/N)
        errors.append(np.max(np.abs(q-np.exp(1j*X+t*eigenvalue).imag)))
    order = np.log2(np.array(errors[:-1])/errors[1:])
    check(np.all(order > 1.9), order)

    # The alternating mode has no centered transport. Its viscous
    # eigenvalue is -4 nu/h^2. Check one step beyond the explicit limit.
    q = (-1.)**np.arange(N)
    dt = .04
    z = -4*.1*N*N*dt
    explicit = 1+z+z*z/2+z**3/6
    implicit = imex_midpoint(q, a, d, dt)
    factor = (1+z/2)/(1-z/2)
    check(np.max(np.abs(implicit-factor*q)) < 5.e-13, implicit)
    check(abs(explicit) > 1 and -1 < factor < 0, (explicit, factor))
    print("IMEX midpoint orders", order, "stiff mode z", z,
          "RK3", explicit, "IMEX", factor, "exact", np.exp(z))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("app", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        amplification(str(args.app.resolve()), Path(folder))
    viscosity_study()
