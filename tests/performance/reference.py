"""Independent field checks on the unit cube. HDF5 axes are z, y, x."""
import math

import h5py
import numpy as np


def check(condition, message):
    if not condition:
        raise ValueError(message)


def linf(x):
    return float(np.max(np.abs(x)))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def read_fields(path, case):
    n = case.n
    wall = case.field == "poiseuille"
    shape = (8, n, 8) if wall else (n, n, n)
    with h5py.File(path) as snapshot:
        clock = [case.steps, case.steps * case.dt, case.dt, (case.steps - .5) * case.dt]
        check(np.array_equal(snapshot["clock"][:], clock), "wrong snapshot time")
        arrays = []
        for key in ("qx", "qy", "qz", "u", "v", "w", "pressure"):
            a = snapshot[key][:]
            expected = (8, n + 1, 8) if wall and key == "qy" else shape
            check(a.shape == expected and a.dtype == np.dtype("<f8") and np.isfinite(a).all(),
                  f"invalid {key}")
            arrays.append(a)
    return arrays


def wall_errors(dy, y, w, qz):
    # Fit a quadratic to a zero wall value and the two nearest center samples.
    profile = w.mean(axis=(0, 2))

    def slope(x, v):
        return np.polyfit([0., *x[:2]], [0., *v[:2]], 2)[1]

    lower = .01 * slope(y, profile)
    upper = -.01 * slope(1 - y[::-1], profile[::-1])
    error = w - (6 * y * (1 - y))[None, :, None]
    flow = qz.sum(axis=(1, 2))
    check(abs(lower - .06) <= 5e-6 and abs(upper + .06) <= 5e-6, "wall shear")
    check(linf(flow - 1) <= .003, "channel flow")
    return {"w_l2": float(np.sqrt(np.dot(dy, np.mean(error**2, axis=(0, 2))))),
            "flow_error": linf(flow - 1), "lower": float(lower), "upper": float(upper)}


def shear_errors(case, v):
    # Fourier symbol of the spatially discrete, continuous-time shear equation.
    n, dt, count = case.n, case.dt, case.steps
    k = math.tau
    x = (np.arange(n) + .5) / n
    mode = np.exp(1j * k * x)
    symbol = -1j * n * math.sin(k / n) - .04 * n**2 * math.sin(k / (2 * n))**2
    discrete = np.imag(mode * (1 + dt * symbol)**count)
    error = linf(v - discrete)
    check(error <= 5e-12, "discrete shear amplitude or phase")
    if count == 1:
        # Differentiate in time once to obtain the actual Euler RHS. The cosine
        # and sine modes separate the advection and diffusion coefficients.
        rhs = (v - mode.imag) / dt
        adv = 2 * np.mean(rhs * mode.real)
        diff = 2 * np.mean(rhs * mode.imag)
        return {"advection_error": float(abs(adv + k)), "diffusion_error": float(abs(diff + .01*k*k)),
                "rhs_l2": rms(rhs + k * mode.real + .01 * k*k * mode.imag), "discrete": error}
    return {"time_l2": rms(v - np.imag(mode * np.exp(symbol * count * dt))), "discrete": error}


def vortex_errors(case, speed, u, v, p):
    n = case.n
    t = case.steps * case.dt
    tp = (case.steps - .5) * case.dt
    k = math.tau
    edge = k * np.arange(n) / n
    center = edge + k / (2*n)
    x, y = center[None, :], center[:, None]
    decay = math.exp(-.02 * k*k * t)
    exact_u = decay * np.sin(x) * np.cos(y)
    exact_v = -decay * np.cos(x) * np.sin(y)
    face_u = decay * np.sin(edge) * np.cos(y)
    face_v = -decay * np.cos(x) * np.sin(edge[:, None])
    pressure = .25 * math.exp(-.04 * k*k * tp) * (np.cos(2*x) + np.cos(2*y))
    # The exact pressure mode has positive amplitude throughout this decay.
    # A common sign reversal across all backends leaves the gauge unchanged.
    check(np.mean(p * pressure) > 0, "wrong vortex pressure mode or sign")
    return {"velocity_l2": math.hypot(rms(u - exact_u), rms(v - exact_v)),
            "face_l2": math.hypot(rms(speed[0] - face_u), rms(speed[1] - face_v)),
            "pressure_l2": rms(p - pressure), "pressure_linf": linf(p - pressure)}


def evaluate(case, fields):
    qx, qy, qz, u, v, w, p = fields
    n = case.n
    wall = case.field == "poiseuille"
    eta = np.arange(n+1) / n
    nodes = eta + .35 * np.sin(math.tau * eta) / math.tau if wall else eta
    dy = np.diff(nodes)
    h = 1 / u.shape[2]
    volume = dy[None, :, None] * h*h
    area = (dy[None, :, None] * h, h*h, dy[None, :, None] * h)
    net = np.zeros_like(u)
    speed = []
    for axis, q, a, vel in zip((2, 1, 0), (qx, qy, qz), area, (u, v, w)):
        if wall and axis == 1:
            check(linf(q[:, [0, -1], :]) == 0, "wall leakage")
            lo, hi = q[:, :-1], q[:, 1:]
        else:
            lo, hi = q, np.roll(q, -1, axis=axis)
        net += hi - lo
        speed.append(lo / a)
        check(linf((lo + hi) / (2*a) - vel) <= 5e-12, "center reconstruction")
    result = {"divergence": linf(net / volume), "mass": abs(float(net.sum())),
              "pressure_mean": abs(float(p.mean()))}
    check(result["divergence"] <= 5e-11 and result["mass"] <= 5e-12, "continuity")
    check(result["pressure_mean"] <= 5e-12, "pressure gauge")
    if wall:
        check(max(map(linf, (u, v, p))) <= 5e-12, "channel transverse fields")
        result.update(wall_errors(dy, .5 * (nodes[1:] + nodes[:-1]), w, qz))
    else:
        # Sum the constant and ramp accelerations at the accepted left endpoints.
        t = case.dt * case.steps
        expected_w = t * (.25 + (case.steps-1) * case.dt)
        check(linf(speed[2] - expected_w) <= 5e-12, "axial forcing")
        if case.field == "shear":
            check(max(linf(u-1), linf(p), linf(speed[0]-1), linf(speed[1]-v)) <= 5e-12,
                  "unexpected shear components")
            result.update(shear_errors(case, v))
        else:
            result.update(vortex_errors(case, speed, u, v, p))
    return result


def orders(rows):
    # Research checks only. These do not promote a solver or set a timing limit.
    groups = {"rhs": ["advection_error", "diffusion_error", "rhs_l2"],
              "wall": ["w_l2", "flow_error"],
              "vortex": ["velocity_l2", "face_l2", "pressure_l2"],
              "time": ["time_l2"]}
    result = {}
    for group, metrics in groups.items():
        sizes = (8, 16, 32) if group == "time" else (16, 32, 64)
        for key in metrics:
            errors = [rows[f"{group}{n}"][key] for n in sizes]
            check(all(math.isfinite(e) and e > 0 for e in errors), (key, errors))
            rates = [math.log2(a/b) for a, b in zip(errors, errors[1:])]
            check(min(rates) >= (.9 if group == "time" else 1.9), (key, errors, rates))
            result[key] = rates
    return result
