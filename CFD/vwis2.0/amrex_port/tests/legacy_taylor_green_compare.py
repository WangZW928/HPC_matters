"""Compare the periodic Taylor–Green replay and its independent continuum solution."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np


FIELDS = ("Ucat", "P", "Ucont_x", "Ucont_y", "Ucont_z")


def continuum(shape, time_u, time_p, viscosity, amplitude):
    nx, ny, nz = shape
    dx, dy, dz = 1/nx, 1/ny, 1/nz
    k = 2*np.pi
    x, y, _ = np.meshgrid((np.arange(nx)+0.5)*dx, (np.arange(ny)+0.5)*dy,
                          (np.arange(nz)+0.5)*dz, indexing="ij")
    a = amplitude*np.exp(-2*viscosity*k*k*time_u)
    ap = amplitude*np.exp(-2*viscosity*k*k*time_p)
    flat = lambda array: array.ravel(order="F")
    ux = a*np.sin(k*x)*np.cos(k*y)
    uy = -a*np.cos(k*x)*np.sin(k*y)
    return {
        "Ucat": np.concatenate((flat(ux), flat(uy), np.zeros(nx*ny*nz))),
        "P": flat(ap*ap*(np.cos(2*k*x)+np.cos(2*k*y))/4),
        "Ucont_x": flat(a*dy*dz*np.sinc(dy)*np.sin(k*(x-dx/2))*np.cos(k*y)),
        "Ucont_y": flat(-a*dx*dz*np.sinc(dx)*np.cos(k*x)*np.sin(k*(y-dy/2))),
        "Ucont_z": np.zeros(nx*ny*nz),
    }


def gauge(field, values):
    return values - np.mean(values) if field == "P" else values


def metrics(actual, expected):
    difference = actual - expected
    if not np.all(np.isfinite(difference)) or actual.shape != expected.shape:
        raise ValueError("invalid replay values")
    l2 = np.linalg.norm(difference)
    target = np.linalg.norm(expected)
    return {
        "max_abs": float(np.max(np.abs(difference))),
        "rms": float(l2/np.sqrt(difference.size)),
        "relative_l2": float(l2/target) if target else None,
    }


def analytic_errors(case, frame):
    exact = continuum(case["shape"], frame["velocity_time"], frame["pressure_time"],
                      case["viscosity"], case["amplitude"])
    return {name: metrics(gauge(name,np.asarray(frame[name])), gauge(name,exact[name]))
            for name in FIELDS}


def petsc_vector(path, dimensions):
    with path.open("rb") as stream:
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError(f"short PETSc vector header in {path}")
        magic, count = struct.unpack(">ii", header)
        if magic != 1211214 or count != np.prod(dimensions):
            raise ValueError(f"unexpected PETSc vector header in {path}")
        payload = stream.read()
    if len(payload) != 8*count:
        raise ValueError(f"short or trailing PETSc vector payload in {path}")
    return np.frombuffer(payload, dtype=">f8").astype(float).reshape(dimensions)


def read_legacy(directory, case, pressure_layer):
    nx, ny, nz = case["shape"]
    dimensions = nz+2, ny+2, nx+2
    dt = case["dt"]
    names = ("Ucont_x", "Ucont_y", "Ucont_z")
    frames = []
    for index in (0, *range(1,21)):
        # Native output zero is the restart initial state; each positive ti
        # is the state after the ti=0..ti inclusive sequence of advances.
        step = index+1 if index else 0
        suffix = f"field{index:06d}_0.dat"
        velocity = petsc_vector(directory / ("u"+suffix), (*dimensions,3))[1:-1,1:-1,1:-1]
        flux = petsc_vector(directory / ("v"+suffix), (*dimensions,3))[1:-1,1:-1,1:-1]
        pressure = petsc_vector(directory / ("p"+suffix), dimensions)[1:-1,1:-1,1:-1]
        low_faces = {name: np.roll(flux[...,d],1,axis=2-d).ravel()
                     for d,name in enumerate(names)}
        net = sum(np.roll(low_faces[name].reshape(nz,ny,nx),-1,axis=2-d) -
                  low_faces[name].reshape(nz,ny,nx) for d,name in enumerate(names))
        frames.append({"step": step, "velocity_time": step*dt,
                       "pressure_time": (step-0.5)*dt if index and pressure_layer=="midpoint" else step*dt,
                       "divergence": float(np.max(np.abs(net))*nx*ny*nz),
                       "P": pressure.ravel(), "Ucat": velocity.transpose(3,0,1,2).ravel(),
                       **low_faces})
    return {**{key: case[key] for key in ("shape","dt","viscosity","amplitude")}, "series": frames}


def check_case(case, *, legacy=False):
    if (case["shape"] != [16,16,4] or case["dt"] != 0.002
            or case["viscosity"] != 0.01 or case["amplitude"] != 0.25):
        raise AssertionError("expected the periodic Taylor–Green replay parameters")
    expected_steps = ([0, *range(2,22)] if legacy else list(range(22)))
    if [frame["step"] for frame in case["series"]] != expected_steps:
        raise AssertionError("missing, extra or out-of-order snapshots")
    n = int(np.prod(case["shape"]))
    for frame in case["series"]:
        step = frame["step"]
        velocity_time = step*case["dt"]
        pressure_midpoint = (step-0.5)*case["dt"] if step else 0
        if not np.isclose(frame["velocity_time"], velocity_time, atol=2e-16, rtol=0):
            raise AssertionError(f"wrong velocity time at step {step}")
        pressure_times = (pressure_midpoint, velocity_time) if legacy else (pressure_midpoint,)
        if not any(np.isclose(frame["pressure_time"], time, atol=2e-16, rtol=0)
                   for time in pressure_times):
            raise AssertionError(f"wrong pressure time at step {step}")
        if not 0 <= frame["divergence"] <= 1e-10:
            raise AssertionError(f"divergence gate at step {step}")
        for name in FIELDS:
            values = np.asarray(frame[name])
            if values.shape != ((3*n if name == "Ucat" else n),) or not np.all(np.isfinite(values)):
                raise AssertionError(f"invalid {name} values at step {step}")

    initial = case["series"][0]
    expected = continuum(case["shape"], 0, 0, case["viscosity"], case["amplitude"])
    # The initialized cell velocity is the pair-mean reconstruction of
    # exactly integrated faces. Both dimensions have the same sampling factor.
    expected["Ucat"] *= np.sinc(1/16)*np.cos(np.pi/16)
    if any(metrics(gauge(name,np.asarray(initial[name])), expected[name])["max_abs"] > 1e-12
           for name in FIELDS):
        raise AssertionError("initial analytic discrete fields do not match")

    terminal = analytic_errors(case, case["series"][-1])
    # Physical comparisons allow the known second-order cell reconstruction
    # and centered momentum/pressure spatial error on the fixed 16² mesh.
    terminal_limits = {"Ucat": .007, "P": .004, "Ucont_x": 1e-5,
                       "Ucont_y": 1e-5, "Ucont_z": 1e-12}
    for name, limit in terminal_limits.items():
        if terminal[name]["max_abs"] > limit:
            raise AssertionError(f"terminal analytic {name} error exceeds {limit}")
    return terminal


def compare(amrex, legacy):
    for name in ("shape", "dt", "viscosity", "amplitude"):
        if amrex[name] != legacy[name]:
            raise AssertionError(f"case configuration differs for {name}")
    frames = {frame["step"]: frame for frame in amrex["series"]}
    differences = []
    for previous in legacy["series"]:
        current = frames[previous["step"]]
        time = current["velocity_time"]
        if not np.isclose(time, previous["velocity_time"], rtol=0, atol=2e-16):
            raise AssertionError("velocity time layers differ")
        if current["divergence"] > 1e-10:
            raise AssertionError("AMReX replay exceeds its divergence gate")
        report = {"step": current["step"], "velocity_time": time,
                  "legacy_pressure_time": previous["pressure_time"],
                  "amrex_pressure_time": current["pressure_time"],
                  "legacy_divergence": previous.get("divergence"),
                  "amrex_divergence": current["divergence"]}
        report["fields"] = {
            name: metrics(gauge(name,np.asarray(current[name])),
                          gauge(name,np.asarray(previous[name])))
            for name in FIELDS
        }
        # Keep both native pressure time hypotheses visible. The cross-program
        # comparison associates accepted steps and does not shift raw pressure.
        report["legacy_analytic_pressure_hypotheses"] = {
            hypothesis: analytic_errors(legacy, {**previous, "pressure_time": pressure_time})["P"]
            for hypothesis, pressure_time in (
                ("endpoint", time), ("midpoint", current["pressure_time"]))
        }
        report["legacy_analytic"] = analytic_errors(legacy, previous)
        report["amrex_analytic"] = analytic_errors(amrex, current)
        limits = {"Ucat": 2.e-6, "P": 2.e-6, "Ucont_x": 2.e-8,
                  "Ucont_y": 2.e-8, "Ucont_z": 1.e-12}
        for name, limit in limits.items():
            if report["fields"][name]["max_abs"] > limit:
                raise AssertionError(f"step {current['step']} cross-program {name} error exceeds {limit}")
        differences.append(report)
    return differences


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--amrex", type=Path, required=True)
    sources = ap.add_mutually_exclusive_group()
    sources.add_argument("--legacy", type=Path)
    sources.add_argument("--legacy-dir", type=Path)
    ap.add_argument("--legacy-pressure-layer", choices=("endpoint","midpoint"), default="endpoint")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    amrex = json.loads(args.amrex.read_text())
    result = {"amrex_terminal": check_case(amrex)}
    if args.legacy or args.legacy_dir:
        legacy = (json.loads(args.legacy.read_text()) if args.legacy
                  else read_legacy(args.legacy_dir, amrex, args.legacy_pressure_layer))
        result["legacy_pressure_time_hypothesis"] = ((args.legacy_pressure_layer)
            if args.legacy_dir else "supplied in file")
        result["legacy_terminal"] = check_case(legacy, legacy=True)
        result["cross_program"] = compare(amrex, legacy)
    report = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end="")
