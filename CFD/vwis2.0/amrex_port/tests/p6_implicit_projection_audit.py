"""Compare the implicit production step with an independent periodic NumPy reference."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import subprocess
from tempfile import mkdtemp

import numpy as np


FACE_FIELDS = ("Ucont_x", "Ucont_y", "Ucont_z")
FIELDS = ("P", "Phi", "Ucat", *FACE_FIELDS)
SHAPE = (8, 8, 4)
TOLERANCE = 1e-9


def reference(dt, viscosity, steps):
    """Yield P, Phi and reconstructed Ucat in the AMReX report ordering."""
    nx, ny, nz = SHAPE
    h = np.array([1 / nx, 1 / ny])
    x, y = np.meshgrid(2 * np.pi * (np.arange(nx) + 0.5) / nx,
                       2 * np.pi * (np.arange(ny) + 0.5) / ny, indexing="ij")
    velocity = np.stack((0.33 + 0.1 * np.sin(y), 0.12 + 0.08 * np.cos(x),
                         0.2 * np.sin(x + y)))
    pressure = 0.04 * np.cos(x + y) + 0.03 * np.sin(2 * x - y)

    def move(a, d, offset):
        return np.roll(a, -offset, axis=d)

    def reconstruct(faces):
        return np.stack([0.5 * (faces[d] + move(faces[d], d, 1)) for d in range(2)]
                        + [faces[2]])

    def gradient(p):
        return np.stack([(p - move(p, d, -1)) / h[d] for d in range(2)]
                        + [np.zeros_like(p)])

    def spatial(faces):
        cell = reconstruct(faces)
        cell_rate = np.zeros_like(cell)
        for d in range(2):
            low = 0.5 * faces[d] * (cell + move(cell, d + 1, -1))
            shear = (cell - move(cell, d + 1, -1)) / h[d]
            for c in range(2):
                if c == d:
                    shear[c] += shear[c].copy()
                else:
                    derivative = (move(cell[d], c, 1) - move(cell[d], c, -1)) / (2 * h[c])
                    shear[c] += 0.5 * (derivative + move(derivative, d, -1))
            flux = -low + viscosity * shear
            cell_rate += (move(flux, d + 1, 1) - flux) / h[d]
        return np.stack([0.5 * (cell_rate[d] + move(cell_rate[d], d, -1)) for d in range(2)]
                        + [cell_rate[2]])

    wave_x, wave_y = np.meshgrid(np.fft.fftfreq(nx), np.fft.fftfreq(ny), indexing="ij")
    symbol = -4 * (np.sin(np.pi * wave_x)**2 / h[0]**2 +
                   np.sin(np.pi * wave_y)**2 / h[1]**2)
    symbol[0, 0] = 1

    def dump_pressure(p):
        return np.tile(p.T, (nz, 1, 1)).ravel()

    for _ in range(steps):
        fixed = velocity + dt * (0.5 * spatial(velocity) - gradient(pressure))
        trial = velocity
        for _ in range(256):
            updated = fixed + 0.5 * dt * spatial(trial)
            if np.max(np.abs(trial - updated)) <= 5e-16:
                trial = updated
                break
            trial = updated
        else:
            raise RuntimeError("independent implicit solve did not converge")
        div = sum((move(trial[d], d, 1) - trial[d]) / h[d] for d in range(2))
        phi_hat = np.fft.fft2(div) / (dt * symbol)
        phi_hat[0, 0] = 0
        new_pressure = pressure + np.fft.ifft2(phi_hat).real
        new_pressure -= np.mean(new_pressure)
        phi = new_pressure - pressure
        pressure = new_pressure
        velocity = trial - dt * gradient(phi)
        ucat = np.tile(reconstruct(velocity).transpose(0, 2, 1)[:, None], (1, nz, 1, 1))
        areas = (1 / (ny*nz), 1 / (nx*nz), 1 / (nx*ny))
        # Store integrated low-face fluxes (x fastest), one face per cell.
        fluxes = {name: dump_pressure(velocity[d] * areas[d])
                  for d, name in enumerate(FACE_FIELDS)}
        yield {"P": dump_pressure(pressure), "Phi": dump_pressure(phi),
               "Ucat": ucat.ravel(), **fluxes}


def read_report(path):
    data = json.loads(path.read_text())
    if data["n_cell"] != list(SHAPE) or len(data["series"]) != 4:
        raise AssertionError(f"{path} must describe four accepted steps on {SHAPE}")
    if (not np.isfinite(data["dt"]) or data["dt"] <= 0
            or not np.isfinite(data["viscosity"]) or data["viscosity"] < 0):
        raise AssertionError(f"{path} has invalid time or viscosity")
    return data


def errors(actual, expected):
    maximum = dict.fromkeys(FIELDS, 0.0)
    for step, (sample, target) in enumerate(zip(actual, expected), start=1):
        for field in FIELDS:
            a = np.asarray(sample[field])
            b = np.asarray(target[field])
            count = np.prod(SHAPE) * (3 if field == "Ucat" else 1)
            if a.shape != (count,) or b.shape != (count,):
                raise AssertionError(f"unexpected length for {field} at step {step}")
            error = np.max(np.abs(a - b))
            if not np.isfinite(error) or error >= TOLERANCE:
                raise AssertionError(f"{field} step {step}: max error {error}, limit {TOLERANCE}")
            maximum[field] = max(maximum[field], error)
    return maximum


def audit(report, ranks, backend):
    data = read_report(report)
    if backend and data["backend"] != backend:
        raise AssertionError("wrong contract backend")
    if data["ranks"] != ranks:
        raise AssertionError("wrong contract MPI rank count")
    maximum = errors(data["series"], reference(data["dt"], data["viscosity"], 4))
    print(f"{report}: independent reference max errors {maximum}")


def compare(paths):
    runs = {}
    for path in paths:
        data = read_report(path)
        runs[(data["backend"], data["ranks"])] = (path, data)
    required = {("CPU", 1), ("CPU", 2), ("CUDA", 1)}
    if len(runs) != len(paths) or set(runs) not in (required, required | {("CPU", 4)}):
        raise AssertionError("comparison requires CPU/1, CPU/2 and CUDA/1, with optional CPU/4")
    limit = 1e-12
    for (label_a, (path_a, a)), (label_b, (path_b, b)) in combinations(runs.items(), 2):
        if (a["dt"], a["viscosity"]) != (b["dt"], b["viscosity"]):
            raise AssertionError(f"configuration mismatch for {path_a} and {path_b}")
        maximum = errors(a["series"], b["series"])
        relative = {}
        for field in FIELDS:
            left = np.concatenate([step[field] for step in a["series"]])
            right = np.concatenate([step[field] for step in b["series"]])
            # Normalize over all four steps and give both backends equal weight.
            scale = max(np.linalg.norm(left), np.linalg.norm(right))
            metric = np.linalg.norm(left - right) / scale if scale > 0 else 0.0
            if not np.isfinite(metric) or metric > limit:
                raise AssertionError(f"{label_a} versus {label_b}, {field}: "
                                     f"relative L2 {metric}, limit {limit}")
            relative[field] = metric
        print(f"{label_a} versus {label_b}: max errors {maximum}, relative L2 {relative}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--compare", nargs="+", type=Path, metavar="SERIES_JSON")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--backend", choices=("CPU", "CUDA"))
    parser.add_argument("--launcher", nargs=argparse.REMAINDER, default=[])
    parser.add_argument("--mpi-postflag", action="append", default=[])
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
        raise SystemExit(0)
    if args.exe is None or args.input is None or args.work is None:
        parser.error("supply --compare or all of --exe, --input and --work")
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(mkdtemp(prefix="run-", dir=args.work)).resolve()
    report = work / "series.json"
    manifest = work / "solve.json"
    base = [*args.launcher, str(args.exe), *args.mpi_postflag, str(args.input)]
    subprocess.run([*base, f"avwis.metadata_file={report}"],
                   check=True, cwd=work)
    audit(report, args.ranks, args.backend)
    subprocess.run([*base, "avwis.mode=solve", f"avwis.metadata_file={manifest}",
                    "avwis.initial_condition=periodic_vortex"], check=True, cwd=work)
    production = json.loads(manifest.read_text())
    if production["time_state"]["step"] != 4 or "implicit trapezoidal" not in production["advance_one_step"]:
        raise AssertionError("production solve did not complete four implicit steps")
    state = production["implicit_momentum"]
    if (state["ranks"] != args.ranks or state["viscous_operator"] != "symmetric_stress"
            or state["iterations"] <= 0 or not 0 <= state["residual"] < 1e-10
            or not 0 < state["divergence_before"] or not 0 <= state["divergence_after"] < 1e-10):
        raise AssertionError(f"incorrect nontrivial production solve diagnostics {state}")
