#!/usr/bin/env python3
"""Audit the explicit pressure layer and distinguish space and time refinement."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np


FINAL_TIME = .002
SHARED_PRESSURE_TIME = .001875
VISCOSITY = .01
SHEAR = .15
SCALE = (1.1, .9, 1.05)
FOURIER_RELATIVE_TOLERANCE = 1e-11
MAX_GRID_SIZE = 8
WAVE_VECTOR = 2 * np.pi * np.array([1 / SCALE[0], 1 / SCALE[1] - SHEAR / SCALE[0], 0])
ERRORS = ("pressure_l2", "pressure_gradient_l2", "velocity_l2",
          "momentum_balance_l2", "pressure_at_velocity_time_l2")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, atol=1e-14):
    return np.allclose(actual, expected, rtol=0, atol=atol)


def validate_series(report, grid, dt, steps, ranks):
    require(report["schema"] == "avwis-mapped-pressure-wave-v1"
            and report["status"] == "COMPLETED"
            and report["pressure_time_layer"] == "explicit n; velocity stored at n+1",
            "wave report schema/status/pressure layer")
    require(report["coordinates"] == "mapped"
            and report["mapping_type"] == "analytic_shear"
            and report["pressure_solver"] == "deferred_nonorthogonal"
            and report["forcing"] == "analytic continuum grad(p) at n",
            "wave operator/forcing")
    require(report["n_cell"] == [grid, grid, 4] and report["steps"] == steps
            and report["ranks"] == ranks and close(report["dt"], dt)
            and close(report["epsilon"], SHEAR)
            and close(report["viscosity"], VISCOSITY)
            and close(report["wave_vector"], WAVE_VECTOR), "wave configuration")
    for key, limit in (("initial_divergence", 1e-10), ("max_divergence", 1e-10),
                       ("max_full_relative_residual", 1e-11)):
        require(0 <= report[key] <= limit, f"{key} exceeds {limit}")
    require(len(report["series"]) == steps, "incorrect series length")
    for step, row in enumerate(report["series"], 1):
        require(row["step"] == step and close(row["velocity_time"], step * dt)
                and close(row["pressure_time"], (step - 1) * dt),
                f"incorrect pressure/velocity layer at step {step}")
        require(all(math.isfinite(row[key]) and row[key] >= 0 for key in ERRORS),
                f"invalid error at step {step}")
        require(abs(row["pressure_mean"]) <= 1e-12, f"invalid pressure datum at step {step}")


def rms(field):
    squares = field**2
    if field.ndim == 4:
        squares = np.sum(squares, axis=-1)
    return float(np.sqrt(np.mean(squares)))


def grid_gradient(pressure, grid):
    # Centered logical differences transformed by the affine map's inverse Jacobian.
    derivatives = [(np.roll(pressure, -1, axis=axis) - np.roll(pressure, 1, axis=axis))
                   * (.5 * count / scale)
                   for axis, (count, scale) in enumerate(zip((grid, grid, 4), SCALE))]
    derivatives[1] -= SHEAR * derivatives[0]
    return np.stack(derivatives, axis=-1)


def validate_fields(path, grid, dt, steps, final_row):
    names = "i,j,k,x,y,z,u,v,w,P,Phi,P_exact_at_n"
    with path.open() as data:
        require(data.readline().strip() == names, "wave CSV columns")
        rows = np.loadtxt(data, delimiter=",", ndmin=2)
    shape = (grid, grid, 4)
    indices = np.indices(shape).reshape(3, -1).T
    require(rows.shape == (len(indices), 12) and np.isfinite(rows).all(),
            "wave CSV shape or nonfinite values")
    ordered = rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))]
    require(np.array_equal(ordered[:, :3], indices), "missing or duplicate wave cell")
    data = ordered.reshape(*shape, 12)
    coordinates = (indices.reshape(*shape, 3) + .5) / shape * SCALE
    coordinates[..., 0] += SHEAR * coordinates[..., 1]
    require(close(data[..., 3:6], coordinates), "unexpected mapped coordinates")
    # Use the physical wave vector on those coordinates and independent step counts.
    phase = coordinates @ WAVE_VECTOR
    pressure_time = (steps - 1) * dt
    velocity_time = steps * dt
    amplitude = .2 * np.exp(-pressure_time)
    exact_p = amplitude * np.cos(phase)
    exact_grad = -amplitude * np.sin(phase)[..., None] * WAVE_VECTOR
    exact_p_at_velocity_time = .2 * np.exp(-velocity_time) * np.cos(phase)
    wave_norm = np.linalg.norm(WAVE_VECTOR)
    transverse = np.array([WAVE_VECTOR[1], -WAVE_VECTOR[0], 0]) / wave_norm
    exact_velocity = (.25 * np.exp(-VISCOSITY * wave_norm**2 * velocity_time)
                      * np.sin(phase)[..., None] * transverse)
    pressure = data[..., 9]
    gradient = grid_gradient(pressure, grid)
    require(close(data[..., 11], exact_p), "CSV uses the wrong analytic pressure")
    for key, expected in {
        "pressure_l2": rms(pressure - exact_p),
        "pressure_at_velocity_time_l2": rms(pressure - exact_p_at_velocity_time),
        "pressure_gradient_l2": rms(gradient - exact_grad),
        "pressure_mean": float(np.mean(pressure)),
        "velocity_l2": rms(data[..., 6:9] - exact_velocity),
    }.items():
        require(close(final_row[key], expected, atol=1e-12), f"CSV disagrees with {key}")
    # Fourier symbols of the affine face operator and interpolated forcing
    # for the single mode with equal logical wave numbers and zero z wave number.
    q = 2 * np.pi / grid
    sx, sy, _ = SCALE
    diagonal = (1 + SHEAR**2) / sx**2 + 1 / sy**2
    mixed = -2 * SHEAR / (sx * sy)
    response = ((diagonal + mixed) * q * np.sin(q)
                / (4 * diagonal * np.sin(q / 2)**2 + mixed * np.sin(q)**2))
    discrete_pressure = response * exact_p
    discrete_gradient = response * np.sin(q) / q * exact_grad
    previous_pressure = discrete_pressure * np.exp(dt) if steps > 1 else exact_p
    fourier_errors = {
        "P": rms(pressure - discrete_pressure) / rms(exact_p),
        "gradient": rms(gradient - discrete_gradient) / rms(exact_grad),
        "Phi": rms(data[..., 10] - (discrete_pressure - previous_pressure)) / rms(exact_p),
    }
    require(all(error <= FOURIER_RELATIVE_TOLERANCE for error in fourier_errors.values()),
            f"affine Fourier prediction disagrees with wave field: {fourier_errors}")
    return (pressure, gradient), {"pressure_amplitude_ratio": float(response),
                                  "gradient_amplitude_ratio": float(response * np.sin(q) / q),
                                  "relative_errors": fourier_errors}


def validate_face_gradient(face_report, grid, pressure_time, pressure_response):
    require(close(face_report["pressure_time"], pressure_time), "incorrect face pressure time")
    rows = face_report["directions"]
    require(len(rows) == 3, "expected three face directions")
    shape = (grid, grid, 4)
    unique_faces = math.prod(shape)
    sx, sy, sz = SCALE
    mapped_areas = (sy * sz / (grid * 4), sx * sz / (grid * 4), sx * sy / grid**2)
    areas = (mapped_areas[0] * math.hypot(1, SHEAR), *mapped_areas[1:])
    # Logical gradients projected on positive mapped face normals.
    diagonal = ((1 + SHEAR**2) / sx, 1 / sy)
    mixed = (-SHEAR / sy, -SHEAR / sx)
    q = 2 * np.pi / grid
    pressure_rms = .2 * math.exp(-pressure_time) / math.sqrt(2)
    for direction, row in enumerate(rows):
        slabs = math.ceil(shape[direction] / MAX_GRID_SIZE)
        raw_count = unique_faces + slabs * (unique_faces // shape[direction])
        require(row["direction"] == direction and row["unique_faces"] == unique_faces
                and row["raw_face_entries"] == raw_count,
                f"incorrect periodic face count in direction {direction}")
        area = areas[direction]
        require(close(row["area"], area), f"incorrect face area in direction {direction}")
        names = ("reference_flux_l2", "numerical_flux_l2", "flux_error_l2",
                 "normal_gradient_error_l2")
        require(all(math.isfinite(row[key]) and row[key] >= 0 for key in names),
                f"invalid face flux norm in direction {direction}")
        if direction == 2:
            require(row["reference_flux_l2"] == 0
                    and row["numerical_flux_l2"] / area <= 1e-10
                    and row["flux_error_l2"] / area <= 1e-10,
                    "nonzero z face flux for a wave independent of z")
        else:
            scale = mapped_areas[direction] * pressure_rms * grid
            # Tangential averaging multiplies the continuum derivative by sinc(q/2).
            # The face stencil uses the centered normal jump and the average of
            # tangential centered differences from the two neighboring cells.
            expected_reference = scale * (diagonal[direction] + mixed[direction]) * 2 * math.sin(q / 2)
            expected_numerical = pressure_response * scale * (
                diagonal[direction] * 2 * math.sin(q / 2)
                + mixed[direction] * math.sin(q) * math.cos(q / 2))
            tolerance = FOURIER_RELATIVE_TOLERANCE * expected_reference
            for key, expected in {
                "reference_flux_l2": expected_reference,
                "numerical_flux_l2": expected_numerical,
                "flux_error_l2": abs(expected_reference - expected_numerical),
            }.items():
                require(close(row[key], expected, atol=tolerance),
                        f"{key} disagrees with face prediction in direction {direction}")
        norm_error = row["normal_gradient_error_l2"]
        require(close(norm_error, row["flux_error_l2"] / area),
                f"incorrect normalization in direction {direction}")


def run_case(args, work, grid, dt, steps):
    path = work / f"grid-{grid}-steps-{steps}-dt-{dt:.8g}"
    path.mkdir()
    command = ([args.mpi_exec, "-n", str(args.ranks)] if args.mpi_exec else []) + [
        str(args.exe), str(args.input), f"avwis.n_cell={grid} {grid} 4",
        f"avwis.max_grid_size={MAX_GRID_SIZE}",
        f"avwis.dt={dt:.17g}", f"avwis.final_time={steps * dt:.17g}",
        "avwis.metadata_file=wave.json", "avwis.field_file=wave.csv"]
    (path / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    with (path / "run.log").open("w") as log:
        result = subprocess.run(command, cwd=path, stdout=log, stderr=subprocess.STDOUT,
                                timeout=args.timeout)
    require(result.returncode == 0, f"wave process failed; see {path / 'run.log'}")
    report = json.loads((path / "wave.json").read_text())
    try:
        validate_series(report, grid, dt, steps, args.ranks if args.mpi_exec else 1)
        row = report["series"][-1]
        fields, fourier = validate_fields(path / "wave.csv", grid, dt, steps, row)
        face_gradient = report["final_face_gradient"]
        validate_face_gradient(face_gradient, grid, (steps - 1) * dt,
                               fourier["pressure_amplitude_ratio"])
    except (ValueError, KeyError) as error:
        raise RuntimeError(f"{path}: {error}") from error
    return {**row, "dt": dt, "directory": path.name,
            "final_face_gradient": face_gradient, "fourier": fourier, "max_divergence": report["max_divergence"],
            "max_full_relative_residual": report["max_full_relative_residual"]}, fields


def temporal_differences(fields, reference_rows):
    output = {}
    for component, key in enumerate(("pressure_l2", "pressure_gradient_l2")):
        differences = [rms(coarse[component] - fine[component])
                       for coarse, fine in zip(fields, fields[1:])]
        ratio = differences[0] / differences[1] if differences[1] > 0 else None
        output[key] = {"successive_field_differences": differences,
                       "observed_difference_ratio": ratio,
                       "difference_to_finest_analytic_error":
                           differences[1] / reference_rows[-1][key]}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--mpi-exec")
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    args.exe = args.exe.resolve()
    args.input = args.input.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="wave-", dir=args.work.resolve()))
    print(f"Pressure wave artifacts: {work}", flush=True)
    report = {"schema": "avwis-mapped-pressure-wave-audit-v1",
              "final_velocity_time": FINAL_TIME, "shared_pressure_time": SHARED_PRESSURE_TIME,
              "fourier_relative_tolerance": FOURIER_RELATIVE_TOLERANCE,
              "grids": {}}
    for grid in (16, 32):
        final_rows, shared_rows, shared_fields = [], [], []
        for steps in (16, 32, 64):
            dt = FINAL_TIME / steps
            final, fields = run_case(args, work, grid, dt, steps)
            final_rows.append(final)
            shared_steps = round(SHARED_PRESSURE_TIME / dt) + 1
            shared, fields = (final, fields) if steps == shared_steps else run_case(
                args, work, grid, dt, shared_steps)
            require(close(shared["pressure_time"], SHARED_PRESSURE_TIME), "missing common pressure time")
            shared_rows.append(shared)
            shared_fields.append(fields)
        report["grids"][grid] = {"n_cell": [grid, grid, 4], "final": final_rows,
                                 "shared_pressure": shared_rows,
                                 "temporal": temporal_differences(shared_fields, shared_rows)}
    # A grid-halving ratio between 2**1.5 and 2**2.5 is consistent with
    # second-order spatial accuracy on this smooth, affine test.
    orders = {}
    for key in ("pressure_l2", "pressure_gradient_l2"):
        coarse, fine = (report["grids"][grid]["shared_pressure"] for grid in (16, 32))
        orders[key] = [math.log2(c[key] / f[key]) for c, f in zip(coarse, fine)]
    # Compare velocity at the common final velocity time; compare the momentum
    # balance with the same time layer at each step size across both grids.
    for key in ("velocity_l2", "momentum_balance_l2"):
        coarse, fine = (report["grids"][grid]["final"] for grid in (16, 32))
        orders[key] = [math.log2(c[key] / f[key]) for c, f in zip(coarse, fine)]
    for direction in (0, 1):
        orders[f"face_normal_gradient_{direction}_l2"] = [
            math.log2(c["final_face_gradient"]["directions"][direction]["normal_gradient_error_l2"]
                      / f["final_face_gradient"]["directions"][direction]["normal_gradient_error_l2"])
            for c, f in zip(*(report["grids"][grid]["shared_pressure"] for grid in (16, 32)))
        ]
    spatial_pass = all(1.5 <= order <= 2.5 for values in orders.values() for order in values)
    report.update(spatial_observed_order=orders,
                  spatial_order_bounds=[1.5, 2.5],
                  physical_pressure_time_order="NOT_ESTABLISHED",
                  status="PASS" if spatial_pass else "FAIL")
    (work / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    require(spatial_pass, f"wave spatial order outside [1.5, 2.5]; see {work / 'audit.json'}")


if __name__ == "__main__":
    main()
