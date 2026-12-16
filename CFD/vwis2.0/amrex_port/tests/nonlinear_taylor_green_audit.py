#!/usr/bin/env python3
"""Measure unforced Taylor-Green pressure accuracy at the explicit time layer."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

DT = .000125
FINAL_TIME = .002
VISCOSITY = .01
SPEED = .25
STARTUP_RELATIVE_BUDGET = 1e-8
ORDER_BOUNDS = (1.5, 2.5)
REFERENCE_RELATIVE_TOLERANCE = 1e-11
RMS_KEYS = ("pressure_l2", "velocity_l2", "advanced_velocity_l2",
            "phi_rms", "pressure_rms", "analytic_pressure_rms", "velocity_rms")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(value, expected):
    return math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-15)


def mode_coefficients(grid):
    q = 2 * math.pi / grid
    sinc = math.sin(q) / q
    return sinc, sinc**2 * math.cos(q), 2 * VISCOSITY * (2 * math.pi * sinc)**2


def validate_report(report, grid, dt, final_time, ranks):
    advances = round(final_time / dt) + 1
    require(report["schema"] == "avwis-nonlinear-taylor-green-v1"
            and report["status"] == "COMPLETED" and report["forcing"] == "none"
            and report["pressure_time_layer"] == "explicit n; paired with pre-step velocity",
            "vortex contract")
    require(report["ranks"] == ranks and report["advances"] == advances
            and report["n_cell"] == [grid, grid, 4] and close(report["dt"], dt)
            and close(report["viscosity"], VISCOSITY) and close(report["velocity_amplitude"], SPEED),
            "vortex configuration")
    for field, limit in (("initial_divergence_linf", 1e-10), ("max_divergence", 1e-10),
                         ("max_full_relative_residual", 1e-11)):
        require(0 <= report[field] <= limit, f"{field} exceeds original limit")
    gap = min(4 * (n * math.sin(math.pi / n))**2 for n in (grid, 4))
    rhs = report["initial_divergence_linf"] / dt
    bound = rhs / (gap * SPEED**2 / 4)
    require(close(report["startup_laplacian_gap"], gap)
            and close(report["startup_rhs_linf"], rhs)
            and close(report["startup_pressure_relative_bound"], bound)
            and close(report["startup_pressure_relative_budget"], STARTUP_RELATIVE_BUDGET)
            and bound <= STARTUP_RELATIVE_BUDGET, "startup divergence/dt pressure budget")
    series = report["series"]
    require(len(series) == advances, "number of advances")
    sinc, pressure_response, decay = mode_coefficients(grid)
    for n, row in enumerate(series):
        time = n * dt
        require(row["step"] == n + 1 and close(row["pressure_time"], time)
                and close(row["velocity_time"], time)
                and close(row["advanced_velocity_time"], time + dt),
                f"vortex pressure/velocity time layer at step {n + 1}")
        exact_rms = SPEED**2 / 4 * math.exp(-4 * VISCOSITY * (2 * math.pi)**2 * time)
        require(close(row["analytic_pressure_rms"], exact_rms), "analytic pressure decay")
        require(all(math.isfinite(row[key]) and row[key] > 0 for key in RMS_KEYS)
                and abs(row["pressure_mean"]) <= 1e-12
                and abs(row["pressure_rms"] - exact_rms) <= row["pressure_l2"] + 1e-14,
                "finite nontrivial pressure and velocity norms")
        amplitude = SPEED * (1 - decay * dt)**n
        pressure_rms = amplitude**2 / 4 * pressure_response
        velocity_rms = amplitude * sinc / math.sqrt(2)
        exact_velocity_rms = SPEED * math.exp(-2 * VISCOSITY * (2 * math.pi)**2 * time) / math.sqrt(2)
        pressure_tolerance = REFERENCE_RELATIVE_TOLERANCE * exact_rms
        velocity_tolerance = REFERENCE_RELATIVE_TOLERANCE * exact_velocity_rms
        require(abs(row["pressure_rms"] - pressure_rms) <= pressure_tolerance
                and abs(row["velocity_rms"] - velocity_rms) <= velocity_tolerance
                and abs(row["pressure_l2"] - abs(pressure_rms - exact_rms)) <= pressure_tolerance
                and abs(row["velocity_l2"] - abs(velocity_rms - exact_velocity_rms)) <= velocity_tolerance,
                f"vortex disagrees with independent fully discrete mode at step {n + 1}")
    # Centering the two integrated faces multiplies the transverse cell mode
    # by cos(q/2) sinc(q/2) = sin(q)/q on a square Cartesian grid.
    exact_start_error = SPEED / math.sqrt(2) * (1 - sinc)
    require(close(series[0]["velocity_l2"], exact_start_error),
            "startup velocity disagrees with exact integrated faces")
    require(close(series[0]["pressure_l2"], series[0]["phi_rms"]),
            "first pressure update differs from the initialized analytic datum plus Phi")
    return series


def run(args, work, grid, dt, final_time, name):
    run_dir = work / name
    run_dir.mkdir()
    command = ([args.mpi_exec, "-n", str(args.ranks)] if args.mpi_exec else []) + [
        str(args.exe), str(args.input), f"avwis.n_cell={grid} {grid} 4",
        f"avwis.dt={dt:.17g}", f"avwis.final_time={final_time:.17g}"]
    (run_dir / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    log_path = run_dir / "run.log"
    with log_path.open("w") as log:
        result = subprocess.run(command, cwd=run_dir, stdout=log, stderr=subprocess.STDOUT,
                                timeout=args.timeout)
    require(result.returncode == 0, f"vortex process failed, see {log_path}")
    report = json.loads((run_dir / "nonlinear_taylor_green.json").read_text())
    try:
        rows = validate_report(report, grid, dt, final_time, args.ranks if args.mpi_exec else 1)
    except (ValueError, KeyError) as error:
        raise ValueError(f"{run_dir}: {error}") from error
    return {"n_cell": grid, "dt": dt, "first": rows[0], "final": rows[-1],
            "startup_pressure_relative_bound": report["startup_pressure_relative_bound"],
            "max_divergence": report["max_divergence"],
            "max_full_relative_residual": report["max_full_relative_residual"], "directory": name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--mpi-exec")
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    args.exe = args.exe.resolve()
    args.input = args.input.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="vortex-", dir=args.work.resolve()))
    print(f"Nonlinear Taylor-Green artifacts: {work}", flush=True)
    space = [run(args, work, n, DT, FINAL_TIME, f"grid-{n}") for n in (16, 32, 64)]
    time = [space[1]] + [run(args, work, 32, DT / factor, FINAL_TIME, f"dt-{factor}")
                         for factor in (2, 4)]
    orders = {
        f"{layer}_{metric}": [math.log2(c[layer][metric] / f[layer][metric])
                             for c, f in zip(space, space[1:])]
        for layer in ("first", "final") for metric in ("pressure_l2", "velocity_l2")
    }
    sinc, pressure_response, decay = mode_coefficients(32)
    semidiscrete_amplitude = SPEED * math.exp(-decay * FINAL_TIME)
    semidiscrete = {"pressure_rms": semidiscrete_amplitude**2 / 4 * pressure_response,
                    "velocity_rms": semidiscrete_amplitude * sinc / math.sqrt(2)}
    temporal_errors = {key: [abs(run["final"][key] - exact) for run in time]
                       for key, exact in semidiscrete.items()}
    temporal_orders = {
        key: [math.log2(c / f) for c, f in zip(errors, errors[1:])]
        for key, errors in temporal_errors.items()
    }
    temporal_pass = all(.9 <= value <= 1.1 for values in temporal_orders.values() for value in values)
    passed = temporal_pass and all(ORDER_BOUNDS[0] <= value <= ORDER_BOUNDS[1]
                 for values in orders.values() for value in values)
    audit = {"status": "PASS" if passed else "FAIL", "spatial_order_bounds": ORDER_BOUNDS,
             "spatial_observed_order": orders, "spatial_sweep": space, "dt_sweep": time,
             "semidiscrete_temporal": {"reference": semidiscrete, "errors": temporal_errors,
                                       "orders": temporal_orders, "bounds": [.9, 1.1]},
             "physical_pressure_time_order": "NOT_ESTABLISHED"}
    (work / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    require(passed, f"unexpected vortex spatial or semidiscrete temporal order, see {work / 'audit.json'}")


if __name__ == "__main__":
    main()
