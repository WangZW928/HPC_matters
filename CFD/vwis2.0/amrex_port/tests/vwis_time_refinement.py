#!/usr/bin/env python3
"""Measure native CN and BDF2 temporal order on the three-dimensional warped channel."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from general_flow_audit import DIVERGENCE_LIMIT, WALL_FLUX_LIMIT, check_measures, require, time_orders


GRID = 12
BOX_SIZE = 6
FINAL_TIME = .04
PRESSURE_TIME = .03
VISCOSITY = .01
METHODS = ("vwis_cn", "vwis_bdf2")
LEVEL_STEPS = (8, 16, 32, 64, 128)
ORDER_RANGE = (1.90, 2.10)
CLOCK_TOLERANCE = 2e-15
SOLVER_CONTROLS = {
    "relative_tolerance": 1e-13, "absolute_tolerance": 1e-15, "max_iterations": 40,
    "divergence_tolerance": DIVERGENCE_LIMIT, "pressure_max_iterations": 500,
    "krylov_restart": 20, "max_linear_iterations": 200,
}
PRESSURE_CONTROLS = {"pressure_relative_tolerance": 1e-12, "pressure_absolute_tolerance": 1e-16}
PRECONDITIONERS = ("normal_ldlt", "diagonal", "geometric_mg", "boomer_amg")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close_time(actual, expected):
    return math.isclose(actual, expected, rel_tol=0, abs_tol=CLOCK_TOLERANCE)


def step_method(scheme, step, dt):
    bdf2 = scheme == "vwis_bdf2" and step > 1
    return ("vwis_bdf2" if bdf2 else "vwis_cn", 1.5 if bdf2 else 1,
            (step if bdf2 else step-.5)*dt)


def check_pressure_sample(report, scheme, steps):
    series = report["series"]
    n = 3*steps//4
    lower = series[n-1]["pressure_time"]
    upper = lower if scheme == "vwis_bdf2" else series[n]["pressure_time"]
    require(report["pressure_sample_ready"] is True and report["pressure_sample_time"] == PRESSURE_TIME and
            report["pressure_sample_bracket"] == [lower, upper] and
            (close_time(lower, PRESSURE_TIME) if scheme == "vwis_bdf2" else lower < PRESSURE_TIME < upper),
            "pressure sample did not use the required accepted endpoint or consecutive midpoints")


def check_step(row, scheme, step, dt):
    actual_method, coefficient, pressure_time = step_method(scheme, step, dt)
    require(type(row["step"]) is int and row["step"] == step and row["time_scheme"] == actual_method and
            row["time_coefficient"] == coefficient and row["advance_status"] == "Converged" and
            close_time(row["time"], step*dt) and close_time(row["pressure_time"], pressure_time),
            f"step {step}: wrong startup, accepted method, or clock")
    check_measures(row, f"step {step}")
    iterations, pressure_iterations, linear, evaluations, rejected = (
        row[key] for key in ("iterations", "pressure_iterations", "linear_iterations",
                            "nonlinear_evaluations", "rejected_steps"))
    require(all(type(n) is int and n >= 0 for n in (iterations, pressure_iterations, linear, evaluations, rejected))
            and 0 < iterations <= SOLVER_CONTROLS["max_iterations"]
            and 0 < pressure_iterations <= SOLVER_CONTROLS["pressure_max_iterations"]
            and evaluations-rejected in (iterations, iterations+1)
            and 0 < linear <= iterations*SOLVER_CONTROLS["max_linear_iterations"],
            f"step {step}: invalid nonlinear, GMRES or pressure solve counts")
    initial, final = row["initial_residual_l2"], row["final_residual_l2"]
    require(math.isfinite(initial) and math.isfinite(final) and 0 <= final < initial and
            final <= SOLVER_CONTROLS["absolute_tolerance"] + SOLVER_CONTROLS["relative_tolerance"]*initial and
            0 <= row["momentum_defect"] == row["fixed_point_error"] <= min(1e-12, final) and
            0 <= row["pressure_residual_l2"] <= 1e-12 and
            0 <= row["solver_max_divergence"] <= DIVERGENCE_LIMIT and
            0 <= row["solver_max_boundary_flux_error"] <= WALL_FLUX_LIMIT and
            all(0 < row[key] < math.inf for key in ("min_spacing", "cfl_dt")),
            f"step {step}: invalid residual, pressure solve, boundary flux or CFL diagnostics")


def check_report(report, scheme, steps, backend, ranks, preconditioner):
    dt = FINAL_TIME/steps
    expected_schema = "avwis-general-flow-v2" if scheme == "vwis_bdf2" else "avwis-general-flow-v1"
    require(report["schema"] == expected_schema and report["status"] == "COMPLETED" and
            report["initial_step"] == 0 and report["stop_after"] == report["steps"] == steps and
            len(report["series"]) == steps and report["time_scheme"] == scheme and
            report["nonlinear_solver"] == "newton_gmres", "incomplete run or wrong time integration")
    require(report["mapping"] == "warped_periodic_channel" and
            report["grid_fingerprint"] == "warped-periodic-channel-v1" and report["grid_blocks"] == [] and
            report["n_cell"] == [GRID]*3 and report["box_count"] == (GRID//BOX_SIZE)**3 and
            report["ranks"] == ranks and report["backend"] == backend.upper(),
            "wrong mapping, cell layout, execution backend or rank count")
    require(report["dt"] == dt and report["viscosity"] == VISCOSITY and report["st"] == 1 and
            report["energy_constraint"] is False and report["local_conservation"] is False and
            report["vwis_zero_padded_restart"] is False and
            report["velocity_authority"] == "integrated_face_flux" and report["pressure_operator"] == "general_face" and
            report["pressure_preconditioner"] == preconditioner and
            all(report[key] == value for key, value in SOLVER_CONTROLS.items()),
            "incorrect physical or nonlinear solver controls")
    require(0 <= report["relative_area_closure"] <= 1e-12 and
            all(0 < report[key] < math.inf for key in ("cell_volume_range", "max_cross_coefficient")),
            "missing nonorthogonality, volume variation or metric closure")
    initial = report["initial"]
    check_measures(initial, "initial")
    require(initial["energy"] > 0 and initial["pressure_rms"] == 0, "wrong initial vortex or pressure")
    for step, row in enumerate(report["series"], 1):
        check_step(row, scheme, step, dt)
    final = report["series"][-1]
    require(close_time(final["time"], FINAL_TIME) and report["accepted_time"] == final["time"] and
            report["accepted_pressure_time"] == final["pressure_time"] and
            0 < final["energy"] < initial["energy"] and final["pressure_rms"] > 1e-8,
            "wrong final state, accepted clock, or missing pressure response")
    check_pressure_sample(report, scheme, steps)
    return {"pressure_bracket": report["pressure_sample_bracket"],
            "accepted_time": final["time"], "accepted_pressure_time": final["pressure_time"],
            "initial_energy": initial["energy"], "final_energy": final["energy"],
            "max_divergence": max(row["max_divergence"] for row in report["series"]),
            "max_nonlinear_residual_l2": max(row["final_residual_l2"] for row in report["series"])}


def read_fields(path, scheme, grid=GRID):
    current_pressure = "P_accepted" if scheme == "vwis_bdf2" else "P_half"
    with path.open() as stream:
        header = f"i,j,k,Fx,Fy,Fz,u,v,w,{current_pressure},P_aligned,Fy_top"
        require(stream.readline().strip() == header, "unexpected field columns or native pressure time label")
        rows = np.loadtxt(stream, delimiter=",", ndmin=2)
    k, j, i = np.indices((grid, grid, grid)).reshape(3, -1)
    require(rows.shape == (grid**3, 12) and np.isfinite(rows).all() and
            np.array_equal(rows[:, :3], np.column_stack((i, j, k))),
            "nonfinite, incomplete or reordered volume field indices")
    require(np.max(np.abs(rows[j == 0, 4])) <= WALL_FLUX_LIMIT and
            np.max(np.abs(rows[j == grid-1, 11])) <= WALL_FLUX_LIMIT and
            np.all(rows[j != grid-1, 11] == 0), "invalid physical wall face flux")
    flux = rows[:, 3:6].reshape(grid, grid, grid, 3)
    fx, fy, fz = np.moveaxis(flux, -1, 0)
    fy_top = rows[j == grid-1, 11].reshape(grid, 1, grid)
    net_flux = (np.roll(fx, -1, axis=2)-fx + np.roll(fz, -1, axis=0)-fz +
                np.concatenate((fy[:, 1:, :], fy_top), axis=1)-fy)
    # CSV fluxes determine integrated continuity without requiring cell metrics.
    net_flux_max = float(np.max(np.abs(net_flux)))
    require(net_flux_max <= WALL_FLUX_LIMIT, "serialized face fluxes fail local continuity")
    velocity = rows[:, 6:9].reshape(grid, grid, grid, 3)
    spatial_changes = [float(np.linalg.norm(np.diff(velocity, axis=d))) for d in range(3)]
    component_norms = np.linalg.norm(rows[:, 6:9], axis=0)
    require(min(spatial_changes) > 1e-8 and np.min(component_norms) > 1e-8,
            "velocity lacks spatial variation in three dimensions")
    sampled = rows[:, 10]-np.mean(rows[:, 10])
    accepted = rows[:, 9]-np.mean(rows[:, 9])
    require(np.linalg.norm(sampled) > 1e-8 and np.linalg.norm(sampled-accepted) > 1e-8,
            "missing aligned pressure or duplicated final pressure")
    # Low i and k faces count periodic seams once. Include the high j wall.
    fields = {"Ucat": velocity, "F": np.concatenate((flux.ravel(), fy_top.ravel())), "P": sampled}
    return fields, {"max_integrated_net_flux": net_flux_max, "velocity_spatial_changes_l2": spatial_changes}


def second_order(fields, steps):
    require(len(fields) == len(steps) and len(steps) >= 3 and
            all(fine == 2*coarse for coarse, fine in zip(steps, steps[1:])),
            "at least three successively halved time steps are required")
    orders = time_orders(fields)
    for field, data in orders.items():
        data["triples"] = [{"steps": list(steps[n:n+3]), "order": order}
                           for n, order in enumerate(data["observed_orders"])]
        require(all(math.isfinite(order) and ORDER_RANGE[0] <= order <= ORDER_RANGE[1]
                    for order in data["observed_orders"]),
                f"{field}: orders {data['observed_orders']} fall outside {ORDER_RANGE}")
    return orders


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")


def run_case(args, work, scheme, steps, binary_sha):
    directory = work / f"{scheme}-{steps}"
    directory.mkdir()
    command = ([args.mpi_exec, "-n", str(args.ranks)] if args.mpi_exec else []) + [
        str(args.exe), f"avwis.n_cell={GRID} {GRID} {GRID}", f"avwis.max_grid_size={BOX_SIZE}",
        f"avwis.dt={FINAL_TIME/steps:.17g}", f"avwis.viscosity={VISCOSITY}", f"avwis.steps={steps}",
        f"avwis.time_scheme={scheme}", "avwis.nonlinear_solver=newton_gmres",
        f"avwis.pressure_sample_time={PRESSURE_TIME}", f"avwis.pressure_preconditioner={args.preconditioner}",
        "avwis.report_file=run.json", "avwis.field_file=fields.csv",
        *[f"avwis.{key}={value}" for key, value in {**SOLVER_CONTROLS, **PRESSURE_CONTROLS}.items()],
    ]
    save(directory / "command.json", command)
    outcome = {"returncode": None, "executable_sha256": binary_sha}
    with (directory / "run.log").open("w") as log:
        try:
            require(checksum(args.exe) == binary_sha, "solver executable changed before launch")
            outcome["returncode"] = subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                                                   timeout=args.timeout).returncode
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as failure:
            outcome["error"] = str(failure)
    save(directory / "run-status.json", outcome)
    require(outcome["returncode"] == 0, f"{directory}: process failure, see run.log and run-status.json")
    report, path = directory / "run.json", directory / "fields.csv"
    measures = check_report(json.loads(report.read_text()), scheme, steps, args.backend, args.ranks,
                            args.preconditioner)
    fields, volume_metrics = read_fields(path, scheme)
    return fields, {"directory": str(directory), "steps": steps, "dt": FINAL_TIME/steps,
                    "report_sha256": checksum(report), "fields_sha256": checksum(path), **measures, **volume_metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--mpi-exec")
    parser.add_argument("--preconditioner", choices=PRECONDITIONERS,
                        help="defaults to normal_ldlt on CPU and geometric_mg on CUDA")
    parser.add_argument("--levels", type=int, choices=(3, 5), default=5)
    parser.add_argument("--timeout", type=int, default=180, help="per-run timeout in seconds")
    args = parser.parse_args()
    if args.ranks < 1 or (args.ranks > 1 and not args.mpi_exec) or args.timeout <= 0:
        parser.error("use a positive rank count and timeout, with an MPI launcher for multiple ranks")
    args.exe = args.exe.resolve()
    args.preconditioner = args.preconditioner or ("normal_ldlt" if args.backend == "cpu" else "geometric_mg")
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="native-refinement-", dir=args.work.resolve()))
    print(f"VWiS temporal refinement artifacts: {work}", flush=True)
    levels = LEVEL_STEPS[:args.levels]
    summary = {"status": "FAIL", "backend": args.backend, "ranks": args.ranks, "preconditioner": args.preconditioner,
               "grid": [GRID]*3, "final_time": FINAL_TIME, "pressure_sample_time": PRESSURE_TIME,
               "order_range": ORDER_RANGE, "methods": {}}
    try:
        binary_sha = checksum(args.exe)
        summary["executable_sha256"] = binary_sha
        for scheme in METHODS:
            record = summary["methods"][scheme] = {"runs": []}
            fields = []
            for steps in levels:
                data, run = run_case(args, work, scheme, steps, binary_sha)
                record["runs"].append(run)
                fields.append(data)
            record["fields"] = second_order(fields, levels)
        summary["status"] = "PASS"
    except (RuntimeError, OSError, ValueError, TypeError, KeyError) as failure:
        summary["error"] = str(failure)
        print(failure)
    save(work / "audit.json", summary)
    print(f"{summary['status']}: {work / 'audit.json'}")
    return int(summary["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
