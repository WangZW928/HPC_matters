#!/usr/bin/env python3
"""Audit time refinement and long-run invariants of the warped-wall flow."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np


FINAL_TIME = .08
PRESSURE_TIME = .04
TIME_STEPS = (4, 8, 16, 32)
DIVERGENCE_LIMIT = 1e-10
WALL_FLUX_LIMIT = 1e-13
WALL_VELOCITY_LIMIT = 1e-12
CROSS_BACKEND_LIMIT = 1e-12
MINIMUM_ORDER = 1.8
HEADER = "i,j,k,Fx,Fy,Fz,u,v,w,P_half,P_aligned,Fy_top"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def same_time(value, expected):
    return math.isclose(value, expected, abs_tol=1e-12, rel_tol=0)


def read_fields(path, grid):
    with path.open() as stream:
        require(stream.readline().strip() == HEADER, f"unexpected fields in {path}")
        rows = np.loadtxt(stream, delimiter=",", ndmin=2)
    k, j, i = np.indices((grid, grid, grid)).reshape(3, -1)
    require(rows.shape == (grid**3, 12) and np.isfinite(rows).all()
            and np.array_equal(rows[:, :3], np.column_stack((i, j, k))),
            f"nonfinite or incomplete fields: {path}")
    require(np.max(np.abs(rows[j == 0, 4])) <= WALL_FLUX_LIMIT
            and np.max(np.abs(rows[j == grid - 1, -1])) <= WALL_FLUX_LIMIT
            and np.all(rows[j != grid - 1, -1] == 0), f"field wall penetration in {path}")
    faces = np.concatenate((rows[:, 3:6].ravel(), rows[j == grid - 1, -1]))
    return {"F": faces, "Ucat": rows[:, 6:9], "P_half": rows[:, 9], "P": rows[:, 10]}


def check_measures(row, label):
    positive_fields = ("energy", "pressure_rms", "max_divergence",
                       "max_wall_flux", "max_wall_velocity")
    require(all(math.isfinite(row[key]) and row[key] >= 0 for key in positive_fields),
            f"{label}: nonfinite or negative energies/norms")
    require(row["max_divergence"] <= DIVERGENCE_LIMIT
            and row["max_wall_flux"] <= WALL_FLUX_LIMIT
            and row["max_wall_velocity"] <= WALL_VELOCITY_LIMIT
            and abs(row["net_volume_flux"]) <= 1e-12
            and abs(row["pressure_mean"]) <= 1e-12,
            f"{label}: divergence, walls, net flux, or pressure gauge out of bounds")


def validate_report(report, grid, steps, dt, sample, ranks, energy_constraint=False):
    require(report["schema"] == "avwis-general-flow-v1" and report["status"] == "COMPLETED"
            and report["mapping"] == "warped_periodic_channel"
            and report["n_cell"] == [grid] * 3 and report["ranks"] == ranks
            and report["steps"] == steps and report["dt"] == dt and report["viscosity"] == .01
            and same_time(report["pressure_sample_time"], sample)
            and report["rollback_verified"] is True, "flow configuration or rollback test")
    require(report.get("energy_constraint", False) == energy_constraint, "unexpected energy constraint")
    require(report["backend"] in ("CPU", "CUDA") and report["box_count"] >= 1
            and (ranks == 1 or report["box_count"] >= ranks), "backend or MPI box coverage")
    require(0 <= report["relative_area_closure"] <= 1e-12
            and math.isfinite(report["cell_volume_range"]) and report["cell_volume_range"] > 0
            and math.isfinite(report["max_cross_coefficient"]) and report["max_cross_coefficient"] > 0,
            "metric variation, cross terms, or discrete geometric closure")
    low, high = report["pressure_sample_bracket"]
    require(same_time((low + high) / 2, sample)
            and (same_time(high - low, dt) or same_time(high, low)),
            "pressure sample used the wrong midpoint bracket")
    initial, series = report["initial"], report["series"]
    check_measures(initial, "initial")
    require(initial["energy"] > 0 and len(series) == steps, "initial energy or missing time steps")
    previous_energy = initial["energy"]
    for step, row in enumerate(series, 1):
        require(row["step"] == step and same_time(row["time"], step * dt)
                and same_time(row["pressure_time"], (step - .5) * dt),
                f"incorrect velocity or pressure time at step {step}")
        check_measures(row, f"step {step}")
        if energy_constraint:
            slop = 128 * np.finfo(float).eps * previous_energy
            dissipation = row["viscous_dissipation"]
            require(dissipation > 0 and abs(row["energy"] - previous_energy + dt*dissipation) <= slop,
                    f"step {step}: energy balance")
            previous_energy = row["energy"]
        require(0 < row["iterations"] <= 40 and 0 < row["pressure_iterations"] <= 500
                and 0 <= row["fixed_point_error"] <= 1e-12
                and 0 <= row["momentum_defect"] <= 1e-12
                and 0 <= row["pressure_residual_l2"] <= 1e-12
                and 0 <= row["solver_max_divergence"] <= DIVERGENCE_LIMIT
                and 0 <= row["solver_max_boundary_flux_error"] <= WALL_FLUX_LIMIT,
                f"step {step}: projection or fixed point gate")
    require(series[-1]["pressure_rms"] > 1e-8 and 0 < series[-1]["energy"] < initial["energy"],
            "no pressure response or net kinetic energy decay")
    energies = [initial["energy"], *(row["energy"] for row in series)]
    energy_peak_ratio = max(energies) / initial["energy"]
    energy_max_growth = max(b - a for a, b in zip(energies, energies[1:])) / initial["energy"]
    if steps >= 1000:
        require(energy_peak_ratio <= 1 + 1e-12 and energy_max_growth <= 1e-12,
                "kinetic energy increased above roundoff during the long run")
    return {"grid": grid, "steps": steps, "dt": dt, "sample_time": sample,
            "backend": report["backend"], "ranks": ranks, "box_count": report["box_count"],
            "energy_peak_over_initial": energy_peak_ratio,
            "max_step_energy_growth_over_initial": energy_max_growth,
            "initial_energy": initial["energy"], "final_energy": series[-1]["energy"],
            "final_pressure_rms": series[-1]["pressure_rms"],
            "relative_area_closure": report["relative_area_closure"],
            "max_cross_coefficient": report["max_cross_coefficient"],
            "cell_volume_range": report["cell_volume_range"],
            **{f"series_max_{key}": max(row[key] for row in series) for key in
               ("max_divergence", "max_wall_flux", "max_wall_velocity", "iterations",
                "pressure_iterations", "fixed_point_error", "momentum_defect", "pressure_residual_l2")},
            "max_abs_net_volume_flux": max(abs(row["net_volume_flux"]) for row in series)}


def run_case(args, work, name, grid, steps, dt, sample, fields=True):
    directory = work / name
    directory.mkdir()
    max_grid = 3 if grid == 6 else 2 if args.mpi_exec else 4
    command = ([args.mpi_exec, "-n", str(args.ranks)] if args.mpi_exec else []) + [
        str(args.exe), f"avwis.steps={steps}", f"avwis.dt={dt:.17g}",
        f"avwis.n_cell={grid} {grid} {grid}", f"avwis.max_grid_size={max_grid}",
        f"avwis.pressure_sample_time={sample:.17g}", "avwis.verify_rollback=1"]
    if args.energy_constraint:
        command.append("avwis.energy_constraint=1")
    if fields:
        command.append("avwis.field_file=fields.csv")
    (directory / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    log_path = directory / "run.log"
    with log_path.open("w") as log:
        result = subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                                timeout=args.timeout)
    require(result.returncode == 0, f"{name}: process failure, see {log_path}")
    try:
        report = json.loads((directory / "general_flow.json").read_text())
        measures = validate_report(report, grid, steps, dt, sample, args.ranks if args.mpi_exec else 1,
                                   args.energy_constraint)
    except (RuntimeError, KeyError) as error:
        raise RuntimeError(f"{directory}: {error}") from error
    return {**measures, "directory": name}, read_fields(directory / "fields.csv", grid) if fields else None


def time_orders(fields):
    result = {}
    for key in ("F", "Ucat", "P"):
        jumps = [float(np.sqrt(np.mean((coarse[key] - fine[key])**2)))
                 for coarse, fine in zip(fields, fields[1:])]
        require(min(jumps) > 1e-13, f"{key}: time refinement signal is unresolved")
        result[key] = {"successive_differences_rms": jumps,
                       "observed_orders": [math.log2(c / f) for c, f in zip(jumps, jumps[1:])]}
    return result


def backend_errors(fields, reference):
    output = {}
    for key, observed in fields.items():
        denominator = np.linalg.norm(reference[key])
        require(denominator > 0, f"empty cross-backend reference {key}")
        output[key] = float(np.linalg.norm(observed - reference[key]) / denominator)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--mpi-exec")
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--suite", choices=("full", "short"), default="full")
    parser.add_argument("--energy-constraint", action="store_true")
    parser.add_argument("--reference", help="CPU short-run fields.csv", type=Path)
    args = parser.parse_args()
    args.exe = args.exe.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="flow-", dir=args.work.resolve()))
    print(f"General-flow audit artifacts: {work}", flush=True)
    short, short_fields = run_case(args, work, "short", 6, 8, FINAL_TIME / 8, PRESSURE_TIME)
    output = {"suite": args.suite, "energy_constraint": args.energy_constraint, "short": short, "status": "PASS"}
    if args.reference:
        errors = backend_errors(short_fields, read_fields(args.reference, 6))
        output["backend_relative_l2"] = errors
        if any(value > CROSS_BACKEND_LIMIT for value in errors.values()):
            output["status"] = "FAIL"
    if args.suite == "full":
        runs = [(short, short_fields) if steps == 8 else run_case(
            args, work, f"time-{steps}", 6, steps, FINAL_TIME / steps, PRESSURE_TIME)
            for steps in TIME_STEPS]
        orders = time_orders([fields for _, fields in runs])
        output["time"] = {"minimum_order": MINIMUM_ORDER, "orders": orders,
                          "runs": [measure for measure, _ in runs]}
        if any(order < MINIMUM_ORDER for data in orders.values() for order in data["observed_orders"]):
            output["status"] = "FAIL"
        output["long"], _ = run_case(args, work, "long", 4, 1000, .002, 1., fields=False)
    path = work / "audit.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    require(output["status"] == "PASS", f"general-flow comparison gate failed; see {path}")


if __name__ == "__main__":
    main()
