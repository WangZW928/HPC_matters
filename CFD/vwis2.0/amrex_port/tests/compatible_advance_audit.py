#!/usr/bin/env python3
"""Audit the compatible midpoint advance and optionally run the official NASA bump grids."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np


HEADER = "i,j,k,x,y,z,volume,Fx,Fy,Fz,u,v,w,P_aligned"
TRANSLATION = np.array([.31, -.17, .11])
VISCOSITY = .005
MIN_TIME_ORDER = 1.8
MIN_SPACE_ORDER = 1.7


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def unique_keys(items):
    output = {}
    for key, value in items:
        require(key not in output, f"duplicate report key {key}")
        output[key] = value
    return output


def read_fields(path, counts):
    with path.open() as stream:
        require(stream.readline().strip() == HEADER, f"unexpected fields in {path}")
        rows = np.loadtxt(stream, delimiter=",", ndmin=2)
    nx, ny, nz = counts
    k, j, i = np.indices((nz, ny, nx)).reshape(3, -1)
    require(rows.shape == (nx*ny*nz, 14) and np.isfinite(rows).all()
            and np.array_equal(rows[:, :3], np.column_stack((i, j, k)))
            and np.all(rows[:, 6] > 0), f"invalid or incomplete samples in {path}")
    return rows


def validate_report(row, steps, dt, viscosity, wall, ranks, nasa, rollback, checkerboard):
    require(row["schema"] == "avwis-compatible-advance-contract-v1"
            and row["backend"] in {"CPU", "CUDA"} and row["ranks"] == ranks
            and row["box_count"] >= ranks and row["steps"] == steps
            and row["dt"] == dt and row["viscosity"] == viscosity and row["wall"] == wall
            and row["nasa_grid"] is nasa and row["rollback"] is rollback
            and row["checkerboard"] is checkerboard, "fixture identity or coverage")
    require(all(math.isfinite(row[key]) and row[key] > 0 for key in
                ("initial_energy", "final_energy", "max_pressure", "velocity_change",
                 "max_convective_face_work", "max_pressure_face_work", "unprojected_energy"))
            and row["area_cross_ratio"] > .015 and row["volume_ratio"] > 1.05,
            "degenerate or nonfinite fixture")
    require(0 < row["projection_fraction_lost"] < 1 and
            0 <= row["projection_orthogonality_error"] <= 2e-10,
            "startup projection violates the kinetic norm")
    for key, limit in (
        ("max_divergence", 2e-9), ("max_wall_flux", 0), ("max_pressure_gauge", 2e-12),
        ("max_kinetic_residual", 1e-8), ("checkerboard_relative_error", 5e-9),
        ("max_relative_energy_growth", 5e-12), ("max_relative_energy_budget_error", 5e-12),
        ("global_relative_energy_budget_error", 2e-10),
    ):
        require(0 <= row[key] <= limit, f"{key} = {row[key]} exceeds {limit}")
    for key, limit in (("max_momentum_residual", 2e-8), ("global_relative_momentum_error", 2e-10)):
        require(len(row[key]) == 3 and all(0 <= x <= limit for x in row[key]), f"{key}: {row[key]}")
    for key in ("initial_momentum", "final_momentum", "wall_impulse"):
        require(len(row[key]) == 3 and all(map(math.isfinite, row[key])), f"{key}: {row[key]}")
    require(row["max_wall_force"] == 0 if wall == "periodic" else row["max_wall_force"] > 1e-9,
            "wall force did not match fixture")
    if viscosity == 0:
        require(row["dissipated_energy"] == row["max_viscous_face_work"] == 0,
                "inviscid fixture has viscous transport or dissipation")
    else:
        require(row["dissipated_energy"] > 0 and row["max_viscous_face_work"] > 0,
                "viscous transport or dissipation was not exercised")


def run_case(args, work, name, *, n, steps, dt, viscosity, wall="periodic",
             nasa=None, fields=False, rollback=False, checkerboard=False):
    directory = work / name
    directory.mkdir()
    command = [str(args.exe)]
    if args.mpi_exec:
        command = [args.mpi_exec, args.mpi_numproc_flag, str(args.ranks), *args.mpi_preflag,
                   *command, *args.mpi_postflag]
    command += [f"test.n={n}", f"test.steps={steps}", f"test.dt={dt:.17g}",
                f"test.viscosity={viscosity:.17g}", f"test.wall={wall}",
                f"test.max_grid={args.max_grid}", f"test.pressure_method={args.pressure_method}",
                f"test.rollback={int(rollback)}", f"test.checkerboard={int(checkerboard)}"]
    if nasa:
        topology = directory / "single_block.topology"
        topology.write_text("1\n0 0 0 1 2 3\n")
        command += [f"test.nasa_grid={nasa}", f"test.topology={topology}"]
    if fields:
        command.append("test.fields=fields.csv")
    log_path = directory / "run.log"
    (directory / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    with log_path.open("w") as log:
        result = subprocess.run(command, cwd=directory, stdout=log,
                                stderr=subprocess.STDOUT, timeout=args.timeout, check=False)
    require(result.returncode == 0, f"{name} failed with exit {result.returncode}, see {log_path}")
    prefix = "COMPATIBLE_ADVANCE "
    records = [line.removeprefix(prefix) for line in log_path.read_text().splitlines()
               if line.startswith(prefix)]
    require(len(records) == 1, f"missing or duplicate contract report in {log_path}")
    row = json.loads(records[0], object_pairs_hook=unique_keys)
    validate_report(row, steps, dt, viscosity, wall, args.ranks if args.mpi_exec else 1,
                    nasa is not None, rollback, checkerboard)
    if nasa:
        with nasa.open() as grid:
            require(grid.readline().split() == ["1"], "NASA fixture is not single block")
            counts = tuple(int(x)-1 for x in grid.readline().split())
        require(tuple(row["n_cell"]) == counts and counts in {(4, 44, 20), (8, 88, 40)},
                f"{nasa} does not match either official NASA resolution")
        row["grid"] = str(nasa)
    else:
        require(row["n_cell"] == [n]*3, f"{name} used the wrong analytic resolution")
    row["directory"] = name
    return row, read_fields(directory / "fields.csv", row["n_cell"]) if fields else None


def rms(error, weights):
    return np.sqrt(np.average(error**2, axis=0, weights=weights))


def temporal_orders(samples, minimum):
    volume = samples[0][:, 6]
    require(all(np.array_equal(s[:, :7], samples[0][:, :7]) for s in samples),
            "time refinement grids differ")
    jumps = np.array([rms(a[:, 7:] - b[:, 7:], volume) for a, b in zip(samples, samples[1:])])
    require(np.min(jumps) > 1e-12, "unresolved time refinement signal")
    orders = np.log2(jumps[:-1] / jumps[1:])
    return {key: {"successive_differences_rms": jumps[:, c].tolist(),
                  "orders": orders[:, c].tolist(), "pass": bool(np.min(orders[:, c]) >= minimum)}
            for c, key in enumerate(("Fx", "Fy", "Fz", "u", "v", "w", "pressure"))}


def abc_fluctuation(xyz, time, viscosity):
    x, y, z = (2*np.pi*(xyz - time*TRANSLATION)).T
    scale = .23*np.exp(-4*np.pi**2*viscosity*time)
    return scale*np.column_stack((np.sin(z)+np.cos(y), np.sin(x)+np.cos(z), np.sin(y)+np.cos(x)))


def warp(logical):
    x, y, z = logical.T
    return np.column_stack((
        x+.055*np.sin(2*np.pi*y+.2)*np.sin(2*np.pi*z+.1)+.018*np.sin(2*np.pi*x)*np.cos(2*np.pi*y),
        y+.045*np.sin(2*np.pi*z+.4)*np.sin(2*np.pi*x-.3),
        z+.032*np.sin(2*np.pi*x+.6)*np.sin(2*np.pi*y-.2),
    ))


def exact_flux(indices, n, time, viscosity):
    # Integrate the analytic velocity over each oriented planar triangle
    # with a degree-two quadrature rule. The output is volume flux, not a
    # contravariant velocity. The spatial comparison divides by face area.
    flux, area = (np.empty((len(indices), 3)) for _ in range(2))
    axes = np.eye(3)
    for d in range(3):
        a, b = axes[(d+1) % 3], axes[(d+2) % 3]
        vertices = [warp((indices+offset)/n) for offset in (0, a, a+b, b)]
        total = np.zeros(len(indices))
        oriented_area = np.zeros_like(indices)
        for q, r in ((1, 2), (2, 3)):
            p0, p1, p2 = vertices[0], vertices[q], vertices[r]
            triangle = .5*np.cross(p1-p0, p2-p0)
            # Barycentric coordinates are the three permutations of (2/3, 1/6, 1/6).
            mean = sum(abc_fluctuation((4*p+other+last)/6, time, viscosity)
                       for p, other, last in ((p0, p1, p2), (p1, p0, p2), (p2, p0, p1)))/3
            total += np.sum((mean+TRANSLATION)*triangle, axis=1)
            oriented_area += triangle
        flux[:, d] = total
        area[:, d] = np.linalg.norm(oriented_area, axis=1)
    return flux, area


def spatial_errors(rows, n, final_time, viscosity):
    xyz, volume = rows[:, 3:6], rows[:, 6]
    fluctuation = abc_fluctuation(xyz, final_time/2, viscosity)
    exact_pressure = -.5*np.sum(fluctuation**2, axis=1)
    exact_pressure -= np.average(exact_pressure, weights=volume)
    exact_velocity = TRANSLATION+abc_fluctuation(xyz, final_time, viscosity)
    flux, area = exact_flux(rows[:, :3], n, final_time, viscosity)
    error = np.column_stack(((rows[:, 7:10]-flux)/area, rows[:, 10:13]-exact_velocity,
                             rows[:, 13]-exact_pressure))
    return rms(error, volume)


def spatial_orders(errors, grids, minimum):
    errors = np.asarray(errors)
    require(np.min(errors) > 1e-12, "unresolved space refinement signal")
    orders = np.log(errors[:-1]/errors[1:]) / np.log(np.array(grids[1:])/grids[:-1])[:, None]
    quantities = ("Fx_per_area", "Fy_per_area", "Fz_per_area", "u", "v", "w", "pressure")
    return {key: {"errors_rms": errors[:, c].tolist(), "orders": orders[:, c].tolist(),
                  "pass": bool(np.min(orders[:, c]) >= minimum)}
            for c, key in enumerate(quantities)}


def compare_peer(observed, reference):
    require(observed.shape == reference.shape and np.array_equal(observed[:, :3], reference[:, :3])
            and np.max(np.abs(observed[:, 3:7]-reference[:, 3:7])) <= 1e-14,
            "peer grid differs")
    denominator = np.linalg.norm(reference[:, 7:], axis=0)
    require(np.min(denominator) > 0, "peer reference is degenerate")
    error = np.linalg.norm(observed[:, 7:]-reference[:, 7:], axis=0)/denominator
    return {"relative_l2": error.tolist(), "pass": bool(np.max(error) < 5e-10)}


def analytic_suite(args, work):
    output = {}
    output["inviscid"], periodic = run_case(args, work, "periodic-inviscid", n=8, steps=8,
                                           dt=.01, viscosity=0, rollback=True, checkerboard=True,
                                           fields=True)
    output["slip"], _ = run_case(args, work, "slip-inviscid", n=8, steps=8,
                                 dt=.01, viscosity=0, wall="slip")
    output["no_slip"], _ = run_case(args, work, "no-slip-viscous", n=8, steps=8,
                                    dt=.01, viscosity=VISCOSITY, wall="no_slip")
    if args.reference:
        output["backend_comparison"] = compare_peer(periodic, read_fields(args.reference, [8]*3))
    if args.short:
        return output
    final_time = .08
    timing = [run_case(args, work, f"time-{steps}", n=8, steps=steps,
                       dt=final_time/steps, viscosity=VISCOSITY, fields=True)
              for steps in (4, 8, 16, 32)]
    output["time"] = {"minimum_order": MIN_TIME_ORDER,
                      "runs": [run for run, _ in timing],
                      "components": temporal_orders([sample for _, sample in timing], MIN_TIME_ORDER)}
    if args.space:
        grids = (8, 12, 16)
        final_time, steps = .04, 8
        spatial = [run_case(args, work, f"space-{n}", n=n, steps=steps, dt=final_time/steps,
                            viscosity=VISCOSITY, fields=True)
                   for n in grids]
        errors = [spatial_errors(fields, n, final_time, VISCOSITY)
                  for n, (_, fields) in zip(grids, spatial)]
        output["space"] = {"minimum_order": MIN_SPACE_ORDER,
                           "runs": [run for run, _ in spatial],
                           "components": spatial_orders(errors, grids, MIN_SPACE_ORDER)}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--max-grid", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--mpi-exec")
    parser.add_argument("--mpi-numproc-flag", default="-n")
    parser.add_argument("--mpi-preflag", action="append", default=[])
    parser.add_argument("--mpi-postflag", action="append", default=[])
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--short", action="store_true", help="skip temporal refinement")
    parser.add_argument("--space", action="store_true", help="check convergence against the exact ABC vortex")
    parser.add_argument("--reference", type=Path, help="compare the periodic inviscid sample to an earlier fields.csv")
    parser.add_argument("--nasa-grid", action="append", default=[], type=Path,
                        help="one or both official single-block bump3dgrid.p3dfmt files")
    parser.add_argument("--steps", type=int, default=1000, help="number of steps on each NASA grid")
    parser.add_argument("--pressure-method", choices=("diagonal", "normal-ldlt", "geometric-mg"))
    args = parser.parse_args()
    require(not (args.short and args.space), "--short excludes --space")
    require(args.max_grid >= 2 and args.steps >= 2 and args.ranks >= 1 and args.timeout > 0,
            "invalid run controls")
    args.exe = args.exe.resolve()
    args.pressure_method = args.pressure_method or ("normal-ldlt" if args.nasa_grid else "diagonal")
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="compatible-", dir=args.work.resolve()))
    print(f"Compatible advance audit artifacts at {work}", flush=True)
    if args.nasa_grid:
        output = {"nasa": [run_case(args, work, f"nasa-{index}", n=8, steps=args.steps, dt=1e-4,
                                    viscosity=1e-9, wall="slip", nasa=grid.resolve())[0]
                           for index, grid in enumerate(args.nasa_grid, 1)]}
        nasa = sorted(output["nasa"], key=lambda row: math.prod(row["n_cell"]))
        if len(nasa) == 2 and nasa[0]["n_cell"] != nasa[1]["n_cell"]:
            require(nasa[1]["projection_fraction_lost"] < nasa[0]["projection_fraction_lost"],
                    "startup projection energy loss did not decrease on the finer NASA grid")
    else:
        output = analytic_suite(args, work)
    gates = [entry["pass"] for key in ("time", "space")
             for entry in output.get(key, {}).get("components", {}).values()]
    gates.append(output.get("backend_comparison", {}).get("pass", True))
    output["status"] = "PASS" if all(gates) else "FAIL"
    path = work / "audit.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    require(output["status"] == "PASS", f"refinement or peer comparison failed, see {path}")


if __name__ == "__main__":
    main()
