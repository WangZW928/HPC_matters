#!/usr/bin/env python3
"""Compare complete NASA bump grids with the native type-5/type-4 channel."""

import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from audit import PHYSICAL, PRESSURE_LIMIT, SNES_ABSOLUTE_LIMIT, require, require_cn_report
from bump_channel import (
    PRESSURE_ABSOLUTE_LIMIT, PRESSURE_DROP_ERROR_LIMIT, PRESSURE_FIELD_ERROR_LIMIT,
    adjacent, comparison, face_areas, initial_fields, metrics, provenance,
    read_amrex_state, read_native_state, signed_net_flux,
    verify_native_solver,
)
from bump_channel_full import read_full_grid
from taylor_green import write_native

DT = 1e-5
VISCOSITY = 1e-6
FLOW = 5.0
HYPRE_COARSE_RELAXATION_ABSOLUTE_TARGET = 5e-11
HYPRE_FINE_GRID_TARGETS = (1e-11, 2e-12)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_inputs(grid, directory, outlet_compatible):
    nodes = read_full_grid(grid)
    data = np.fromstring((directory / "grid.dat").read_text(), sep=" ")
    require(tuple(data[:4]) == (1, *nodes.shape[:-1][::-1]) and
            np.array_equal(data[4:].reshape(3, *nodes.shape[:-1]),
                           np.moveaxis(nodes, -1, 0)),
            "prepared geometry differs from the unbuffered full NASA grid")
    areas = face_areas(nodes)
    flux, _ = initial_fields(nodes, areas)
    if outlet_compatible:
        # Constant streamfunction in the last cell gives the discrete
        # type-4 outflow extrapolation and retains zero net cell flux.
        flux[2][-1] = flux[2][-2]
        flux[1][-1] = 0
    require(np.array_equal(np.fromstring((directory / "initial_faces.dat").read_text(), sep=" "),
                           np.concatenate([f.ravel() for f in flux])),
            "prepared face flux differs from the selected streamfunction")
    require(np.max(np.abs(signed_net_flux(flux))) <= 1e-14 and
            np.max(np.abs(flux[2].sum(axis=(1, 2)) - FLOW)) <= 1e-14,
            "initial streamfunction violates the full-grid flux contract")

    averaged_flux = np.stack([0.5 * (adjacent(f, d, False) + adjacent(f, d, True))
                              for d, f in enumerate(flux)], axis=-1)
    metric = np.stack([0.5 * (adjacent(a, d, False) + adjacent(a, d, True))
                       for d, a in enumerate(areas)], axis=-2)
    velocity = np.linalg.solve(metric, averaged_flux[..., None])[..., 0]

    # Integrate div(x) = 3 with the grid's fixed diagonal on each face.
    # The unbuffered grid has warped quadrilaterals near the endpoints.
    surface_integral = []
    for d in range(3):
        axes = (2 - d, 2 - (d + 2) % 3, 2 - (d + 1) % 3)
        points = nodes.transpose(*axes, 3)
        p0, p1 = points[:, :-1, :-1], points[:, :-1, 1:]
        p2, p3 = points[:, 1:, 1:], points[:, 1:, :-1]
        a0 = 0.5 * np.cross(p1 - p0, p2 - p0)
        a1 = 0.5 * np.cross(p2 - p0, p3 - p0)
        moment = np.sum(((p0 + p1 + p2) * a0 + (p0 + p2 + p3) * a1) / 3, axis=-1)
        surface_integral.append(moment.transpose(np.argsort(axes)))
    volume = signed_net_flux(surface_integral) / 3
    require(np.isfinite(volume).all() and volume.min() > 0, "invalid full-grid cell volume")
    return nodes, areas, flux, velocity, volume


def seed_native(run, grid, flux, velocity, advances, impose_flow, pressure_absolute_target,
                pressure_relative_target, physical_inlet_restart, *, dt=DT):
    run.mkdir()
    shutil.copyfile(grid, run / "grid.dat")
    padded = tuple(n + 2 for n in velocity.shape[:3])
    native_velocity = np.zeros((*padded, 3))
    native_velocity[PHYSICAL] = velocity
    if physical_inlet_restart:
        # The old momentum RHS reads the saved primitive ghost before the
        # native inlet routine reapplies its reflection.
        native_velocity[0, 1:-1, 1:-1] = np.array([0., 0., 2.]) - velocity[0]
    native_flux = np.zeros_like(native_velocity)
    for d, f in enumerate(flux):
        indices = [slice(1, -1)] * 3
        indices[2 - d] = slice(0, -1)
        native_flux[(*indices, d)] = f
    for field, values in (("ufield", native_velocity), ("vfield", native_flux),
                          ("pfield", np.zeros(padded)), ("nvfield", np.zeros(padded))):
        write_native(run / f"{field}000000_0.dat", values)
    (run / "bcs.dat").write_text("7 7 1 1 5 4\n")
    (run / "control.dat").write_text(
        f"""-i_periodic 1
-inlet 0
-rstart 0
-totalsteps {advances-1}
-ren {1/VISCOSITY:.17g}
-dt {dt:.17g}
-imp_tol 1e-11
-replay_snes_step_tolerance 1e-13
-amg_coarsentype 10
-replay_amg_fixed_cycle true
-replay_zero_pressure_guess true
-replay_pressure_retries 14
-poisson_it 300
-poisson_tol {pressure_relative_target}
-replay_pressure_absolute_tolerance {pressure_absolute_target}
-second_order 1
-imm 0
-les 0
-hdf5 0
-write_hdf5 0
-read_hdf5 0
-tio 1
""" + (f"-flux {FLOW:.17g}\n" if impose_flow else ""))


def run_logged(command, directory, log_name, timeout):
    with (directory / log_name).open("w") as log:
        try:
            result = subprocess.run(command, cwd=directory, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"returncode": None, "timed_out": True, "command": command}
    return {"returncode": result.returncode, "timed_out": False, "command": command}


def native_printed_time_matches(printed, ti, dt):
    """The original Time line prints fixed-point seconds with six decimals."""
    try:
        logged = Decimal(printed)
    except InvalidOperation:
        return False
    return logged.is_finite() and abs(logged - ti * Decimal(str(dt))) <= Decimal("5e-7")


def native_observations(log, advances, problems, direct=False, *, dt=DT):
    content = log.read_text()
    areas = re.findall(r"Inlet Area:(\S+), \(Fluid\) Inlet Flux: (\S+)", content)
    times = re.findall(r"^Time: (\d+)\s+(\S+)", content, re.MULTILINE)
    snes = re.findall(r"^REPLAY_SNES (.*)$", content, re.MULTILINE)
    solver = "REPLAY_NATIVE_DIRECT" if direct else "REPLAY_HYPRE"
    pressure = re.findall(rf"^{solver} (.*)$", content, re.MULTILINE)
    divs = re.findall(r"^Maxdiv (\d+) \d+ (\S+)", content, re.MULTILINE)
    if len(areas) != 1 or {len(times), len(snes), len(pressure), len(divs)} != {advances}:
        problems.append("native solver log is incomplete")

    def fields(line):
        values = {key: float(value) for key, value in (item.split("=") for item in line.split())}
        require(np.isfinite(list(values.values())).all(), "nonfinite native solver observation")
        return values

    observations = []
    for n, ((ti, time), momentum, solve, (div_ti, divergence)) in enumerate(
            zip(times, snes, pressure, divs)):
        require(int(ti) == int(div_ti) == n and native_printed_time_matches(time, n, dt),
                "native solver step or time is misaligned")
        observations.append({"advance": n + 1, "snes": fields(momentum),
                             "direct" if direct else "hypre": fields(solve),
                             "maxdiv": float(divergence)})
    area, requested_flux = map(float, areas[0]) if len(areas) == 1 else (None, None)
    return {"cell_metric_inlet_area": area, "flux_control": requested_flux,
            "advances": observations}


def verify_conservation(label, step, data):
    problems = []
    for key, limit in (("throughflow_spread", 1e-8), ("divergence_linf", 1e-9),
                       ("wall_flux_linf", 1e-12), ("wall_velocity_trace_linf", 1e-12)):
        if not 0 <= data[key] <= limit:
            problems.append(f"{label} advance {step}: {key} exceeds {limit:g}")
    for key in ("inlet_volume_flux", "outlet_volume_flux"):
        if not abs(data[key] - FLOW) <= 1e-8:
            problems.append(f"{label} advance {step}: {key} differs from Q={FLOW:g}")
    return problems


def verify_direct_solver(row):
    step = row["advance"]
    momentum, pressure = row["snes"], row["direct"]
    problems = []
    if not (momentum["code"] == 0 and momentum["reason"] > 0 and
            0 < momentum["iterations"] < 50 and 0 <= momentum["residual"] <= SNES_ABSOLUTE_LIMIT):
        problems.append(f"native advance {step}: PETSc SNES failed")
    limit = max(PRESSURE_ABSOLUTE_LIMIT, PRESSURE_LIMIT * pressure["rhs_norm"])
    if not (pressure["code"] == 0 and 0 <= pressure["true_residual"] <= limit and
            pressure["residual_limit"] == limit and abs(pressure["pressure_mean"]) <= 1e-12):
        problems.append(f"native advance {step}: direct solve failed the original residual check")
    if not 0 <= row["maxdiv"] <= 1e-9:
        problems.append(f"native advance {step}: reported projection divergence exceeds 1e-9")
    return problems


def run(args):
    require(args.native_physical_inlet_restart == (not args.zero_padded_restart),
            "--no-zero-padded-restart and --native-physical-inlet-restart must be paired")
    nodes, areas, initial_flux, velocity, volume = read_inputs(
        args.grid, args.inputs, args.outlet_compatible)
    source_hashes = provenance(args.native, corrected=True)
    marker = args.native.parent / "diagnostic.json"
    patch = (args.native.parent / "compat.patch").read_text()
    require(args.diagnostic == ("projected-inlet/BcsUtility.C" in patch),
            "select --diagnostic exactly for a staged projected-inlet executable")
    diagnostic = json.loads(marker.read_text()) if args.diagnostic else None
    if diagnostic:
        require(diagnostic["projected_inlet_flux"] and
                diagnostic["pressure_solver"] in ("native_hypre_gmres", "eigen_bordered_sparse_lu"),
                "unexpected staged native diagnostic variant")
    direct = bool(diagnostic and diagnostic["pressure_solver"] == "eigen_bordered_sparse_lu")
    cartesian_inlet = bool(diagnostic and diagnostic["cartesian_inlet_velocity"])
    require(not args.native_physical_inlet_restart or cartesian_inlet,
            "physical native inlet restart requires the staged Cartesian inlet")
    matched = cartesian_inlet
    pressure_absolute_target, pressure_relative_target = PRESSURE_ABSOLUTE_LIMIT, PRESSURE_LIMIT
    if volume.shape[0] == 176 and not direct:
        # Keep the strict fine-mesh GMRES stopping targets on 177x81.
        pressure_absolute_target, pressure_relative_target = HYPRE_FINE_GRID_TARGETS
    elif diagnostic and diagnostic.get("amg_coarse_grid_relaxation"):
        # The smallest wall cells amplify an accepted integrated residual
        # when reconstructing pointwise divergence. Give GMRES more margin.
        pressure_absolute_target = HYPRE_COARSE_RELAXATION_ABSOLUTE_TARGET
    if args.native_pressure_absolute_target is not None:
        require(not direct and 0 < args.native_pressure_absolute_target <= pressure_absolute_target,
                "native absolute stopping target must tighten the HYPRE solver")
        pressure_absolute_target = args.native_pressure_absolute_target
    if args.native_pressure_relative_target is not None:
        require(not direct and 0 < args.native_pressure_relative_target <= pressure_relative_target,
                "native relative stopping target must tighten the HYPRE solver")
        pressure_relative_target = args.native_pressure_relative_target
    comparison_limits = {
        "pressure_relative_l2_after_gauge": PRESSURE_FIELD_ERROR_LIMIT,
        "pressure_drop_relative_error": PRESSURE_DROP_ERROR_LIMIT,
    }
    if matched:
        comparison_limits.update(velocity_relative_l2=1e-9, flux_relative_l2=1e-9,
                                 pressure_relative_l2_after_gauge=1e-6,
                                 pressure_drop_relative_error=1e-6)
    inlet_tolerance = 1e-12
    rhs_absolute_tolerance, rhs_relative_tolerance = 1e-9, 1e-6
    args.work.mkdir(parents=True, exist_ok=False)
    for name in ("grid.dat", "initial_faces.dat"):
        shutil.copyfile(args.inputs / name, args.work / name)
    shape = volume.shape[::-1]
    centers = sum(nodes[k:k+shape[2], j:j+shape[1], i:i+shape[0]]
                  for k in (0, 1) for j in (0, 1) for i in (0, 1)) / 8
    # The lower-wall crest is one logical K plane, with a distinct
    # streamwise coordinate at each span node. Sample its upstream cell.
    lower_wall = nodes[:, 0]
    crest_by_span = np.argmax(lower_wall[..., 1], axis=0)
    crest_plane = int(crest_by_span[0])
    require(0 < crest_plane < shape[2] and np.all(crest_by_span == crest_plane),
            "lower-wall crest must share an interior node plane")
    crest = lower_wall[crest_plane]
    station = crest_plane - 1
    section_area = np.linalg.norm(areas[2][[0, -1]], axis=-1)

    def summarize(state):
        return metrics(state, volume, section_area, centers, station, velocity)

    report = {
        "shape": shape, "dt": DT, "viscosity": VISCOSITY, "advances": args.advances,
        "initialization": "type4-compatible" if args.outlet_compatible else "streamfunction",
        "nasa_source_sha256": sha256(args.grid),
        "inputs_sha256": {name: sha256(args.work / name)
                          for name in ("grid.dat", "initial_faces.dat")},
        "native_source_sha256": source_hashes,
        "native_compat_patch_sha256": sha256(args.native.parent / "compat.patch"),
        "native_executable_sha256": sha256(args.native),
        "amrex_executable_sha256": sha256(args.amrex),
        "native_diagnostic_metadata": diagnostic,
        "inlet_restart": {
            "native": "reflected_cartesian" if args.native_physical_inlet_restart else "zero_padded",
            "amrex": "zero_padded" if args.zero_padded_restart else "reflected_cartesian",
        },
        "native_pressure_tolerances": {
            "absolute_stopping_target": pressure_absolute_target,
            "relative_stopping_target": pressure_relative_target,
            "absolute_residual_limit": PRESSURE_ABSOLUTE_LIMIT,
            "relative_residual_limit": PRESSURE_LIMIT,
        },
        "matched_diagnostic": matched,
        "geometric_inlet_area": float(section_area[0].sum()),
        "bump_crest": {
            "node_plane_k": crest_plane,
            "span_coordinates": crest[:, 0].tolist(),
            "stream_coordinates": crest[:, 2].tolist(),
        },
        "profile_cell_plane_k": station,
        "comparison_limits": comparison_limits,
        "inlet_flux_tolerance": inlet_tolerance,
        "projection_rhs_l2_norm_tolerances": {
            "absolute": rhs_absolute_tolerance, "relative": rhs_relative_tolerance,
        } if matched else None,
    }
    states = {}
    reference = "native_diagnostic" if diagnostic else "native_flux5"
    cases = (("native_diagnostic", args.advances, False),) if diagnostic else (
        ("native_default", 2, False), ("native_flux5", args.advances, True))
    for name, advances, impose_flow in cases:
        directory = args.work / name
        seed_native(directory, args.work / "grid.dat", initial_flux, velocity, advances,
                    impose_flow, pressure_absolute_target, pressure_relative_target,
                    args.native_physical_inlet_restart)
        outcome = run_logged([str(args.native)], directory, "original.log", args.timeout)
        problems = []
        if outcome["returncode"] != 0:
            problems.append("native executable failed or timed out")
        outcome.update(native_observations(directory / "original.log", advances, problems, direct))
        verify_solver = verify_direct_solver if direct else verify_native_solver
        for row in outcome["advances"]:
            problems.extend(verify_solver(row))
        snapshots = {}
        for step in range(2, advances + 1):
            if not (directory / f"vfield{step-1:06d}_0.dat").exists():
                problems.append(f"missing native advance {step}")
                continue
            state = read_native_state(directory, shape, step)
            snapshots[step] = summarize(state)
            snapshots[step]["inlet_face_flux_error_linf"] = float(
                np.max(np.abs(state[2][2][0] - initial_flux[2][0])))
            problems.extend(verify_conservation(name, step, snapshots[step]))
            if name == reference:
                states[step] = state
        outcome.update(snapshots=snapshots, problems=problems)
        report[name] = outcome

    raw = args.work / "amrex.json"
    command = [str(args.amrex), f"grid={args.work / 'grid.dat'}",
               f"initial_faces={args.work / 'initial_faces.dat'}", f"report={raw}",
               f"dt={DT}", f"viscosity={VISCOSITY}", f"steps={args.advances}",
               "vwis_stencil=1", "vwis_incremental=1",
               f"vwis_zero_padded_restart={int(args.zero_padded_restart)}"]
    outcome = run_logged(command, args.work, "amrex.log", args.timeout)
    report["amrex"] = outcome
    problems = list(report[reference]["problems"])
    report["comparisons"] = comparisons = []
    if outcome["returncode"] != 0:
        problems.append("AMReX executable failed or timed out; see amrex.log")
    else:
        amrex = json.loads(raw.read_text())
        require_cn_report(amrex)
        require(amrex["shape"] == list(shape) and amrex["dt"] == DT and
                amrex["viscosity"] == VISCOSITY and amrex["discretization"] == "vwis" and
                amrex["vwis_incremental"] and amrex["vwis_zero_padded_restart"] == args.zero_padded_restart
                and len(amrex["series"]) == args.advances, "unexpected AMReX replay metadata")
        np.testing.assert_allclose(np.asarray(amrex["volume"]).reshape(volume.shape),
                                   volume, atol=2e-14, rtol=2e-12)
        faces = [f.shape for f in initial_flux]
        native_steps = {row["advance"]: row for row in report[reference]["advances"]}
        projection_rhs = report["projection_rhs"] = []
        for step, row in enumerate(amrex["series"], start=1):
            require(row["step"] == step and abs(row["velocity_time"] - step * DT) < 1e-14 and
                    abs(row["pressure_time"] - (step - .5) * DT) < 1e-14,
                    "AMReX output step, velocity time, or midpoint pressure time is misaligned")
            candidate = read_amrex_state(row, shape, faces)
            candidate_metrics = summarize(candidate)
            candidate_metrics["reported_inlet_volume_flux"] = row["inlet_flux"]
            candidate_metrics["inlet_face_flux_error_linf"] = float(
                np.max(np.abs(candidate[2][2][0] - initial_flux[2][0])))
            if (not abs(row["inlet_flux"] - candidate_metrics["inlet_volume_flux"]) <= inlet_tolerance
                    or candidate_metrics["inlet_face_flux_error_linf"] > inlet_tolerance):
                problems.append(f"advance {step}: AMReX recorded or prescribed inlet flux mismatch")
            problems.extend(verify_conservation("AMReX", step, candidate_metrics))
            if step in native_steps:
                predictor = [np.asarray(row[f"predictor_flux_{d}"]).reshape(f)
                             for d, f in zip("ijk", faces)]
                net = -signed_net_flux(predictor) / DT
                native_pressure = native_steps[step]["direct" if direct else "hypre"]
                candidate_norm = float(np.linalg.norm(net - net.mean()))
                rhs_norm_error = abs(candidate_norm - native_pressure["rhs_norm"])
                projection_rhs.append({"advance": step, "amrex_centered_rhs_l2": candidate_norm,
                                       "native_assembled_rhs_l2": native_pressure["rhs_norm"],
                                       "native_assembled_rhs_sum": native_pressure["rhs_sum"],
                                       "absolute_l2_norm_error": rhs_norm_error})
                rhs_limit = max(rhs_absolute_tolerance,
                                rhs_relative_tolerance * native_pressure["rhs_norm"])
                if matched and not rhs_norm_error <= rhs_limit:
                    problems.append(f"advance {step}: projection right-hand side L2 norms disagree")
            if step not in states:
                continue
            native_metrics = report[reference]["snapshots"][step]
            delta = comparison(candidate, states[step], volume, station)
            drop = native_metrics["inlet_minus_outlet_pressure"]
            drop_error = candidate_metrics["inlet_minus_outlet_pressure"] - drop
            delta["pressure_drop_absolute_error"] = abs(drop_error)
            delta["pressure_drop_relative_error"] = abs(drop_error / drop) if drop else None
            delta["inlet_face_flux_linf"] = float(
                np.max(np.abs(candidate[2][2][0] - states[step][2][2][0])))
            if diagnostic and delta["inlet_face_flux_linf"] > inlet_tolerance:
                problems.append(f"advance {step}: staged diagnostic inlet face flux mismatch")
            for metric, limit in comparison_limits.items():
                if delta[metric] is None or not delta[metric] <= limit:
                    problems.append(f"advance {step}: {metric} exceeds {limit:g}")
            comparisons.append({"advance": step, "velocity_time": row["velocity_time"],
                                "amrex_pressure_time": row["pressure_time"],
                                "amrex": candidate_metrics, "difference": delta})
        if [row["advance"] for row in comparisons] != list(range(2, args.advances + 1)):
            problems.append("candidate and native snapshots must cover every advance from 2 onward")
    report["problems"] = problems
    report["passed"] = not problems
    path = args.work / "audit.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{path} has {len(comparisons)} compared advances and {len(problems)} failures")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("grid", "inputs", "native", "amrex", "work"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--advances", type=int, default=21)
    parser.add_argument("--timeout", type=int, default=120, help="time limit in seconds per run")
    parser.add_argument("--outlet-compatible", action="store_true",
                        help="require matching last two K-face profiles at initialization")
    parser.add_argument("--diagnostic", action="store_true",
                        help="compare a separately staged projected-inlet native executable")
    parser.add_argument("--zero-padded-restart", action=argparse.BooleanOptionalAction, default=True,
                        help="start AMReX with the native replay's zero-padded inlet ghosts")
    parser.add_argument("--native-physical-inlet-restart", action="store_true",
                        help="seed the native inlet ghost by reflecting about Cartesian (0, 0, 1)")
    parser.add_argument("--native-pressure-absolute-target", type=float,
                        help="tighten the native HYPRE absolute stopping target")
    parser.add_argument("--native-pressure-relative-target", type=float,
                        help="tighten the native HYPRE relative stopping target")
    args = parser.parse_args()
    for name in ("grid", "inputs", "native", "amrex", "work"):
        setattr(args, name, getattr(args, name).resolve())
    if args.advances < 2 or args.timeout < 1:
        parser.error("need at least two advances and a positive timeout")
    raise SystemExit(run(args))
