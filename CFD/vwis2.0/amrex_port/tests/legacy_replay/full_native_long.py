#!/usr/bin/env python3
"""Prepare a physical-inlet native replay or audit it against a compact AMReX run."""

import argparse
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np

from audit import PRESSURE_LIMIT, require
from bump_channel import provenance, read_native_state, verify_native_solver
from bump_channel_full_audit import snapshot_physics
from bump_channel_full_compare import compare_fields
from bump_channel_full_state import linf, read_report, read_snapshot, write_json
from full_native import (
    DT, FLOW, HYPRE_COARSE_RELAXATION_ABSOLUTE_TARGET, VISCOSITY,
    native_observations, read_inputs, seed_native, sha256, verify_conservation,
)

SEED_FILES = ("grid.dat", "bcs.dat", "control.dat",
              *(f"{field}field000000_0.dat" for field in ("u", "v", "p", "nv")))
FIELD_LIMITS = {
    "velocity_relative_l2": 1e-9,
    "flux_relative_l2": 1e-9,
    "pressure_relative_l2_after_gauge": 1e-6,
    "pressure_drop_relative_error": 1e-6,
}


def seed(args, directory, flux, velocity):
    seed_native(directory, args.inputs / "grid.dat", flux, velocity, args.advances, False,
                args.native_pressure_absolute_target, args.native_pressure_relative_target, True)
    return seed_hashes(directory, args.native)


def seed_hashes(directory, executable):
    return {**{name: sha256(directory / name) for name in SEED_FILES},
            "native_executable_sha256": sha256(executable)}


def native_evidence(args, flux, velocity, problems):
    directory = args.run
    recorded = json.loads((directory / "seed_hashes.json").read_text())
    require(seed_hashes(directory, args.native) == recorded,
            "native seed, controls or executable differ from the saved digests")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        scratch = Path(temporary)
        require(seed(args, scratch / "expected", flux, velocity) == recorded,
                "native seed or controls differ from the independently regenerated physical run")
        # Parse and hash the same bytes even when inspecting an incomplete run.
        log_snapshot = scratch / "original.log"
        log_snapshot.write_bytes((directory / "original.log").read_bytes())
        observed = native_observations(log_snapshot, args.advances, problems)
        text = log_snapshot.read_text()
        log_digest = sha256(log_snapshot)

    # The native inlet prints its projected face-flux sum at six decimals.
    # The full-precision individual inlet face fluxes are checked in the fields.
    inflows = [float(q) for q in re.findall(r"^\.\.\.Fluxin0:\S+, Fluxin1:([^,]+), Area:", text, re.M)]
    require(observed["flux_control"] == -1 and
            math.isfinite(observed["cell_metric_inlet_area"]) and observed["cell_metric_inlet_area"] > 0,
            "expected the native physical inlet without a user-imposed -flux value")
    if len(inflows) < args.advances or any(abs(q-FLOW) > 5e-7 or not math.isfinite(q) for q in inflows):
        problems.append("native projected inlet trace is incomplete or differs from Q=5")
    if re.search(r"PETSC ERROR|MPI_ABORT", text, re.I):
        problems.append("native log contains an abort or PETSc error")
    for row in observed["advances"]:
        problems.extend(verify_native_solver(row))
        pressure = row["hypre"]
        limit = max(args.native_pressure_absolute_target,
                    args.native_pressure_relative_target * pressure["rhs_norm"])
        pressure["configured_true_residual_limit"] = limit
        if pressure["true_residual"] > limit:
            problems.append(f"native advance {row['advance']}: HYPRE true residual exceeds configured target")
    return {"seed_hashes": recorded, "log_sha256": log_digest,
            "projected_inlet_evaluations": len(inflows), **observed}


def compact_history(report, advances, geometry, problems):
    history = []
    require(len(report["series"]) == advances+1 and report["dt"] == DT,
            "AMReX advance count or time step differs from native control")
    require(report["solver_options"]["divergence_tolerance"] <= 1e-9,
            "AMReX convergence gate is looser than the comparison gate")
    for step, row in enumerate(report["series"]):
        pressure_time = None if step == 0 else (step-.5)*DT
        pressure_stamp_ok = row["pressure_time"] is None if step == 0 else (
            row["pressure_time"] is not None and abs(row["pressure_time"]-pressure_time) <= 1e-14)
        require(row["step"] == step and abs(row["velocity_time"]-step*DT) <= 1e-14 and
                pressure_stamp_ok, f"AMReX advance {step}: incorrect endpoint or midpoint time")
        section = np.asarray(row["section_flux"])
        require(section.shape == (geometry.nodes.shape[0],) and np.isfinite(section).all(),
                f"AMReX advance {step}: invalid K-plane fluxes")
        numbers = ("divergence", "boundary_flux_error", "wall_trace_linf", "pressure_residual_l2",
                   "momentum_defect", "fixed_point_error", "iterations", "pressure_iterations",
                   "step_seconds")
        require(all(math.isfinite(row[key]) and row[key] >= 0 for key in numbers) and
                math.isfinite(row["kinetic_energy"]) and row["kinetic_energy"] > 0 and
                math.isfinite(row["pressure_drop"]),
                f"AMReX advance {step}: invalid compact diagnostics")
        if step:
            if (row["pressure_status"] != "converged" or row["pressure_solves"] != 1 or
                    not 0 < row["iterations"] <= report["solver_options"]["max_iterations"] or
                    row["pressure_iterations"] > report["solver_options"]["pressure_max_iterations"]):
                problems.append(f"AMReX advance {step}: incomplete solver convergence")
        drift = linf(section-FLOW)
        if (drift > 1e-8 or np.ptp(section) > 1e-8 or max(abs(row["inlet_flux"]-section[0]),
                abs(row["outlet_flux"]-section[-1])) > 1e-11 or row["divergence"] > 1e-9 or
                max(row["boundary_flux_error"], row["wall_trace_linf"]) > 1e-12 or
                not -1e-8 <= row["outlet_backflow_flux"] <= 0):
            problems.append(f"AMReX advance {step}: flow balance or boundary check failed")
        history.append({**{key: row[key] for key in (
            "step", "velocity_time", "pressure_time", "inlet_flux", "outlet_flux", "kinetic_energy",
            "pressure_drop", "wall_shear_force", *numbers)}, "max_k_plane_flux_error": drift})
    return history


def field_physics(label, step, state, geometry, expected_inlet, problems):
    u, p, flux, trace = state
    require(all(np.isfinite(f).all() for f in (u, p, *flux)),
            f"{label} advance {step}: nonfinite saved field")
    data = snapshot_physics(u, p, flux, geometry, "type4")
    section = data["section_flux"]
    checks = {
        "inlet_volume_flux": section[0], "outlet_volume_flux": section[-1],
        "throughflow_spread": max(section)-min(section),
        "divergence_linf": data["divergence_linf"], "wall_flux_linf": data["wall_flux_linf"],
        "wall_velocity_trace_linf": trace,
    }
    problems.extend(verify_conservation(label, step, checks))
    inlet_error = linf(flux[2][0]-expected_inlet)
    if inlet_error > 1e-12 or data["periodic_seam_flux_linf"] > 1e-12:
        problems.append(f"{label} advance {step}: inlet face flux or periodic seam differs")
    return {**checks, "inlet_face_flux_error_linf": inlet_error, **{key: data[key] for key in (
        "pressure_drop", "kinetic_energy", "wall_shear_force", "wall_viscous_force")}}


def compare_snapshots(args, report, geometry, flux, velocity, native, problems):
    snapshots = {s["step"]: s for s in report["snapshots"]}
    interval = report["snapshot_interval"]
    require(type(interval) is int and interval > 0, "expected periodic AMReX snapshots")
    require(len(snapshots) == len(report["snapshots"]) and
            {0, 1, args.advances-1, args.advances, *range(0, args.advances+1, interval)} <= snapshots.keys()
            and all(type(step) is int and 0 <= step <= args.advances for step in snapshots),
            "incomplete, duplicate or out-of-range compact snapshots")
    shape = geometry.volume.shape[::-1]
    comparisons = []
    for step, snapshot in sorted(snapshots.items()):
        row = report["series"][step]
        u, p, faces, _ = read_snapshot(snapshot, row, geometry)
        ghosts = np.asarray(snapshot["wall_ghost_velocity"]).reshape(2, 3, shape[2], shape[0])
        trace = float(np.linalg.norm(.5*(u[:, [0, -1]]+ghosts.transpose(2, 0, 3, 1)), axis=-1).max())
        candidate = (u, p, faces, trace)
        amrex_physics = field_physics("AMReX", step, candidate, geometry, flux[2][0], problems)
        if step == 0:
            require(linf(u-velocity) <= 1e-10 and linf(p) <= 1e-12 and
                    max(linf(a-b) for a, b in zip(faces, flux)) <= 1e-13,
                    "AMReX initial snapshot differs from the common seed")
        if step < 2:
            continue
        if (step > len(native["advances"]) or
                not (args.run / f"nvfield{step-1:06d}_0.dat").is_file()):
            problems.append(f"missing complete native advance {step}")
            continue
        reference = read_native_state(args.run, shape, step)
        native_physics = field_physics("native", step, reference, geometry, flux[2][0], problems)
        errors = compare_fields(reference[:3], candidate[:3], geometry.volume)
        dp = native_physics["pressure_drop"]
        dp_error = abs(amrex_physics["pressure_drop"]-dp)
        delta = {
            "velocity_relative_l2": errors["velocity"]["relative_l2"],
            "flux_relative_l2": errors["integrated_face_flux"]["relative_l2"],
            "pressure_relative_l2_after_gauge": errors["pressure_after_gauge"]["relative_l2"],
            "pressure_drop_relative_error": dp_error/abs(dp) if dp else None,
            "pressure_drop_absolute_error": dp_error,
        }
        for key, limit in FIELD_LIMITS.items():
            if delta[key] is None or not 0 <= delta[key] <= limit:
                problems.append(f"advance {step}: {key}={delta[key]} exceeds {limit:g}")
        comparisons.append({
            "advance": step, "native_file_index": step-1,
            "velocity_time": row["velocity_time"], "pressure_time": row["pressure_time"],
            "native_velocity_time": step*DT, "native_pressure_time": (step-.5)*DT,
            "native": native_physics, "amrex": amrex_physics, "difference": delta,
        })
    return comparisons


def audit(args, nodes, flux, velocity, stage):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata, geometry, report, manifest = read_report(args.inputs, args.amrex_report)
    require(np.array_equal(geometry.nodes, nodes) and metadata["outlet"] == "type4" and
            metadata["inlet_axial_velocity"] == 1 and metadata["inlet_volume_flux"] == FLOW and
            metadata["forcing"] == "none" and report["viscosity"] == VISCOSITY and manifest is not None,
            "AMReX provenance differs from the common full-grid physical case")
    volume = np.asarray(report["volume"]).reshape(geometry.volume.shape)
    require(np.isfinite(volume).all() and np.all(volume > 0) and
            linf(volume/geometry.volume-1) <= 1e-9, "AMReX cell volumes disagree with the source mesh")
    problems = []
    native = native_evidence(args, flux, velocity, problems)
    amrex = compact_history(report, args.advances, geometry, problems)
    comparisons = compare_snapshots(args, report, geometry, flux, velocity, native, problems)
    maxima = {}
    for key in FIELD_LIMITS:
        rows = [row for row in comparisons if row["difference"][key] is not None]
        if rows:
            worst = max(rows, key=lambda row: row["difference"][key])
            maxima[key] = {"value": worst["difference"][key], "advance": worst["advance"]}
    for key, entries in {
        "native_divergence": ((r["advance"], r["maxdiv"]) for r in native["advances"]),
        "native_hypre_true_residual": ((r["advance"], r["hypre"]["true_residual"])
                                       for r in native["advances"]),
        "native_snes_residual": ((r["advance"], r["snes"]["residual"]) for r in native["advances"]),
        "amrex_divergence": ((r["step"], r["divergence"]) for r in amrex),
        "amrex_pressure_residual": ((r["step"], r["pressure_residual_l2"]) for r in amrex),
        "amrex_k_plane_flux_error": ((r["step"], r["max_k_plane_flux_error"]) for r in amrex),
    }.items():
        worst = max(entries, key=lambda point: point[1], default=None)
        if worst is not None:
            maxima[key] = {"value": worst[1], "advance": worst[0]}
    write_json(args.output, {
        "passed": not problems, "problems": problems, "shape": report["shape"], "dt": DT,
        "advances": args.advances, "native_staging": stage, "amrex_run": manifest,
        "amrex_report_sha256": sha256(args.amrex_report), "comparison_limits": FIELD_LIMITS,
        "native_pressure_targets": {"absolute": args.native_pressure_absolute_target,
                                    "relative": args.native_pressure_relative_target},
        "maxima": maxima, "native": native, "amrex": amrex, "comparisons": comparisons,
    })
    print(f"{args.output}: {len(native['advances'])} native advances, "
          f"{len(comparisons)} paired snapshots, {len(problems)} failures")
    return int(bool(problems))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "audit"))
    for name in ("grid", "inputs", "native", "run"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--advances", type=int, default=1001)
    parser.add_argument("--native-pressure-absolute-target", type=float, required=True)
    parser.add_argument("--native-pressure-relative-target", type=float, required=True)
    parser.add_argument("--amrex-report", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.advances < 3 or
            not 0 < args.native_pressure_absolute_target <= HYPRE_COARSE_RELAXATION_ABSOLUTE_TARGET or
            not 0 < args.native_pressure_relative_target <= PRESSURE_LIMIT):
        parser.error("need at least three advances and valid tightened HYPRE targets")
    if args.command == "audit" and (args.amrex_report is None or args.output is None):
        parser.error("audit requires --amrex-report and --output")

    args.native = args.native.resolve()
    marker = args.native.parent / "diagnostic.json"
    diagnostic = json.loads(marker.read_text())
    require(diagnostic["projected_inlet_flux"] and diagnostic["cartesian_inlet_velocity"] and
            diagnostic["pressure_solver"] == "native_hypre_gmres" and
            diagnostic["amg_coarse_grid_relaxation"] == "hybrid_symmetric_gauss_seidel",
            "expected the projected-inlet native HYPRE build with coarse relaxation")
    patch = args.native.parent / "compat.patch"
    patch_text = patch.read_text()
    require("projected-inlet/BcsUtility.C" in patch_text and
            "+    HYPRE_BoomerAMGSetCycleRelaxType(d_precon_p, 6, 3);" in patch_text,
            "missing native projected-inlet or coarse-grid relaxation patch")
    stage = {"source_hashes": provenance(args.native, corrected=True), "patch_sha256": sha256(patch),
             "diagnostic": diagnostic}
    nodes, _, flux, velocity, _ = read_inputs(args.grid, args.inputs, True)
    if args.command == "prepare":
        args.run.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.run / "seed_hashes.json", seed(args, args.run, flux, velocity))
        print(f"Run {args.native} in {args.run.resolve()} with stdout and stderr in original.log")
        return 0
    return audit(args, nodes, flux, velocity, stage)


if __name__ == "__main__":
    raise SystemExit(main())
