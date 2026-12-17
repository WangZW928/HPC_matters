#!/usr/bin/env python3
"""Audit a complete, uninterrupted NASA bump channel compact time series."""

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

from vwis_time_restart_audit import check_pressure_compensation

# The P0 readers and geometry checks remain shared and keep their own CN guard.
sys.path.insert(0, str(Path(__file__).resolve().parent / "legacy_replay"))
from audit import require
from bump_channel import signed_net_flux
from bump_channel_full_audit import (
    discrete_work_sample, independent_pressure_work, kinematic_increment, snapshot_physics,
    vwis_pressure_coefficients,
)
from bump_channel_full_state import (
    FULL_NASA, Geometry, INFLOW, KINEMATIC_ROUNDOFF, LIMITS, PRESSURE_PRECONDITIONERS,
    VISCOSITY, checksum, full_initial_fields, linf, load_inputs, read_full_grid,
    read_snapshot, recover_velocity, staged_flux, write_json,
)


SOLVERS = {
    "vwis_cn": ("picard", "newton_gmres"),
    "vwis_bdf2": ("picard", "newton_gmres"),
    "coupled_cn": ("picard", "anderson"),
}
SOLVER_TOLERANCES = ("relative_tolerance", "absolute_tolerance", "divergence_tolerance",
                     "pressure_relative_tolerance", "pressure_absolute_tolerance")
COUNTS = ("iterations", "pressure_iterations", "pressure_solves",
          "pressure_preconditioner_builds", "pressure_preconditioner_reuses")
SOLVER_METRICS = ("pressure_residual_l2", "initial_residual_l2", "final_residual_l2",
                  "cfl_dt", "min_spacing", "linear_iterations", "nonlinear_evaluations", "rejected_steps")


LES_MODELS = ("none", "smagorinsky", "dynamic")
LES_TIME_TREATMENTS = ("frozen", "implicit")
LES_WALL_TREATMENTS = ("none", "mixing_length")
LES_STATISTICS = ("time", "cs2_min", "cs2_max", "eddy_viscosity_min", "eddy_viscosity_max",
                  "modeled_dissipation", "discrete_work", "boundary_work", "outlet_work",
                  "interior_work", "work_residual")
LES_WORK_RTOL = 2e-11


def require_no_les(record, label):
    require("les" not in record, f"{label}: unexpected LES data")


def add_les_treatment_arguments(parser):
    parser.add_argument("--les-time", choices=LES_TIME_TREATMENTS, help="LES time treatment (default: frozen)")
    parser.add_argument("--les-wall", choices=LES_WALL_TREATMENTS, help="LES wall treatment (default: none)")


def requested_les_treatments(args):
    return {"time": getattr(args, "les_time", None), "wall": getattr(args, "les_wall", None)}


def les_treatment_metadata(model, *, time=None, wall=None):
    require(model != "none" or (time is None and wall is None),
            "--les-time and --les-wall require an enabled --les-model")
    time = "frozen" if time is None else time
    wall = "none" if wall is None else wall
    require(time in LES_TIME_TREATMENTS and wall in LES_WALL_TREATMENTS, "invalid LES treatment selection")
    return {"time_treatment": time, "wall_treatment": wall} if (time, wall) != ("frozen", "none") else {}


def les_runtime_controls(configuration, prefix=""):
    names = {"time_treatment": "time", "wall_treatment": "wall"}
    return [f"{prefix}les_{names.get(key, key)}={value}" for key, value in configuration.items()]


def les_configuration(report, model, *, time=None, wall=None):
    treatments = les_treatment_metadata(model, time=time, wall=wall)
    if model == "none":
        require_no_les(report, "report")
        return None
    les = report.get("les")
    require(isinstance(les, dict) and les.get("model") == model, f"report: expected LES model {model}")
    require(set(les) == {"model", "filter", "average", "cs2", "max_cs2", "epsilon"} | treatments.keys() and
            all(les[key] == value for key, value in treatments.items()),
            "invalid LES configuration with missing, unexpected or mismatched metadata")
    require(les["filter"] in ("full", "ik") and les["average"] in ("local", "i", "j", "k", "ik") and
            all(type(les[key]) in (int, float) and math.isfinite(les[key])
                for key in ("cs2", "max_cs2", "epsilon")) and
            les["cs2"] >= 0 and les["max_cs2"] >= 0 and les["epsilon"] > 0, "invalid LES configuration")
    require(les["cs2"] == .01 if model == "dynamic" else
            (les["filter"], les["average"], les["max_cs2"], les["epsilon"]) == ("full", "local", .5, 1e-7),
            "LES options are incompatible with the selected model")
    return les


def check_les_step(row, configuration, old_time):
    label = f"step {row['step']}"
    if configuration is None or old_time is None:
        require_no_les(row, label)
        return None
    les = row.get("les")
    require(isinstance(les, dict) and set(les) == set(LES_STATISTICS) and
            all(type(les[key]) in (int, float) and math.isfinite(les[key]) for key in LES_STATISTICS),
            f"{label}: missing, unexpected or nonfinite compact LES statistics")
    require(les["time"] == old_time, f"{label}: LES time differs from the incoming velocity endpoint")
    require(0 <= les["cs2_min"] <= les["cs2_max"] and
            0 <= les["eddy_viscosity_min"] <= les["eddy_viscosity_max"] and
            les["modeled_dissipation"] >= 0, f"{label}: invalid LES extrema or modeled dissipation")
    if configuration["model"] == "smagorinsky":
        require(les["cs2_min"] == les["cs2_max"] == configuration["cs2"],
                f"{label}: constant Smagorinsky coefficient changed")
    else:
        require(les["cs2_max"] <= configuration["max_cs2"], f"{label}: dynamic coefficient exceeds its bound")
    if les["cs2_max"] == 0:
        require(les["eddy_viscosity_max"] == les["modeled_dissipation"] == 0,
                f"{label}: zero LES coefficient produced eddy viscosity or dissipation")
    work = [les[key] for key in ("discrete_work", "boundary_work", "interior_work")]
    closure = work[0] - (work[1] + work[2])
    tolerance = LES_WORK_RTOL * max(1e-14, *map(abs, work))
    require(max(abs(closure), abs(les["work_residual"])) <= tolerance and
            abs(les["work_residual"] - closure) <= tolerance,
            f"{label}: SGS interior and boundary work do not close")
    return les


def vwis_reconstruction_geometry(geometry):
    """Recompute the four-point VWiS vectors in their original floating-point order."""
    areas, differences = [], []
    for d, reference in enumerate(geometry.areas):
        axes = (2-d, 2-(d+2)%3, 2-(d+1)%3, 3)
        points = geometry.nodes.transpose(axes)
        p0, p1, p2, p3 = (points[:, :-1, :-1], points[:, :-1, 1:],
                         points[:, 1:, 1:], points[:, 1:, :-1])
        a = .5 * ((p2 + p1) - p3 - p0)
        b = .5 * ((p3 + p2) - p0 - p1) if d == 0 else .5 * ((p2 + p3) - p1 - p0)
        area = np.cross(a, b).transpose(np.argsort(axes))
        reference_norm = np.linalg.norm(reference, axis=-1)
        require(np.isfinite(area).all() and np.all(reference_norm > 0),
                "invalid VWiS reconstruction face vector")
        error = np.linalg.norm(area - reference, axis=-1)
        relative = linf(error / reference_norm)
        require(relative <= 1e-9, "VWiS reconstruction area disagrees with the conservative face geometry")
        areas.append(area)
        differences.append({"max_absolute_difference": linf(error), "max_relative_difference": relative})
    return replace(geometry, areas=areas), dict(zip("ijk", differences))


def read_les_seed(path, geometry):
    payload = path.read_bytes()
    values = np.asarray(payload.split(), dtype=float)
    shapes = [area.shape[:3] for area in geometry.areas]
    sizes = [math.prod(shape) for shape in shapes]
    require(values.size == sum(sizes) and np.isfinite(values).all(), "invalid LES seed face data")
    fields = [field.reshape(shape) for field, shape in zip(np.split(values, np.cumsum(sizes)[:-1]), shapes)]
    return fields, hashlib.sha256(payload).hexdigest()


def validate_les_seed(flux, base_flux, geometry):
    require(np.array_equal(flux[0][..., 0], flux[0][..., -1]), "LES seed periodic face copies differ")
    require(np.array_equal(flux[1][:, [0, -1]], base_flux[1][:, [0, -1]]) and
            np.array_equal(flux[2][[0, -1]], base_flux[2][[0, -1]]),
            "LES seed changed a physical boundary face flux")
    section_error = linf(flux[2].sum(axis=(1, 2)) - INFLOW)
    net = signed_net_flux(flux)
    divergence = linf(net / geometry.volume)
    require(section_error <= 1e-13 and linf(net) < 1e-13 and divergence < LIMITS["divergence"],
            "LES seed does not preserve section flux and cell continuity")
    velocity = recover_velocity(flux, geometry.areas)
    span_variation = np.ptp(velocity, axis=2).max(axis=(0, 1))
    require(np.all(span_variation > 1e-3), "LES seed lacks three-dimensional velocity variation")
    return {"section_flux_linf_error": section_error, "divergence_linf": divergence,
            "span_velocity_variation": span_variation.tolist()}


def audit_geometry(directory):
    inputs = load_inputs(directory)
    source = Path(inputs["nasa_grid"])
    require(checksum(source) == inputs["nasa_grid_sha256"], "NASA grid changed after preparation")
    nodes = read_full_grid(source)
    require(inputs.get("mesh_scope", FULL_NASA) == FULL_NASA and
            inputs.get("source_node_stride", [1, 1, 1]) == [1, 1, 1] and
            inputs["nasa_nodes"] == [nodes.shape[2], nodes.shape[0], nodes.shape[1]] and
            inputs["solver_nodes_ijk"] == list(nodes.shape[:3][::-1]) and
            inputs["solver_cells_ijk"] == [count-1 for count in nodes.shape[:3][::-1]],
            "input is not one of the complete NASA meshes")
    require(inputs["forcing"] == "none" and inputs["inlet_axial_velocity"] == 1 and
            inputs["inlet_volume_flux"] == INFLOW, "wrong prepared NASA physical controls")
    return inputs, Geometry.from_nodes(nodes)


def check_header(report, args, inputs, fingerprint):
    check_pressure_compensation(report, native=False)
    native = args.scheme != "coupled_cn"
    expected_format = "compact-v2" if args.scheme == "vwis_bdf2" else "compact-v1"
    expected_outlet = "type4" if native else "fixed-pressure"
    require(args.solver in SOLVERS[args.scheme], "solver and time scheme are incompatible")
    require(report["status"] == "COMPLETED" and
            all(type(report[key]) is int for key in ("initial_step", "steps", "stop_after")) and
            report["initial_step"] == 0 and report["steps"] == report["stop_after"] == args.steps and
            len(report["series"]) == args.steps+1, "expected a complete time series from step zero")
    require(report["report_format"] == expected_format and report["time_scheme"] == args.scheme and
            report["nonlinear_solver"] == args.solver, "unexpected report format, time scheme or nonlinear solver")
    require(inputs["outlet"] == expected_outlet and report["vwis_incremental"] is native and
            report["pressure_scheme"] == ("vwis_incremental" if native else "full_pressure") and
            report["discretization"] in (("vwis",) if native else ("vwis", "default")),
            "incompatible mesh outlet or pressure discretization")
    require(report["vwis_zero_padded_restart"] is False and
            report.get("vwis_zero_padded_outlet_corners", False) is args.expect_zero_outlet_corners and
            (native or not args.expect_zero_outlet_corners), "unexpected startup boundary treatment")
    require(report["shape"] == inputs["solver_cells_ijk"] and report["metric_fingerprint"] == fingerprint,
            "report grid does not match the complete NASA mesh")
    require(report["dt"] == args.dt and report["viscosity"] == VISCOSITY and
            (not native or report.get("st") == 1), "wrong physical or time step controls")
    ranks = report["nprocs"]
    require(type(ranks) is int and ranks > 0 and type(report["box_count"]) is int and report["box_count"] >= ranks
            and (args.ranks is None or ranks == args.ranks), "unexpected rank count or incomplete box coverage")
    require(report["backend"] in ("cpu", "cuda", "hip", "sycl") and
            (args.backend is None or report["backend"] == args.backend), "unexpected execution backend")

    options = report["solver_options"]
    limits = ["max_iterations", "pressure_max_iterations"]
    if args.solver == "newton_gmres":
        limits += ["krylov_restart", "max_linear_iterations"]
    if args.solver == "anderson":
        limits += ["anderson_depth"]
    require(all(math.isfinite(options[key]) and options[key] > 0 for key in SOLVER_TOLERANCES) and
            options["relative_tolerance"] < 1 and options["pressure_relative_tolerance"] < 1 and
            all(type(options[key]) is int and options[key] > 0 for key in limits), "invalid solver controls")
    require(options["pressure_preconditioner"] in PRESSURE_PRECONDITIONERS and
            report["pressure_preconditioner"] == options["pressure_preconditioner"],
            "invalid pressure preconditioner")
    work = report["audit_discrete_work"]
    configuration = les_configuration(report, getattr(args, "les_model", "none"), **requested_les_treatments(args))
    require(type(work) is bool and
            (not work or (configuration is None and args.scheme != "vwis_bdf2" and
                          report["discretization"] == "vwis")), "CN discrete work is incompatible with the report")
    return configuration


def check_clock(row, step, dt, scheme):
    bdf2 = scheme == "vwis_bdf2"
    endpoint = bdf2 and step > 1
    pressure_time = (step if endpoint else step-0.5)*dt
    require(type(row["step"]) is int and row["step"] == step and
            abs(row["velocity_time"] - step*dt) <= 1e-11*max(step*dt, dt) and
            (row["pressure_time"] is None if step == 0 else
             abs(row["pressure_time"] - pressure_time) <= 1e-11*max(pressure_time, dt)),
            f"step {step}: incorrect absolute velocity or pressure time")
    if step:
        actual = "vwis_cn" if bdf2 and not endpoint else scheme
        require(row["time_scheme"] == actual and row["time_coefficient"] == (1.5 if endpoint else 1) and
                row["advance_status"] == "Converged", f"step {step}: wrong active time method or solver status")
    else:
        require(row["velocity_time"] == 0 and "time_coefficient" not in row,
                "initial row carries an advance")


def check_solver(row, options, solver, native, builds_so_far):
    step = row["step"]
    check_pressure_compensation(row, native=native and step > 0,
                                absolute_tolerance=options["pressure_absolute_tolerance"])
    counts = [row[key] for key in COUNTS]
    iters, p_iters, solves, builds, reuses = counts
    require(all(type(x) is int and x >= 0 for x in counts) and builds+reuses <= solves and
            (not reuses or builds_so_far+builds > 0), f"step {step}: invalid pressure work ledger")
    require(row["pressure_status"] == ("converged" if step else None) and
            (solves == (1 if native else iters) and 0 < iters <= options["max_iterations"] and
             p_iters <= options["pressure_max_iterations"] if step else not any(counts)),
            f"step {step}: pressure or nonlinear solve did not meet its iteration contract")
    require(all(math.isfinite(row[key]) and row[key] >= 0 for key in
                ("pressure_preconditioner_setup_seconds", "step_seconds")), f"step {step}: invalid timing")
    if not step:
        return

    linear, evaluations, rejected = [row[key] for key in ("linear_iterations", "nonlinear_evaluations", "rejected_steps")]
    initial, final = row["initial_residual_l2"], row["final_residual_l2"]
    require(all(type(n) is int and n >= 0 for n in (linear, evaluations, rejected)) and
            all(math.isfinite(value) and value >= 0 for value in (initial, final)) and
            all(math.isfinite(row[key]) and row[key] > 0 for key in ("cfl_dt", "min_spacing")),
            f"step {step}: invalid nonlinear or CFL diagnostics")
    require(row["divergence"] <= options["divergence_tolerance"], f"step {step}: solver divergence tolerance")
    if native:
        require(row["momentum_defect"] == row["fixed_point_error"] and row["momentum_defect"] <= final,
                f"step {step}: native momentum residual norms disagree")
    else:
        require(row["fixed_point_error"] <= final, f"step {step}: coupled fixed-point residual norms disagree")
    if solver == "newton_gmres":
        require(final <= options["absolute_tolerance"] + options["relative_tolerance"]*initial,
                f"step {step}: true Newton residual exceeds its configured threshold")
        require(evaluations-rejected in (iters, iters+1) and
                evaluations-rejected-1 <= linear <= iters*options["max_linear_iterations"],
                f"step {step}: inconsistent Newton and GMRES work counts")
    else:
        require(linear == rejected == 0 and evaluations == iters,
                f"step {step}: inconsistent Picard or Anderson work counts")


def check_physics(row, section_count, native):
    step = row["step"]
    section = np.asarray(row["section_flux"])
    require(section.shape == (section_count,) and np.isfinite(section).all(), f"step {step}: invalid sections")
    limits = {key: row[key] for key in ("divergence", "momentum_defect", "fixed_point_error")}
    limits.update(section_flux=linf(section-INFLOW), boundary_flux=row["boundary_flux_error"],
                  wall_trace=row["wall_trace_linf"])
    for key, value in limits.items():
        require(0 <= value <= LIMITS[key], f"step {step}: {key}={value:.5g} exceeds {LIMITS[key]:.5g}")
    require(row["pressure_residual_l2"] >= 0 and math.isfinite(row["pressure_residual_l2"]) and
            math.isfinite(row["pressure_compatibility_defect"]) and 0 <= row["max_speed"] < math.inf,
            f"step {step}: invalid pressure or speed diagnostic")
    backflow = row["outlet_backflow_flux"]
    require(math.isfinite(backflow) and backflow <= 0 and (not native or -backflow <= LIMITS["section_flux"]) and
            abs(row["inlet_flux"]-section[0]) <= 1e-11 and abs(row["outlet_flux"]-section[-1]) <= 1e-11 and
            abs(row["mass_imbalance"]-(section[-1]-section[0])) <= 1e-11 and
            abs(row["max_section_flux_error"]-linf(section-section[0])) <= 1e-11,
            f"step {step}: inconsistent mass balance or outlet backflow")
    scalars = ("inlet_pressure", "outlet_pressure", "pressure_min", "pressure_max", "pressure_drop", "kinetic_energy")
    shapes = {"velocity_min": (3,), "velocity_max": (3,), "wall_area": (2,),
              "wall_viscous_force": (2, 3), "wall_shear_force": (2, 3)}
    require(all(math.isfinite(row[key]) for key in scalars) and
            all(np.shape(row[key]) == shape and np.isfinite(row[key]).all() for key, shape in shapes.items()),
            f"step {step}: invalid physical quantities")
    require(row["kinetic_energy"] > 0 and
            row["pressure_min"]-1e-11 <= min(row["inlet_pressure"], row["outlet_pressure"]) and
            max(row["inlet_pressure"], row["outlet_pressure"]) <= row["pressure_max"]+1e-11 and
            abs(row["pressure_drop"]-(row["inlet_pressure"]-row["outlet_pressure"])) <= 1e-11 and
            np.all(np.asarray(row["velocity_min"]) <= row["velocity_max"]) and min(row["wall_area"]) > 0,
            f"step {step}: inconsistent physical quantities")
    return limits


def check_snapshot(snapshot, row, geometry, outlet, recovery_geometry=None):
    step = row["step"]
    require_no_les(snapshot, f"snapshot {step}")
    check_pressure_compensation(snapshot, native=False)
    state = read_snapshot(snapshot, row, recovery_geometry or geometry)
    u, p, flux, _ = state
    physics = snapshot_physics(u, p, flux, geometry, outlet)
    ghosts = np.asarray(snapshot["wall_ghost_velocity"]).reshape(2, 3, u.shape[0], u.shape[2]).transpose(2, 0, 3, 1)
    require(np.isfinite(ghosts).all(), f"step {step}: invalid wall ghost velocity")
    trace = float(np.linalg.norm(0.5*(u[:, [0, -1]]+ghosts), axis=-1).max())
    require(physics["inlet_face_flux_linf_error"] <= LIMITS["inlet_face_flux"] and
            physics["divergence_linf"] <= LIMITS["divergence"] and
            physics["max_section_flux_error"] <= LIMITS["section_flux"] and
            max(physics["wall_flux_linf"], physics["periodic_seam_flux_linf"]) <= LIMITS["wall_flux"] and
            trace <= LIMITS["wall_trace"], f"step {step}: snapshot face continuity or wall boundary failed")
    same_keys = ("section_flux", "kinetic_energy", "inlet_pressure", "outlet_pressure", "pressure_drop",
                 "wall_area", "wall_viscous_force", "wall_shear_force")
    comparisons = [(physics[key], row[key]) for key in same_keys]
    comparisons += [(physics["outlet_backflow"], row["outlet_backflow_flux"]), (trace, row["wall_trace_linf"]),
                    (u.min(axis=(0, 1, 2)), row["velocity_min"]), (u.max(axis=(0, 1, 2)), row["velocity_max"]),
                    (np.linalg.norm(u, axis=-1).max(), row["max_speed"]),
                    (p.min(), row["pressure_min"]), (p.max(), row["pressure_max"])]
    require(all(np.allclose(a, b, rtol=1e-9, atol=1e-11) for a, b in comparisons),
            f"step {step}: snapshot disagrees with reported compact fields")
    return state, {key: physics[key] for key in ("wall_flux_linf", "periodic_seam_flux_linf",
                                               "inlet_face_flux_linf_error", "divergence_linf")}


def audit(args):
    inputs, geometry = audit_geometry(args.inputs)
    payload = args.report.read_bytes()
    report_sha256 = hashlib.sha256(payload).hexdigest()
    report = json.loads(payload)
    del payload
    configuration = check_header(report, args, inputs, geometry.fingerprint())
    native = args.scheme != "coupled_cn"
    volume = np.asarray(report["volume"]).reshape(geometry.volume.shape)
    require(np.isfinite(volume).all() and np.min(volume) > 0, "invalid reported cell volume")
    geom = geometry.diagnostics(volume)
    require(geom["reported_volume_max_relative_difference"] <= 1e-9, "reported cell volumes disagree with NASA grid")
    outlet = inputs["outlet"]
    seed_flux, seed_u = full_initial_fields(geometry.nodes, geometry.areas, outlet)
    require(all(np.array_equal(a, b) for a, b in zip(seed_flux, staged_flux(args.inputs, geometry.areas))),
            "staged flux does not match the independently regenerated seed")
    recovery_geometry, area_differences = geometry, None
    seed_sha = inputs["initial_faces_sha256"]
    seed_path = getattr(args, "les_seed", None)
    seed_checks = None
    require(seed_path is None or configuration is not None, "--les-seed requires an enabled LES model")
    if configuration is not None:
        if report["discretization"] == "vwis":
            recovery_geometry, area_differences = vwis_reconstruction_geometry(geometry)
        if seed_path is not None:
            explicit_seed, seed_sha = read_les_seed(seed_path, geometry)
            seed_checks = validate_les_seed(explicit_seed, seed_flux, recovery_geometry)
            seed_flux = explicit_seed
        seed_u = recover_velocity(seed_flux, recovery_geometry.areas)

    series = report["series"]
    interval = report["snapshot_interval"]
    require(type(interval) is int and interval > 0, "invalid snapshot interval")
    scheduled = {1, args.steps-1, args.steps, *range(interval, args.steps+1, interval)}
    steps = [snapshot["step"] for snapshot in report["snapshots"]]
    require(steps == sorted({0, *scheduled}) and all(type(step) is int for step in steps),
            "missing, duplicate or unexpected snapshots")
    snapshots = dict(zip(steps, report["snapshots"]))
    work_steps = scheduled if report["audit_discrete_work"] else set()
    weights = vwis_pressure_coefficients(geometry) if work_steps else None

    builds = reuses = solves = 0
    extra_maxima = ("max_speed", "mass_imbalance", "outlet_backflow_flux", "pressure_compatibility_defect")
    maxima = {key: 0.0 for key in (*LIMITS, *extra_maxima)}
    physics_max = {}
    previous = None
    previous_step = -1
    les_steps = []
    for step, row in enumerate(series):
        check_clock(row, step, args.dt, args.scheme)
        les = check_les_step(row, configuration, series[step-1]["velocity_time"] if step else None)
        if les is not None:
            les_steps.append(les)
        check_solver(row, report["solver_options"], args.solver, native, builds)
        errors = check_physics(row, geometry.nodes.shape[0], native)
        errors.update((key, abs(row[key])) for key in extra_maxima)
        for key, value in errors.items():
            maxima[key] = max(maxima[key], value)
        builds += row["pressure_preconditioner_builds"]
        reuses += row["pressure_preconditioner_reuses"]
        solves += row["pressure_solves"]
        work = discrete_work_sample(row, step in work_steps, outlet, volume.size)
        if step not in snapshots:
            continue
        state, measured = check_snapshot(snapshots[step], row, geometry, outlet, recovery_geometry)
        for key, value in measured.items():
            physics_max[key] = max(physics_max.get(key, 0.0), value)
        u, p, flux, _ = state
        if step == 0:
            require(linf(u-seed_u) < 1e-10 and linf(p) < 1e-12 and
                    max(linf(a-b) for a, b in zip(flux, seed_flux)) < 1e-13,
                    "published initial snapshot does not match the seed")
        if previous is not None:
            increment = kinematic_increment(previous, state, recovery_geometry)
            if work is not None and previous_step+1 == step:
                expected = increment["kinetic_energy"]["actual"]
                tolerance = 2*KINEMATIC_ROUNDOFF*max(1.0, row["kinetic_energy"], series[step-1]["kinetic_energy"])
                require(abs(work["kinetic_power"]*args.dt-expected) <= tolerance,
                        f"step {step}: discrete kinetic work disagrees with snapshots")
                # Compact snapshots retain the published pressure. Compare
                # its independent reconstructed work at the original bound,
                # including steps whose projection used a low component.
                pressure_power, scale = independent_pressure_work(previous[0], u, p, geometry, weights, outlet)
                require(abs(work["pressure_power"]-pressure_power) <= KINEMATIC_ROUNDOFF*max(1.0, scale),
                        f"step {step}: discrete pressure work disagrees with snapshots")
        previous_step, previous = step, state

    final = series[-1]
    require(report["accepted_time"] == final["velocity_time"] and
            report["accepted_pressure_time"] == final["pressure_time"], "final accepted clocks disagree")
    require(builds == 1 and reuses > 0, "expected one persistent pressure setup with reuse")
    change = linf(previous[0]-seed_u)
    require(change > 1e-10, "final velocity did not evolve from the seed")
    maxima.update(wall_flux=physics_max["wall_flux_linf"], inlet_face_flux=physics_max["inlet_face_flux_linf_error"])
    energy = [row["kinetic_energy"] for row in series]
    pressure_drop = [row["pressure_drop"] for row in series]
    stats = {}
    for key in (*SOLVER_METRICS, "iterations", "pressure_iterations"):
        values = [row[key] for row in series[1:]]
        stats[key] = {"min": min(values), "median": statistics.median(values), "max": max(values)}
    result = {
        "status": "PASS", "report": str(args.report), "report_sha256": report_sha256,
        "inputs": str(args.inputs), "grid_sha256": inputs["grid_sha256"],
        "initial_faces_sha256": seed_sha, "mesh_shape": report["shape"], "outlet": outlet,
        "backend": report["backend"], "nprocs": report["nprocs"], "time_scheme": args.scheme, "solver": args.solver,
        "solver_options": report["solver_options"], "zero_padded_outlet_corners": args.expect_zero_outlet_corners,
        "steps": args.steps, "dt": args.dt, "final_time": final["velocity_time"], "final_pressure_time": final["pressure_time"],
        "checked_snapshots": steps, "geometry": geom, "limits": LIMITS, "max_step_diagnostics": maxima,
        "snapshot_maxima": physics_max, "solver_extrema": stats,
        "pressure_work": {"solves": solves, "builds": builds, "reuses": reuses},
        "pressure_drop": {"initial": pressure_drop[0], "final": pressure_drop[-1],
                          "min": min(pressure_drop), "max": max(pressure_drop)},
        "kinetic_energy": {"initial": energy[0], "final": energy[-1], "min": min(energy), "max": max(energy),
                           "relative_drift": (energy[-1]-energy[0])/energy[0]},
        "final_velocity_change_linf": change,
    }
    compensated_steps = [row["step"] for row in series if row.get("pressure_compensated_increment")]
    if compensated_steps:
        result["pressure_compensated_steps"] = compensated_steps
    if configuration is not None:
        result["les"] = {
            "configuration": configuration,
            "seed": {"path": str(seed_path if seed_path is not None else args.inputs / "initial_faces.dat"),
                     "sha256": seed_sha, "prepared_faces_sha256": inputs["initial_faces_sha256"],
                     "three_dimensional_seed_checks": seed_checks},
            "step_extrema": {key: {"min": min(row[key] for row in les_steps),
                                   "max": max(row[key] for row in les_steps)}
                             for key in LES_STATISTICS},
            "reconstruction_area_differences": area_differences,
            "wall_viscous_force_scope": "molecular_stress_estimate",
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scheme", choices=SOLVERS, required=True)
    parser.add_argument("--solver", choices=("newton_gmres", "anderson", "picard"), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--dt", type=float, required=True)
    parser.add_argument("--ranks", type=int)
    parser.add_argument("--backend", choices=("cpu", "cuda"))
    parser.add_argument("--expect-zero-outlet-corners", action="store_true")
    parser.add_argument("--les-model", choices=LES_MODELS, default="none",
                        help="expected LES model in the report (default: none)")
    add_les_treatment_arguments(parser)
    parser.add_argument("--les-seed", type=Path,
                        help="explicit three-dimensional face flux file for an enabled LES run")
    args = parser.parse_args()
    if not (args.steps >= 2 and math.isfinite(args.dt) and args.dt > 0 and (args.ranks is None or args.ranks > 0)):
        parser.error("use at least two steps, a finite positive dt, and a positive rank count")
    try:
        les_treatment_metadata(args.les_model, **requested_les_treatments(args))
    except RuntimeError as failure:
        parser.error(str(failure))
    try:
        result = audit(args)
        write_json(args.output, result)
    except (RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"{args.scheme}/{args.solver} passed {args.steps} steps and {len(result['checked_snapshots'])} snapshots")


if __name__ == "__main__":
    main()
