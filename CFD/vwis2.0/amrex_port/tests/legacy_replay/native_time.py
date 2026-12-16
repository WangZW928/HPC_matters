#!/usr/bin/env python3
"""Generate staged native CN/BDF2 evidence, audit AMReX, and align time-refinement samples."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import struct

import numpy as np

import native_les_fields as les_fields
import native_pressure_increment as pressure_increment

from audit import PHYSICAL, PRESSURE_LIMIT, require
from bump_channel import (
    DT as SMALL_DT, VISCOSITY as SMALL_VISCOSITY, PRESSURE_ABSOLUTE_LIMIT,
    adjacent, channel_subset, comparison, face_areas, initial_fields, metrics, provenance,
    read_amrex_state, read_grid, seed, signed_net_flux, verify_native_solver,
)
from bump_channel_full_state import PRESSURE_PRECONDITIONERS, Geometry, staged_flux, write_json
from bump_channel_full import read_full_grid
from bump_channel_pressure import geometry
from bump_channel_full_compare import compare_fields
from full_native import (
    DT, FLOW, HYPRE_COARSE_RELAXATION_ABSOLUTE_TARGET, HYPRE_FINE_GRID_TARGETS, VISCOSITY,
    native_observations, read_inputs, run_logged, sha256, seed_native, verify_conservation,
    verify_direct_solver,
)
from full_native_long import FIELD_LIMITS, SEED_FILES
from native_stage import (
    OLD_FACE_FIELDS, candidate_faces, candidate_field, compare_amrex, face_differences, linf, read_stage,
    require_flux_sum, stage_path,
)
from taylor_green import PETSC_VEC, read_native

SCHEMES = ("vwis_cn", "vwis_bdf2")
NATIVE_SOLVER = "petsc_snes_newtontr_mffd_ew3_gmres"
CANDIDATE_SOLVER = "newton_gmres"
CFL_DT_RELATIVE_LIMIT = 1e-9
TRACE = ("dp-old", "rhs-old", "flux-old", "predictor-snes", "snes-function",
         "predictor-clipped", "predictor-repaired", "phi", "flux-corrected", "pressure",
         "velocity-corrected")
BUFFERED_STAGE_LIMITS = {"phi_relative_l2_after_gauge": 2e-6, "predictor_flux_linf": 1e-10}
FULL_STAGE_LIMITS = {
    "predictor_flux_linf": 1e-10,
    "predictor_flux_relative_l2": FIELD_LIMITS["flux_relative_l2"],
    "old_momentum_rate_relative_l2": FIELD_LIMITS["flux_relative_l2"],
    "old_pressure_gradient_relative_l2": FIELD_LIMITS["pressure_relative_l2_after_gauge"],
}


def timing(scheme, step, dt):
    bdf2 = scheme == "vwis_bdf2" and step > 1
    return ("vwis_bdf2", 1.5, step * dt) if bdf2 else ("vwis_cn", 1.0, (step - .5) * dt)


def close(a, b):
    return math.isclose(a, b, rel_tol=32 * np.finfo(float).eps, abs_tol=0)


def parse_trace(log, marker):
    rows = re.findall(rf"^{marker} (.*)$", log, re.MULTILINE)
    return [{key: float(value) for key, value in (item.split("=") for item in row.split())}
            for row in rows]


def archived_state(directory, shape, step):
    ti = step - 1
    u = read_native(stage_path(directory, "velocity-corrected", ti), shape, 3)
    pressure = read_stage(directory, shape, ti, "pressure")
    flux = read_stage(directory, shape, ti, "flux-corrected")
    trace = .5 * (u[1:-1, [0, -1], 1:-1] + u[1:-1, [1, -2], 1:-1])
    return u[PHYSICAL], pressure, flux, float(np.linalg.norm(trace, axis=-1).max())


def geometry_and_seed(args):
    if args.inputs:
        nodes, areas, flux, velocity, _ = read_inputs(args.grid, args.inputs, True)
    else:
        nodes = channel_subset(read_grid(args.grid))
        areas = face_areas(nodes)
        flux, velocity = initial_fields(nodes, areas)
    volume, centers, station = geometry(nodes)
    section_areas = np.linalg.norm(areas[2][[0, -1]], axis=-1)
    return flux, velocity, volume, centers, station, section_areas


def validate_build(native, scheme, full, project_neumann_rhs):
    build = native.parent
    time = json.loads((build / "native_time.json").read_text())
    patch = (build / "compat.patch").read_text()
    bdf2 = scheme == "vwis_bdf2"
    require(time["time_scheme"] == scheme and time["nonlinear_solver"] == NATIVE_SOLVER and
            time["executable_sha256"] == sha256(native) and
            time["time_coefficient_source"] == ("diagnostic_switch" if bdf2 else "original") and
            ("bdf2-diagnostic/UData.h" in patch) == bdf2 and
            ("setReplayTimeCoeff(ti" in patch) == bdf2 and
            "REPLAY_TIME" in patch, "native executable does not match the staged time scheme")
    is_projected = "projected-inlet/BcsUtility.C" in patch
    require(is_projected == full, "use projected Cartesian inlet diagnostics only for the full grid")
    diagnostic = json.loads((build / "diagnostic.json").read_text()) if is_projected else None
    if full:
        require(diagnostic["projected_inlet_flux"] and diagnostic["cartesian_inlet_velocity"] and
                (diagnostic["pressure_solver"] == "eigen_bordered_sparse_lu" or
                 (diagnostic["pressure_solver"] == "native_hypre_gmres" and
                  diagnostic["amg_coarse_grid_relaxation"] == "hybrid_symmetric_gauss_seidel")),
                "full-grid tests require the same Cartesian inlet and pressure diagnostics as P0")
    projected_rhs = bool(diagnostic and diagnostic.get("neumann_rhs_projection"))
    require(projected_rhs == project_neumann_rhs == ("neumann-rhs-diagnostic/PoissonSolver.C" in patch),
            "select --project-neumann-rhs exactly for a staged projected Neumann RHS executable")
    if projected_rhs:
        require(full and diagnostic["pressure_solver"] == "native_hypre_gmres" and
                diagnostic["neumann_rhs_header_sha256"] == sha256(build / "native_neumann_rhs.H"),
                "projected Neumann RHS diagnostic header or pressure solver differs from build metadata")
    sources = provenance(native, corrected=True, allow_bdf2=True, allow_projected_rhs=projected_rhs)
    result = {"original_source_sha256": sources, "patch_sha256": sha256(build / "compat.patch"),
              "time": time, "full_grid": diagnostic}
    les_manifest = build / "native_les.json"
    if les_manifest.is_file():
        les = json.loads(les_manifest.read_text())
        require(isinstance(les, dict) and les.get("schema") == 1 and les.get("executable_sha256") == sha256(native) and
                les.get("patch_sha256") == result["patch_sha256"] and
                les.get("header_sha256") == sha256(build / "native_les.H") and "les-observed/LESModel.C" in patch,
                "LES executable, header or source patch differs from the trace manifest")
        result["les_trace"] = les
    return result


def verify_rhs_projection(directory, ti, count, observations, pressure, dt, coefficient):
    require(all(math.isfinite(x) for x in observations.values()) and
            observations["ti"] == ti and observations["count"] == count,
            f"native advance {ti + 1}: incomplete Neumann RHS projection trace")
    digests = {}
    vectors = []
    for kind in ("raw", "projected"):
        path = stage_path(directory, f"pressure-rhs-{kind}", ti)
        content = path.read_bytes()
        require(content[:8] == struct.pack(">ii", PETSC_VEC, count) and len(content) == 8 + 8 * count,
                f"{path}: invalid PETSc RHS vector layout")
        values = np.frombuffer(content[8:], dtype=">f8")
        require(np.isfinite(values).all(), f"{path}: nonfinite native RHS")
        vectors.append(values)
        digests[f"{kind}_sha256"] = sha256(path)
    raw, projected = vectors
    raw_extended = raw.astype(np.longdouble)
    projected_extended = projected.astype(np.longdouble)
    raw_sum = np.sum(raw_extended)
    projected_sum = np.sum(projected_extended)
    raw_l2 = float(np.sqrt(np.sum(raw_extended**2)))
    projected_l2 = float(np.sqrt(np.sum(projected_extended**2)))
    l1 = np.sum(np.abs(raw_extended))
    bound = 64 * np.finfo(float).eps * (l1 + FLOW * coefficient / dt)
    mean = observations["removed_mean"]
    # The saved vectors independently check the exact subtraction. Long
    # double sums accumulated in a different order can differ by roundoff.
    sum_roundoff = count * np.finfo(np.longdouble).eps * l1
    require(np.array_equal(projected, raw - mean) and abs(raw_sum - count * mean) <= sum_roundoff and
            abs(raw_sum - observations["raw_sum"]) <= sum_roundoff and
            abs(projected_sum - observations["projected_sum"]) <= sum_roundoff and
            abs(projected_sum - pressure["rhs_sum"]) <= sum_roundoff and
            abs(raw_sum) <= bound and close(float(bound), observations["compatibility_bound"]) and
            close(float(l1), observations["raw_rhs_l1"]) and close(raw_l2, observations["raw_rhs_l2"]) and
            close(projected_l2, pressure["rhs_norm"]) and
            close(observations["projected_rhs_l2"], pressure["rhs_norm"]) and
            close(observations["projected_true_residual"], pressure["true_residual"]),
            f"native advance {ti + 1}: Neumann RHS vector or compatibility trace differs")
    return {**observations, **digests}


def native_series(directory, config, volume, flux, problems):
    log = directory / "original.log"
    advances = config["advances"]
    full = config["native_build"]["full_grid"]
    direct = bool(full and full["pressure_solver"] == "eigen_bordered_sparse_lu")
    observed = native_observations(log, advances, problems, direct=direct, dt=config["dt"])
    if config["dataset"] == "full_nasa":
        require(observed["flux_control"] == -1 and math.isfinite(observed["cell_metric_inlet_area"]) and
                observed["cell_metric_inlet_area"] > 0, "native full grid did not use the physical inlet")
    if re.search(r"PETSC ERROR|MPI_ABORT", log.read_text(), re.I):
        problems.append("native log contains an abort or PETSc error")
    time_rows = parse_trace(log.read_text(), "REPLAY_TIME")
    work_rows = parse_trace(log.read_text(), "REPLAY_SNES_WORK")
    les = config.get("les")
    les_rows = parse_trace(log.read_text(), "REPLAY_LES")
    require(len(les_rows) == (advances if les else 0), "native LES activation or old-stage trace is incomplete")
    les_volume = les_fields.volume_from_trace(directory, config["shape"]) if les else None
    projection_rows = parse_trace(log.read_text(), "REPLAY_NEUMANN_RHS")
    projected_rhs = config["project_neumann_rhs"]
    expected_traces = advances if projected_rhs else 0
    if len(projection_rows) != expected_traces:
        problems.append("native Neumann RHS projection log does not match its diagnostic setting")
    if {len(time_rows), len(work_rows), len(observed["advances"])} != {advances}:
        problems.append("native time, solver or work trace is incomplete")
    shape = volume.shape[::-1]
    old_flux = flux
    old_pressure = np.zeros_like(volume)
    older_flux = None
    out = []
    for ti, (row, clock, work) in enumerate(zip(observed["advances"], time_rows, work_rows)):
        step = ti + 1
        scheme, coefficient, pressure_time = timing(config["time_scheme"], step, config["dt"])
        require(clock["ti"] == work["ti"] == ti and clock["coefficient"] == coefficient and
                clock["st"] == 1 and clock["dt"] == config["dt"] and
                close(clock["velocity_time"], step * config["dt"]) and
                close(clock["pressure_time"], pressure_time) and
                math.isfinite(clock["cfl_dt"]) and clock["cfl_dt"] > 0,
                f"native advance {step} has unexpected time or coefficients")
        require(all(np.isfinite(list(work.values()))) and work["linear_iterations"] >= 0 and
                work["nonlinear_evaluations"] > 0, f"native advance {step} has invalid SNES work trace")
        problems.extend(verify_direct_solver(row) if direct else verify_native_solver(row))
        pressure = row["direct" if direct else "hypre"]
        target = max(config["native_pressure_absolute_target"],
                     config["native_pressure_relative_target"] * pressure["rhs_norm"])
        if not 0 <= pressure["true_residual"] <= target:
            problems.append(f"native advance {step}: pressure residual exceeds its configured target")
        row.update(clock, **{key: value for key, value in work.items() if key != "ti"},
                   time_scheme=scheme, nonlinear_solver=NATIVE_SOLVER,
                   pressure_residual_target=target)
        if projected_rhs and ti < len(projection_rows):
            projection = verify_rhs_projection(directory, ti, volume.size, projection_rows[ti],
                                               pressure, config["dt"], coefficient)
            raw_limit = max(PRESSURE_ABSOLUTE_LIMIT, PRESSURE_LIMIT * projection["raw_rhs_l2"])
            if not 0 <= projection["raw_true_residual"] <= raw_limit:
                problems.append(f"native advance {step}: raw pressure residual exceeds the original gate")
            row["neumann_rhs_projection"] = {**projection, "raw_residual_limit": raw_limit}

        def stage(field):
            return read_stage(directory, shape, ti, field)

        u, p, faces, wall_trace = archived_state(directory, shape, step)
        require(np.array_equal(p, old_pressure + stage("phi")), f"native advance {step}: P += phi failed")
        for actual, expected in zip(stage("flux-old"), old_flux):
            require(np.array_equal(actual, expected), f"native advance {step}: accepted flux history differs")
        if coefficient == 1.5:
            for actual, expected in zip(stage("flux-older"), older_flux):
                require(np.array_equal(actual, expected),
                        f"native advance {step}: lagged BDF2 flux history differs")
        repaired = stage("predictor-repaired")
        require_flux_sum(repaired[2][0], repaired[2][-1], f"native advance {step}")
        require(np.array_equal(repaired[2][[0, -1]], faces[2][[0, -1]]),
                f"native advance {step}: projection changed an inlet or outlet face")
        snes_function = read_native(stage_path(directory, "snes-function", ti), shape, 3)
        function_norm = float(np.linalg.norm(snes_function.ravel()))
        if not close(function_norm, row["snes"]["residual"]):
            problems.append(f"native advance {step}: saved residual vector disagrees with the SNES norm")
        row["snes"]["saved_rate_residual_l2"] = function_norm
        # Native SNES scales the BDF2 rate residual by 1/c. The resulting
        # stored rate residual in either mode is multiplied by dt for flux units.
        row["snes"]["saved_flux_residual_l2"] = config["dt"] * function_norm
        row["native_file_index"] = None if step == 1 else ti
        if les:
            row["les"] = les_fields.native_diagnostics(directory, config, ti, les_rows[ti], volume, les_volume)
        if step > 1:
            for field, stage_name in (("p", "pressure"), ("u", "velocity-corrected"), ("v", "flux-corrected")):
                require(sha256(stage_path(directory, stage_name, ti)) ==
                        sha256(directory / f"{field}field{ti:06d}_0.dat"),
                        f"native advance {step}: staged {field} differs from the restart field")
        old_pressure = p
        older_flux, old_flux = old_flux, faces
        out.append(row)
    return out


def run_native(args):
    full = args.inputs is not None
    build = validate_build(args.native, args.time_scheme, full, args.project_neumann_rhs)
    flux, velocity, volume, _, _, _ = geometry_and_seed(args)
    les = les_fields.options(args, build.get("les_trace")) if hasattr(args, "les_model") else None
    if les and les["seed"] == "interior_discrete_curl":
        flux, velocity = les_fields.perturbed_seed(read_full_grid(args.grid), flux, velocity)
    fine = full and volume.shape[0] in (88, 176)
    dt = args.dt if args.dt is not None else (DT if full else SMALL_DT)
    pressure_solver = build["full_grid"]["pressure_solver"] if full else "native_hypre_gmres"
    direct = pressure_solver == "eigen_bordered_sparse_lu"
    default_abs, default_rel = PRESSURE_ABSOLUTE_LIMIT, PRESSURE_LIMIT
    if full and not direct:
        default_abs, default_rel = HYPRE_FINE_GRID_TARGETS if fine else (
            HYPRE_COARSE_RELAXATION_ABSOLUTE_TARGET, PRESSURE_LIMIT)
    abs_target = args.native_pressure_absolute_target if args.native_pressure_absolute_target is not None else default_abs
    rel_target = args.native_pressure_relative_target if args.native_pressure_relative_target is not None else default_rel
    require(math.isfinite(dt) and dt > 0 and 0 < abs_target <= default_abs and 0 < rel_target <= default_rel,
            "time step must be positive and native pressure targets may only tighten the existing controls")
    require(not direct or (abs_target == default_abs and rel_target == default_rel),
            "the direct-solve diagnostic uses its original native pressure controls")
    config = {"dataset": "full_nasa" if full else "buffered_nasa",
              "shape": volume.shape[::-1], "dt": dt, "advances": args.advances,
              "time_scheme": args.time_scheme, "nonlinear_solver": NATIVE_SOLVER, "pressure_solver": pressure_solver,
              "viscosity": VISCOSITY if full else SMALL_VISCOSITY, "zero_padded_restart": not full,
              "zero_padded_outlet_corners": full, "project_neumann_rhs": args.project_neumann_rhs,
              "native_pressure_absolute_target": abs_target, "native_pressure_relative_target": rel_target,
              "nasa_source_sha256": sha256(args.grid), "native_build": build,
              "input_provenance": {"grid": str(args.grid), "inputs": str(args.inputs) if full else None}}
    args.work.mkdir(parents=True)
    directory = args.work / "native"
    if full:
        seed_native(directory, args.inputs / "grid.dat", flux, velocity, args.advances, False,
                    abs_target, rel_target, True, dt=dt)
        if les and les["seed"] == "interior_discrete_curl":
            with (directory / "initial_faces.dat").open("w") as output:
                for faces in flux:
                    np.savetxt(output, faces.reshape(-1, faces.shape[-1]), fmt="%.17g")
        else:
            shutil.copyfile(args.inputs / "initial_faces.dat", directory / "initial_faces.dat")
    else:
        directory.mkdir()
        seed(directory, args.grid, dt, args.advances, pressure_absolute_target=abs_target,
             pressure_relative_target=rel_target)
    if args.project_neumann_rhs:
        with (directory / "control.dat").open("a") as control:
            control.write("-replay_project_neumann_rhs true\n")
    file_names = (*SEED_FILES, "initial_faces.dat")
    if les:
        config["les"] = les
        les_fields.write_controls(directory, config["shape"], les)
        file_names += (les_fields.CS_RESTART,)
    config["seed_sha256"] = {name: sha256(directory / name) for name in file_names}
    outcome = run_logged([str(args.native)], directory, "original.log", args.timeout)
    problems = []
    if sha256(args.native) != build["time"]["executable_sha256"]:
        problems.append("native executable was rebuilt during the staged run")
    if outcome["returncode"] != 0:
        problems.append("native executable failed or timed out")
    series = []
    try:
        require(all(sha256(directory / name) == digest for name, digest in config["seed_sha256"].items()),
                "native run overwrote the archived restart seed or controls")
        series = native_series(directory, config, volume, flux, problems)
    except (OSError, ValueError, RuntimeError) as error:
        problems.append(str(error))
    stages = {p.name: sha256(p) for p in sorted(directory.glob("stage-*.dat"))}
    write_json(args.work / "native.json", {
        **config, "native_run": outcome, "native_log_sha256": sha256(directory / "original.log"),
        "series": series, "stage_sha256": stages, "problems": problems, "passed": not problems,
    })
    print(f"{args.work / 'native.json'}: {len(series)} staged native advances, {len(problems)} failures",
          flush=True)
    return int(bool(problems))


def load_archive(work):
    config = json.loads((work / "native.json").read_text())
    full = config["dataset"] == "full_nasa"
    # Earlier staged archives have the same restart layout. Infer the
    # high-K/J-wall corner padding from their recorded physical fixture.
    require(config.get("zero_padded_outlet_corners", full) == full,
            "native outlet corner metadata differs from the restart fixture")
    config["zero_padded_outlet_corners"] = full
    build = config["native_build"]["full_grid"]
    projected_rhs = config.get("project_neumann_rhs", False)
    require(projected_rhs == bool(build and build.get("neumann_rhs_projection")) and
            (not projected_rhs or full), "archive Neumann RHS label disagrees with its staged build")
    config["project_neumann_rhs"] = projected_rhs
    directory = work / "native"
    require(config["time_scheme"] in SCHEMES and config["nonlinear_solver"] == NATIVE_SOLVER and
            config["passed"] and not config["problems"] and config["native_run"]["returncode"] == 0 and
            not config["native_run"]["timed_out"] and len(config["series"]) == config["advances"], "the native archive did not pass its solver checks")
    seed_files = {*SEED_FILES, "initial_faces.dat"}
    les = config.get("les")
    if "les" in config:
        les_fields.model_settings(les)
        require(full and config["native_build"].get("les_trace"), "LES archive lacks the staged native observer")
        seed_files.add(les_fields.CS_RESTART)
    require(set(config["seed_sha256"]) == seed_files, "the archived native seed hash list is incomplete")
    stage_hashes = config["stage_sha256"]
    for step, row in enumerate(config["series"], start=1):
        scheme, coefficient, pressure_time = timing(config["time_scheme"], step, config["dt"])
        require(row["advance"] == step and row["time_scheme"] == scheme and row["coefficient"] == coefficient and
                close(row["pressure_time"], pressure_time) and close(row["velocity_time"], step * config["dt"]),
                f"archived advance {step}: time scheme or sample clock is inconsistent")
        stages = (*TRACE, "flux-older") if coefficient == 1.5 else TRACE
        if les:
            stages = (*stages, *les_fields.stage_fields(step, les))
        projection = row.get("neumann_rhs_projection")
        require((projection is not None) == projected_rhs, f"native advance {step}: unexpected RHS projection trace")
        if projected_rhs:
            for kind in ("raw", "projected"):
                name = stage_path(directory, f"pressure-rhs-{kind}", step - 1).name
                require(stage_hashes.get(name) == projection[f"{kind}_sha256"],
                        f"native advance {step}: Neumann RHS digest differs from its stage manifest")
        require(all(stage_path(directory, field, step - 1).name in stage_hashes for field in stages),
                f"archived advance {step}: missing time-integration stage digest")
    for name, digest in {**config["seed_sha256"], **stage_hashes,
                         "original.log": config["native_log_sha256"]}.items():
        require(Path(name).name == name and sha256(directory / name) == digest,
                f"archive digest mismatch for {name}")
    if les:
        les_fields.validate_controls(directory, les)
    shape = tuple(config["shape"])
    nx, ny, nz = (n + 1 for n in shape)
    raw = np.fromstring((directory / "grid.dat").read_text(), sep=" ")
    require(raw.size == 4 + 3 * nx * ny * nz and tuple(raw[:4]) == (1, nx, ny, nz),
            "native archive has an unexpected grid layout")
    nodes = np.moveaxis(raw[4:].reshape(3, nz, ny, nx), 0, -1)
    volume, centers, station = geometry(nodes)
    areas = face_areas(nodes)
    flux = staged_flux(directory, areas)
    problems = []
    actual_series = native_series(directory, config, volume, flux, problems)
    require(not problems and actual_series == config["series"],
            "native solver, projection or history evidence differs from the archive manifest")
    config["metric_fingerprint"] = Geometry.from_nodes(nodes).fingerprint()
    velocity = read_native(directory / "ufield000000_0.dat", shape, 3)[PHYSICAL]
    section_areas = np.linalg.norm(areas[2][[0, -1]], axis=-1)
    return config, (flux, velocity, volume, centers, station, section_areas)


def candidate_execution(report):
    execution = {key: report[key] for key in ("backend", "nprocs", "box_count", "solver_options")}
    require(execution["backend"] in ("cpu", "cuda", "hip", "sycl") and
            all(type(execution[key]) is int and execution[key] > 0 for key in ("nprocs", "box_count")),
            "AMReX report has invalid backend, rank count or box count")
    options = execution["solver_options"]
    require(report["pressure_preconditioner"] == options["pressure_preconditioner"] and
            options["pressure_preconditioner"] in PRESSURE_PRECONDITIONERS,
            "AMReX report has invalid pressure preconditioner controls")
    for key in ("max_iterations", "pressure_max_iterations", "krylov_restart", "max_linear_iterations"):
        require(type(options[key]) is int and options[key] > 0, f"AMReX {key} must be a positive integer")
    return execution


def validate_candidate(report, config, volume, backend=None, ranks=None, *, compact=False):
    require(report["shape"] == config["shape"] and report["dt"] == config["dt"] and
            report["viscosity"] == config["viscosity"] and report["discretization"] == "vwis" and
            report["vwis_incremental"] is True and report["pressure_scheme"] == "vwis_incremental" and
            report["vwis_zero_padded_restart"] is config["zero_padded_restart"] and
            report["vwis_zero_padded_outlet_corners"] is config["zero_padded_outlet_corners"] and report["st"] == 1 and
            report["metric_fingerprint"] == config["metric_fingerprint"] and
            report["time_scheme"] == config["time_scheme"] and report["nonlinear_solver"] == CANDIDATE_SOLVER,
            "AMReX scheme, setup or seed differs from the archived native controls")
    require(report["initial_step"] == 0 and report["status"] == "COMPLETED" and
            report["steps"] == report["stop_after"] == len(report["series"]) == config["advances"],
            "expected all AMReX advances in one report starting at step zero")
    les_fields.compare_options(report, config.get("les"))
    require(report["accepted_time"] == report["series"][-1]["velocity_time"] and
            report["accepted_pressure_time"] == report["series"][-1]["pressure_time"],
            "AMReX accepted velocity or pressure time differs from the last advance")
    require((backend is None or report["backend"] == backend) and (ranks is None or report["nprocs"] == ranks),
            "AMReX rank count or backend differs from the requested execution")
    require(np.allclose(np.asarray(report["volume"]).reshape(volume.shape),
                        volume, atol=2e-14, rtol=2e-12),
            "AMReX cell volumes differ from the archived NASA geometry")
    options = candidate_execution(report)["solver_options"]
    for key, default in (("relative_tolerance", 1e-13), ("absolute_tolerance", 1e-15),
                         ("pressure_relative_tolerance", 1e-12), ("pressure_absolute_tolerance", 1e-13),
                         ("divergence_tolerance", 1e-9)):
        require(type(options[key]) in (int, float) and 0 <= options[key] <= default,
                f"AMReX {key} exceeds the existing channel gate")
    require(options["relative_tolerance"] + options["absolute_tolerance"] > 0 and
            options["pressure_relative_tolerance"] + options["pressure_absolute_tolerance"] > 0,
            "AMReX momentum and pressure solvers require positive tolerances")
    require(options["max_iterations"] <= 40, "AMReX increased its nonlinear iteration cap")
    require(not pressure_increment.COMPENSATION_FIELDS.intersection(report),
            "compensated pressure diagnostics belong to accepted advances")
    for row in report["series"]:
        if pressure_increment.validate_metadata(row, full=not compact, supported=config["dataset"] == "full_nasa"):
            require(type(row.get("pressure_iterations")) is int and
                    1 <= row["pressure_iterations"] <= options["pressure_max_iterations"] and
                    row["pressure_residual_limit"] >= options["pressure_absolute_tolerance"],
                    f"advance {row['step']}: invalid compensated pressure iteration count or tolerance")
    return options


def pressure_residual_check(row, options, predictor, corrected, dt, coefficient):
    inverse_impulse = coefficient / dt
    rhs = -signed_net_flux(predictor) * inverse_impulse
    mean = float(rhs.mean())
    norm = float(np.linalg.norm(rhs - mean))
    target = max(options["pressure_absolute_tolerance"], options["pressure_relative_tolerance"] * norm)
    reconstructed = float(np.linalg.norm(-signed_net_flux(corrected) * inverse_impulse - mean))
    # Recomputing the integrated residual from corrected faces adds rounding
    # when subtracting the correction from each face and forming their divergence.
    abs_face_sum = sum(adjacent(abs(f), d, False) + adjacent(abs(f), d, True)
                       for d, f in enumerate(corrected))
    roundoff = 64 * np.finfo(float).eps * inverse_impulse * float(np.linalg.norm(abs_face_sum))
    reported = row["pressure_residual_l2"]
    return {"candidate_rhs_l2": norm, "reported_true_residual_l2": reported,
            "reconstructed_true_residual_l2": reconstructed, "reconstruction_roundoff_bound": roundoff,
            "candidate_residual_target": target,
            "passed": bool(0 <= reported <= target * (1 + 64 * np.finfo(float).eps) and
                           abs(reconstructed - reported) <= roundoff)}


def face_relative_l2(errors, native):
    error = math.sqrt(sum(value["l2"]**2 for value in errors.values()))
    norm = math.sqrt(sum(float(np.sum(faces**2)) for faces in native))
    require(math.isfinite(error) and math.isfinite(norm), "nonfinite predictor or rate difference")
    return error / norm if norm > 0 else (0.0 if error == 0 else None)


def compare_cfl(native_row, row, first_spacing, problems):
    step = row["step"]
    native_dt = native_row["cfl_dt"]
    candidate_dt = row["cfl_dt"]
    spacing = row["min_spacing"]
    for label, value in (("native cfl_dt", native_dt), ("AMReX cfl_dt", candidate_dt), ("AMReX min_spacing", spacing)):
        require(type(value) in (int, float) and math.isfinite(value) and value > 0,
                f"advance {step}: invalid {label}")
    error = abs(candidate_dt - native_dt)
    relative = error / native_dt
    require(math.isfinite(relative), f"advance {step}: nonfinite relative CFL time step difference")
    if relative > CFL_DT_RELATIVE_LIMIT:
        problems.append(f"advance {step}: relative CFL time step difference {relative:g} exceeds {CFL_DT_RELATIVE_LIMIT:g}")
    if spacing != first_spacing:
        problems.append(f"advance {step}: AMReX min_spacing changed on the fixed grid")
    return {"advance": step, "value": relative, "absolute_error": error, "normalizer": native_dt,
            "native": native_dt, "amrex": candidate_dt, "min_spacing": spacing}


def compare_series(work, config, data, report, backend, ranks, problems, series):
    initial_flux, velocity, volume, centers, station, section_areas = data
    directory = work / "native"
    dt = config["dt"]
    shape = volume.shape[::-1]
    options = validate_candidate(report, config, volume, backend, ranks)
    les = config.get("les")
    if les:
        les_metrics = les_fields.projection_metrics(directory, shape)
    first_spacing = report["series"][0]["min_spacing"]
    old_pressure = np.zeros_like(volume)
    pressure_metrics = None
    for step, (native_row, row) in enumerate(zip(config["series"], report["series"]), start=1):
        ti = step - 1
        require(row["advance_status"] == "Converged", f"AMReX advance {step}: advance did not converge")
        for key in ("iterations", "linear_iterations", "nonlinear_evaluations", "rejected_steps",
                    "pressure_solves", "pressure_iterations", "pressure_preconditioner_builds",
                    "pressure_preconditioner_reuses"):
            require(type(row[key]) is int and row[key] >= 0, f"AMReX advance {step}: invalid {key}")
        scheme, coefficient, pressure_time = timing(config["time_scheme"], step, dt)
        clock_tolerance = max(32, 2 * step) * np.finfo(float).eps * step * dt
        require(row["step"] == step and row["time_scheme"] == scheme and
                row["time_coefficient"] == coefficient and
                abs(row["pressure_time"] - pressure_time) <= clock_tolerance and
                abs(row["velocity_time"] - step * dt) <= clock_tolerance,
                f"AMReX advance {step}: actual scheme or sample times are misaligned")
        cfl = compare_cfl(native_row, row, first_spacing, problems)
        candidate = read_amrex_state(row, shape, [f.shape for f in initial_flux])
        reference = archived_state(directory, shape, step)

        def measure(state):
            return metrics(state, volume, section_areas, centers, station, velocity)

        candidate_physics = measure(candidate)
        native_physics = measure(reference)
        problems.extend(verify_conservation("AMReX", step, candidate_physics))
        problems.extend(verify_conservation("native", step, native_physics))
        for name, state in (("AMReX", candidate), ("native", reference)):
            if linf(state[2][2][0] - initial_flux[2][0]) > 1e-12:
                problems.append(f"{name} advance {step}: inlet face flux differs from the seed")
            if linf(state[2][0][..., 0] - state[2][0][..., -1]) > 1e-12:
                problems.append(f"{name} advance {step}: periodic I seam flux differs")

        delta = comparison(candidate, reference, volume, station)
        native_drop = native_physics["inlet_minus_outlet_pressure"]
        candidate_drop = candidate_physics["inlet_minus_outlet_pressure"]
        delta["pressure_drop_relative_error"] = abs(candidate_drop - native_drop) / abs(native_drop) if native_drop else None
        for key, limit in FIELD_LIMITS.items():
            if delta[key] is None or not 0 <= delta[key] <= limit:
                problems.append(f"advance {step}: {key}={delta[key]} exceeds {limit:g}")

        def stage(field):
            return read_stage(directory, shape, ti, field)

        native_predictor = stage("predictor-repaired")
        native_phi = stage("phi")
        high = candidate_field(row, "phi", volume.shape)
        low = candidate_field(row, "phi_low", volume.shape) if "phi_low" in row else None
        phi_delta = pressure_increment.exact_sum(high, low, -native_phi) if low is not None else None
        stage_errors = compare_amrex(row, volume, reference[1], native_phi,
                                     stage("predictor-clipped"), native_predictor, phi_delta=phi_delta)
        # The raw SNES value on high K precedes the outlet velocity
        # extrapolation. Compare the common predictor faces before that repair.
        native_snes = stage("predictor-snes")
        candidate_predictor = candidate_faces(row, "predictor_flux", native_predictor)
        stage_errors["predictor_before_outlet"] = face_differences(
            (*candidate_predictor[:2], candidate_predictor[2][:-1]),
            (*native_snes[:2], native_snes[2][:-1]))
        stages = {
            "predictor_flux_linf": max(face["linf"] for face in stage_errors["predictor_repaired"].values()),
            "phi_relative_l2_after_gauge": stage_errors["phi"]["relative_l2"],
            "predictor_flux_relative_l2": face_relative_l2(stage_errors["predictor_repaired"], native_predictor),
        }
        for field, prefix in OLD_FACE_FIELDS.items():
            native_faces = stage(field.replace("_", "-"))
            stage_errors[field] = face_differences(candidate_faces(row, prefix, native_faces), native_faces)
            key = {"dp_old": "old_pressure_gradient", "rhs_old": "old_momentum_rate"}[field]
            stages[f"{key}_relative_l2"] = face_relative_l2(stage_errors[field], native_faces)
        # For a full mesh, an accepted-pressure-scale error controls how
        # strongly this individual increment can affect physical pressure.
        # Keep the increment-relative error separately when phi approaches zero.
        native_p = reference[1] - np.average(reference[1], weights=volume)
        accepted_pressure_scale = float(np.sqrt(np.sum(volume * native_p**2)))
        stages["phi_difference_relative_to_pressure"] = (
            stage_errors["phi"]["l2"] / accepted_pressure_scale if accepted_pressure_scale > 0 else None)
        stage_limits = BUFFERED_STAGE_LIMITS if config["dataset"] == "buffered_nasa" else FULL_STAGE_LIMITS
        for key, limit in stage_limits.items():
            value = stages[key]
            if value is None or not 0 <= value <= limit:
                problems.append(f"advance {step}: stage {key}={value} exceeds {limit:g}")
        if low is None and linf(candidate[1] - old_pressure - high) > 2e-12:
            problems.append(f"AMReX advance {step}: P += phi failed")
        require(np.array_equal(candidate_predictor[2][[0, -1]], candidate[2][2][[0, -1]]),
                f"AMReX advance {step}: projection changed an inlet or outlet face")
        pressure = pressure_residual_check(row, options, candidate_predictor, candidate[2], dt, coefficient)
        if low is not None:
            if pressure_metrics is None:
                grid = directory / "grid.dat"
                require(sha256(grid) == config["seed_sha256"]["grid.dat"],
                        "archive grid changed before the compensated pressure audit")
                pressure_metrics = pressure_increment.archived_metrics(grid, shape)
            pressure["compensated_increment"] = pressure_increment.audit_increment(
                row, options, high, low, old_pressure, candidate[1], candidate_predictor, candidate[2],
                volume, pressure_metrics, dt / coefficient)
        old_pressure = candidate[1]
        native_pressure = native_row.get("hypre", native_row.get("direct"))
        pressure["native_rhs_l2"] = native_pressure["rhs_norm"]
        pressure["rhs_l2_difference"] = abs(pressure["candidate_rhs_l2"] - pressure["native_rhs_l2"])
        if not (pressure["passed"] and row["pressure_solves"] == 1 and
                0 <= row["pressure_iterations"] <= options["pressure_max_iterations"]):
            problems.append(f"AMReX advance {step}: true pressure residual or projection count failed")
        if pressure["rhs_l2_difference"] > max(1e-9, 1e-6 * pressure["native_rhs_l2"]):
            problems.append(f"advance {step}: projection RHS L2 differs from native")

        residual_names = ("iterations", "linear_iterations", "nonlinear_evaluations", "rejected_steps",
                          "initial_residual_l2", "final_residual_l2", "momentum_defect",
                          "predictor_momentum_residual_linf", "cfl_dt", "min_spacing")
        nonlinear = {name: row[name] for name in residual_names}
        require(all(math.isfinite(value) and value >= 0 for value in nonlinear.values()),
                f"AMReX advance {step}: invalid solver diagnostics")
        tolerance = options["absolute_tolerance"] + options["relative_tolerance"] * row["initial_residual_l2"]
        rate = row["momentum_defect"] * coefficient / dt
        if not (0 < row["iterations"] <= options["max_iterations"] and row["nonlinear_evaluations"] > 0 and
                row["linear_iterations"] <= options["max_iterations"] * options["max_linear_iterations"] and
                0 <= row["final_residual_l2"] <= tolerance and row["momentum_defect"] <= 1e-8 and
                close(row["predictor_momentum_residual_linf"], rate) and
                0 <= row["divergence"] <= 1e-9 and 0 <= row["boundary_flux_error"] <= 1e-12):
            problems.append(f"AMReX advance {step}: nonlinear true residual or state convergence failed")

        series.append({"advance": step, "time_scheme": scheme, "time_coefficient": coefficient,
                       "velocity_time": row["velocity_time"], "pressure_time": row["pressure_time"],
                       "native": native_row, "amrex_nonlinear": nonlinear, "pressure_solve": pressure,
                       "cfl_comparison": cfl,
                       "native_physics": native_physics, "amrex_physics": candidate_physics,
                       "difference": delta, "stage_metrics": stages, "stage_difference": stage_errors})
        if les:
            series[-1]["les"] = les_fields.compare_fields(directory, config, row, native_row, les_metrics, problems)


def run_amrex(args):
    config, data = load_archive(args.work)
    output = args.output or args.work / "amrex-audit"
    output.mkdir(parents=True)
    directory = args.work / "native"
    raw = output / "amrex.json"
    extra_keys = {"box_size", "pressure_preconditioner", "krylov_restart", "max_linear_iterations",
                  "relative_tolerance", "absolute_tolerance", "pressure_relative_tolerance",
                  "pressure_absolute_tolerance", "max_iterations", "pressure_max_iterations",
                  "amrex.the_arena_is_managed", "amrex.use_gpu_aware_mpi"}
    require(all("=" in opt and opt.split("=", 1)[0] in extra_keys for opt in args.extra),
            "unsupported AMReX extra control")
    command = [*shlex.split(args.launcher), str(args.amrex), f"grid={directory / 'grid.dat'}",
               f"initial_faces={directory / 'initial_faces.dat'}", f"report={raw}",
               f"dt={config['dt']:.17g}", f"viscosity={config['viscosity']:.17g}", f"steps={config['advances']}",
               "vwis_stencil=1", "vwis_incremental=1", f"time_scheme={config['time_scheme']}",
               f"nonlinear_solver={CANDIDATE_SOLVER}",
               f"vwis_zero_padded_restart={int(config['zero_padded_restart'])}"]
    if config["zero_padded_outlet_corners"]:
        command.append("vwis_zero_padded_outlet_corners=1")
    if config.get("les"):
        command.extend(les_fields.candidate_controls(config["les"]))
    command.extend(args.extra)
    executable_hash = sha256(args.amrex)
    outcome = run_logged(command, output, "amrex.log", args.timeout)
    problems = []
    if sha256(args.amrex) != executable_hash:
        problems.append("AMReX executable was rebuilt during the paired run")
    observations = []
    execution = {}
    if outcome["returncode"] != 0:
        problems.append("AMReX executable failed or timed out; see amrex.log")
    else:
        try:
            report = json.loads(raw.read_text())
            execution = candidate_execution(report)
            compare_series(args.work, config, data, report, args.backend, args.ranks, problems, observations)
        except (OSError, KeyError, TypeError, OverflowError, ValueError, RuntimeError) as error:
            problems.append(str(error))
    peak_cfl = max((row["cfl_comparison"] for row in observations), key=lambda row: row["value"], default=None)
    write_json(output / "audit.json", {
        "passed": not problems, "problems": problems, "native_archive": str(args.work),
        "native_archive_sha256": sha256(args.work / "native.json"), "shape": config["shape"], "dt": config["dt"],
        "advances": config["advances"], "time_scheme": config["time_scheme"],
        "zero_padded_restart": config["zero_padded_restart"],
        "zero_padded_outlet_corners": config["zero_padded_outlet_corners"],
        "native_project_neumann_rhs": config["project_neumann_rhs"], "native_nonlinear_solver": NATIVE_SOLVER, "amrex_nonlinear_solver": CANDIDATE_SOLVER,
        "amrex_executable_sha256": executable_hash, "amrex_run": outcome, "amrex_execution": execution,
        "amrex_report_sha256": sha256(raw) if raw.is_file() else None, "comparison_limits": FIELD_LIMITS,
        "stage_limits": BUFFERED_STAGE_LIMITS if config["dataset"] == "buffered_nasa" else FULL_STAGE_LIMITS,
        "cfl_comparison": {"relative_error_limit": CFL_DT_RELATIVE_LIMIT, "maximum": peak_cfl},
        "series": observations,
        **({"les": {**config["les"], "field_relative_l2_limit": les_fields.FIELD_RELATIVE_L2_LIMIT,
                    "field_linf_scale_limit": les_fields.FIELD_LINF_SCALE_LIMIT,
                    "cell_stress_components": les_fields.STRESS_COMPONENTS,
                    "face_traction_components": les_fields.FACE_COMPONENTS,
                    "ordering": "component-major storage with I, J, K increasing stride"}}
           if config.get("les") else {}),
    })
    print(f"{output / 'audit.json'}: {len(observations)} paired advances, {len(problems)} failures", flush=True)
    return int(bool(problems))


def sampling_plan(config, time):
    dt = config["dt"]
    step = round(time / dt)
    require(2 <= step <= config["advances"] and close(step * dt, time),
            "refinement time must be a shared accepted velocity endpoint after startup")
    times = [row["pressure_time"] for row in config["series"]]
    pos = int(np.searchsorted(times, time))
    for index in (pos, pos - 1):
        if 0 <= index < len(times) and close(times[index], time):
            return step, ((index + 1, times[index], 1.0),)
    require(0 < pos < len(times), "pressure samples must bracket the refinement time")
    low, high = times[pos - 1:pos + 1]
    weight = (time - low) / (high - low)
    return step, ((pos, low, 1 - weight), (pos + 1, high, weight))


def align_fields(state, plan):
    step, pressure_samples = plan
    u, _, flux, _ = state(step)
    pressure = sum(weight * state(index)[1] for index, _, weight in pressure_samples)
    return u, pressure, flux


def refinement_errors(states, volume):
    first = compare_fields(states[1], states[0], volume)
    second = compare_fields(states[2], states[1], volume)
    orders = {}
    for key in ("velocity", "pressure_after_gauge", "integrated_face_flux"):
        coarse, fine = first[key]["l2"], second[key]["l2"]
        orders[key] = math.log2(coarse / fine) if coarse > 0 and fine > 0 else None
    return {"coarse_to_middle": first, "middle_to_fine": second, "observed_orders": orders}


def load_paired_candidate(work, audited, config, data):
    audit_payload = (audited / "audit.json").read_bytes()
    audit = json.loads(audit_payload)
    report_path = audited / "amrex.json"
    report_payload = report_path.read_bytes()
    require(audit["passed"] is True and not audit["problems"] and
            audit["amrex_run"]["returncode"] == 0 and not audit["amrex_run"]["timed_out"] and
            audit["native_archive_sha256"] == sha256(work / "native.json") and
            audit["amrex_report_sha256"] == hashlib.sha256(report_payload).hexdigest(),
            "refinement requires passing paired audits for each archived trajectory")
    report = json.loads(report_payload)
    del report_payload
    try:
        execution = candidate_execution(report)
        require(execution == audit["amrex_execution"],
                "AMReX report solver or execution controls differ from its paired audit")
        problems, observations = [], []
        # Audit stage summaries are historical results. Recompute all acceptance
        # checks from the raw trajectory, including advances outside the samples.
        compare_series(work, config, data, report, None, None, problems, observations)
        require(len(observations) == config["advances"], "AMReX paired acceptance coverage is incomplete")
        if problems:
            raise RuntimeError(f"AMReX paired replay failed: {problems[0]}")
    except (KeyError, ValueError, TypeError, OverflowError, RuntimeError) as error:
        raise RuntimeError(f"{report_path}: {error}") from error
    return report, execution, audit["amrex_executable_sha256"], hashlib.sha256(audit_payload).hexdigest()


def refine(args):
    archived = [load_archive(work) for work in args.work]
    configs = [config for config, _ in archived]
    coarse = configs[0]
    require(all(close(coarse["dt"], config["dt"] * 2**level)
                for level, config in enumerate(configs)), "expected dt, dt/2 and dt/4 in that order")
    les = coarse.get("les")
    seeds = tuple(name for name in (*SEED_FILES, "initial_faces.dat") if name != "control.dat")
    if les:
        seeds += (les_fields.CS_RESTART,)
    for config in configs[1:]:
        require(config.get("les") == les, "refinement changed the native LES settings")
        for name in ("shape", "dataset", "time_scheme", "viscosity", "nasa_source_sha256", "native_build",
                     "project_neumann_rhs", "zero_padded_restart", "zero_padded_outlet_corners", "metric_fingerprint",
                     "native_pressure_absolute_target", "native_pressure_relative_target"):
            require(config[name] == coarse[name], f"refinement changed the native {name}")
        for name in seeds:
            require(config["seed_sha256"][name] == coarse["seed_sha256"][name],
                    f"refinement changed the {name} seed")
    default_step = coarse["advances"] - (coarse["time_scheme"] == "vwis_cn")
    time = args.time if args.time is not None else default_step * coarse["dt"]
    require(math.isfinite(time) and time > 0, "refinement time must be positive")
    plans = [sampling_plan(config, time) for config in configs]
    shape = tuple(coarse["shape"])
    volume = archived[0][1][2]
    native_states = [align_fields(lambda step: archived_state(work / "native", shape, step), plan)
                     for work, plan in zip(args.work, plans)]
    result = {
        "time": time, "time_scheme": coarse["time_scheme"], "native_project_neumann_rhs": coarse["project_neumann_rhs"],
        "native_nonlinear_solver": NATIVE_SOLVER,
        "samples": [{"dt": config["dt"], "velocity_step": step,
                     "pressure_samples": [{"step": i, "time": t, "weight": w} for i, t, w in pressure],
                     "native_archive_sha256": sha256(work / "native.json")}
                    for config, work, (step, pressure) in zip(configs, args.work, plans)],
        "native": refinement_errors(native_states, volume),
    }
    if les:
        result["les"] = {**les, "cs_restart_sha256": coarse["seed_sha256"][les_fields.CS_RESTART]}
    if args.audits:
        candidate_states = []
        execution = None
        for work, audited, (config, data), plan in zip(args.work, args.audits, archived, plans):
            report, actual_execution, executable_hash, audit_hash = load_paired_candidate(work, audited, config, data)
            controls = executable_hash, actual_execution
            require(execution is None or controls == execution, "refinement changed AMReX solver or execution controls")
            execution = controls
            face_shapes = [f.shape for f in data[0]]
            candidate_states.append(align_fields(
                lambda step: read_amrex_state(report["series"][step - 1], shape, face_shapes), plan))
            result["samples"][len(candidate_states) - 1]["amrex_audit_sha256"] = audit_hash
            del report
        result["amrex_execution"] = execution[1]
        result["amrex_executable_sha256"] = execution[0]
        result["amrex_nonlinear_solver"] = CANDIDATE_SOLVER
        result["amrex"] = refinement_errors(candidate_states, volume)
        result["paired_differences_at_common_time"] = [
            compare_fields(native, candidate, volume) for native, candidate in zip(native_states, candidate_states)]
    write_json(args.output, result)
    print(f"{args.output}: {coarse['time_scheme']} refinement with pressure and velocity at t={time:g}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    native = commands.add_parser("run", help="seed and run the traced native executable")
    for name in ("grid", "native", "work"):
        native.add_argument(f"--{name}", type=Path, required=True)
    native.add_argument("--inputs", type=Path, help="prepared full type-4 inputs; omit for the buffered fixture")
    native.add_argument("--time-scheme", required=True, choices=SCHEMES)
    native.add_argument("--dt", type=float)
    native.add_argument("--advances", type=int, default=21)
    native.add_argument("--timeout", type=int, default=600)
    native.add_argument("--project-neumann-rhs", action="store_true",
                        help="use the explicitly staged full-grid roundoff-projected Neumann RHS diagnostic")
    native.add_argument("--native-pressure-absolute-target", type=float)
    native.add_argument("--native-pressure-relative-target", type=float)
    native.add_argument("--les-model", choices=les_fields.MODELS, default="none")
    native.add_argument("--les-filter", choices=les_fields.FILTERS, default="full")
    native.add_argument("--les-average", choices=les_fields.AVERAGES, default="local")
    native.add_argument("--les-max-cs2", type=float, default=0.5)
    native.add_argument("--les-epsilon", type=float, default=1e-7)
    native.add_argument("--native-les-snes-absolute-target", type=float,
                        help="tighten the native LES SNES absolute stop from its default of 1e-9")
    native.add_argument("--native-les-snes-relative-target", type=float,
                        help="tighten the native LES SNES relative stop from its default of 1e-13")
    native.add_argument("--native-les-mffd-error", type=float,
                        help="positive PETSc MFFD function error for a stiff LES diagnostic")
    native.add_argument("--les-3d-seed", action="store_true",
                        help="add a three-dimensional conservative interior curl to the full channel seed")
    amrex = commands.add_parser("audit", help="run AMReX against an archived native trajectory")
    for name in ("amrex", "work"):
        amrex.add_argument(f"--{name}", type=Path, required=True)
    amrex.add_argument("--output", type=Path, help="new audit directory; default is WORK/amrex-audit")
    amrex.add_argument("--launcher", default="", help="command prefix, e.g. 'mpirun -np 2'")
    amrex.add_argument("--backend", choices=("cpu", "cuda", "hip", "sycl"))
    amrex.add_argument("--ranks", type=int)
    amrex.add_argument("--extra", action="append", default=[], metavar="KEY=VALUE")
    amrex.add_argument("--timeout", type=int, default=600)
    refinement = commands.add_parser("refine", help="align three fixed-step trajectories at a common time")
    refinement.add_argument("--work", type=Path, nargs=3, required=True, metavar="ARCHIVE")
    refinement.add_argument("--audits", type=Path, nargs=3, metavar="AUDIT", help="paired AMReX audit directories")
    refinement.add_argument("--time", type=float, help="shared velocity endpoint; defaults to the latest with pressure")
    refinement.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "refine":
        return refine(args)
    for name in ("grid", "inputs", "native", "work", "amrex", "output"):
        if getattr(args, name, None) is not None:
            setattr(args, name, getattr(args, name).resolve())
    if args.command == "audit":
        if args.timeout < 1 or (args.ranks is not None and args.ranks < 1):
            parser.error("need a positive timeout and rank count")
        return run_amrex(args)
    if args.advances < 2 or args.timeout < 1:
        parser.error("need at least two advances and a positive timeout")
    return run_native(args)


if __name__ == "__main__":
    raise SystemExit(main())
