#!/usr/bin/env python3
"""Audit native VWiS CN/BDF2 channel reports and compare physical profiles with DNS."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

from turbulent_channel_dns import (
    AuditError, CENTER, DNS_FILES, SCHEMA, atomic_write, block_dispersion, center_wall_statistics,
    check_output_paths, close, compare_to_dns, covariance, field, finite_scalar, hash_file,
    relative_difference, require, sample_overlaps, strict_json, weighted, write_csv,
)


from vwis_turbulent_channel_audit import MAC_SOURCE_FIELDS, MAC_TRANSFER_ERRORS, mac_source_identity


NATIVE_SCHEMA = "avwis-vwis-turbulent-channel-v1"
NATIVE_SCHEMA_V2 = "avwis-vwis-turbulent-channel-v2"
WALL_DAMPING_FIELDS = ("wall_damping", "wall_damping_a_plus")
VAN_DRIEST_A_PLUS = 26.0
MIN_NATIVE_SPINUP_OUTER_TIMES = 10.0


def clock(report, row, step):
    dt = report["dt"]
    bdf2 = report["time_scheme"] == "vwis_bdf2" and step > 1
    pressure = (step-0.5)*dt if step and not bdf2 else step*dt
    require(type(row["step"]) is int and row["step"] == step and
            finite_scalar(row["time"]) and close(row["time"], step*dt) and
            finite_scalar(row["pressure_time"]) and close(row["pressure_time"], pressure),
            f"native step {step}: inconsistent velocity or pressure clock")
    return bdf2


def physical_setup(report):
    schema = report["schema"]
    require(schema in (NATIVE_SCHEMA, NATIVE_SCHEMA_V2) and report["status"] in ("COMPLETED", "CHECKPOINTED"),
            "unsupported or incomplete native channel report")
    nx, ny, nz = report["shape"]
    require(all(type(n) is int and n > 0 for n in (nx, ny, nz)) and ny >= 4 and ny % 2 == 0,
            "invalid native staggered channel shape")
    require(report["time_scheme"] in ("vwis_cn", "vwis_bdf2") and
            report["nonlinear_solver"] in ("picard", "newton_gmres") and
            report["wall_gradient_method"] == "native_reflected_wall_face",
            "unsupported native time scheme or wall-shear method")
    require(type(report["sample_interval"]) is int and report["sample_interval"] > 0,
            "native report requires a positive profile stride")
    for key in ("lx", "lz", "retau", "viscosity", "streamwise_acceleration", "dt"):
        require(finite_scalar(report[key]) and report[key] > 0, f"invalid native {key}")
    require(finite_scalar(report["stretch"]) and report["stretch"] >= 0, "invalid native mesh stretch")
    y = field(report, "y_faces", ny+1)
    centers = field(report, "y_centers", ny)
    dy = np.diff(y)
    require(close(y[0], 0) and close(y[-1], 2) and close(y, 2-y[::-1]) and
            (dy > 0).all() and close(centers, 0.5*(y[1:]+y[:-1])), "invalid native wall-normal geometry")
    force = report["streamwise_acceleration"]
    require(close(report["retau"]*report["viscosity"], math.sqrt(force)),
            "native viscosity, forcing and drive Reynolds number disagree")
    les = report["les"]
    require(les["model"] in ("smagorinsky", "dynamic") and
            les["time_treatment"] == "implicit" and les["wall_treatment"] == "mixing_length",
            "native DNS audit requires an implicit LES model with wall mixing length")
    require(not any(key in les for key in WALL_DAMPING_FIELDS),
            "native wall damping metadata must be at the report top level")
    damping = {}
    if schema == NATIVE_SCHEMA:
        require(not any(key in report for key in WALL_DAMPING_FIELDS),
                "native v1 report contains v2 wall damping metadata")
    else:
        mode = report.get("wall_damping")
        a_plus = report.get("wall_damping_a_plus")
        require(mode == "van_driest" and a_plus == VAN_DRIEST_A_PLUS and finite_scalar(a_plus),
                "native v2 requires wall_damping=van_driest and wall_damping_a_plus=26")
        # The setup dictionary also defines the restart identity.
        damping = {"wall_damping": mode, "wall_damping_a_plus": a_plus}
    for key in ("cs2", "max_cs2", "epsilon"):
        require(finite_scalar(les[key]) and les[key] >= 0, f"invalid native LES {key}")
    require(les["epsilon"] > 0, "invalid native dynamic regularization")
    limits = report["solver_options"]
    for key in ("max_iterations", "pressure_max_iterations"):
        require(type(limits[key]) is int and limits[key] > 0, f"invalid native solver {key}")
    for key in ("relative_tolerance", "absolute_tolerance", "divergence_tolerance",
                "pressure_relative_tolerance", "pressure_absolute_tolerance"):
        require(finite_scalar(limits[key]) and limits[key] >= 0, f"invalid native solver {key}")
    dual = None
    if "native_dual_dy" in report or "native_dual_height" in report:
        dual = field(report, "native_dual_dy", ny)
        expected = np.r_[centers[1]-centers[0], 0.5*(centers[2:]-centers[:-2]), centers[-1]-centers[-2]]
        require(close(dual, expected) and close(dual.sum(), report["native_dual_height"]),
                "invalid VWiS streamwise dual-volume weights")
    return {"nx": nx, "ny": ny, "nz": nz, "lx": report["lx"], "lz": report["lz"],
            "stretch": report["stretch"], "y_face": y.tolist(), "y_center": centers.tolist(),
            "dy": dy.tolist(), "half_height": 1.0, "retau": report["retau"], "nu": report["viscosity"],
            "acceleration": force, "dt": report["dt"], "sample_interval": report["sample_interval"],
            "native_dual_dy": dual.tolist() if dual is not None else None, "time_scheme": report["time_scheme"],
            "nonlinear_solver": report["nonlinear_solver"], "pressure_preconditioner": report["pressure_preconditioner"],
            "solver_options": limits, "les": les, **damping}


def signed_shear(row, setup):
    names = ("bulk_velocity", "wall_shear_lower", "wall_shear_upper",
             "wall_gradient_lower", "wall_gradient_upper")
    require(all(finite_scalar(row[field]) for field in names), "nonfinite native bulk/shear diagnostics")
    walls = np.asarray([row["wall_shear_lower"], row["wall_shear_upper"]], dtype=float)
    gradient = np.asarray([row["wall_gradient_lower"], row["wall_gradient_upper"]])
    require(close(walls, setup["nu"]*gradient) and walls[0] >= 0 and walls[1] <= 0,
            "invalid signed native wall traction")
    return walls


def profile_state(row, setup, walls):
    require(all(finite_scalar(row[key]) for key in ("kinetic_energy", "fluctuation_kinetic_energy")),
            "nonfinite native kinetic energy")
    profile = np.stack([field(row["center"], key, setup["ny"]) for key in CENTER])
    variance, _ = covariance(profile, "native physical sample")
    widths = np.asarray(setup["dy"])
    expected = [weighted(profile[0], widths), 0.5*weighted(profile[3:6].sum(axis=0), widths),
                0.5*weighted(variance.sum(axis=0), widths)]
    require(close(expected, [row["bulk_velocity"], row["kinetic_energy"], row["fluctuation_kinetic_energy"]]),
            "native scalar and physical plane moments disagree")
    require(close(walls, setup["nu"]*2*profile[0, [0, -1]]/widths[[0, -1]]*[1, -1]),
            "native reflected wall traction disagrees with the plane velocity")
    require(np.abs(profile[1]).max() <= 2*setup["solver_options"]["divergence_tolerance"],
            "native wall-normal plane mass flux is inconsistent with divergence tolerance")
    if setup["native_dual_dy"] is not None:
        require(close(weighted(profile[0], np.asarray(setup["native_dual_dy"])),
                      row["native_dual_bulk_velocity"]),
                "native streamwise dual-volume velocity disagrees with the measured profile")
    return profile


def accepted_step(report, setup, row, bdf2):
    step = row["step"]
    expected_scheme = "vwis_bdf2" if bdf2 else "vwis_cn"
    require(row["advance_status"] == "Converged" and row["time_scheme"] == expected_scheme and
            row["time_coefficient"] == (1.5 if bdf2 else 1), f"native step {step}: wrong advance status or scheme")
    options = setup["solver_options"]
    for key in ("iterations", "pressure_iterations", "linear_iterations", "nonlinear_evaluations", "rejected_steps"):
        require(type(row[key]) is int and row[key] >= 0, f"native step {step}: invalid {key}")
    require(row["iterations"] <= options["max_iterations"] and
            row["pressure_iterations"] <= options["pressure_max_iterations"],
            f"native step {step}: iteration budget exceeded")
    for key in ("max_divergence", "max_boundary_flux_error", "pressure_residual_l2",
                "initial_residual_l2", "final_residual_l2", "min_spacing", "cfl_dt"):
        require(finite_scalar(row[key]) and row[key] >= 0, f"native step {step}: nonfinite or negative {key}")
    require(row["min_spacing"] > 0 and row["cfl_dt"] > 0 and
            row["max_divergence"] <= options["divergence_tolerance"] and row["max_boundary_flux_error"] <= 1e-12,
            f"native step {step}: invalid spacing, divergence or wall-normal flux")
    if report["nonlinear_solver"] == "newton_gmres":
        nonlinear_stop = options["absolute_tolerance"] + options["relative_tolerance"]*row["initial_residual_l2"]
        require(row["final_residual_l2"] <= nonlinear_stop*(1+1e-9),
                f"native step {step}: Newton residual exceeds the configured stopping threshold")
    stats = row["les"]
    for key in ("time", "cs2_min", "cs2_max", "eddy_viscosity_min", "eddy_viscosity_max",
                "modeled_dissipation", "boundary_work", "outlet_work", "discrete_work",
                "interior_work", "work_residual"):
        require(finite_scalar(stats[key]), f"native step {step}: invalid LES {key}")
    require(close(stats["time"], row["time"]-report["dt"]) and
            0 <= stats["eddy_viscosity_min"] <= stats["eddy_viscosity_max"] and
            0 <= stats["cs2_min"] <= stats["cs2_max"] and stats["modeled_dissipation"] >= 0,
            f"native step {step}: inconsistent old-endpoint LES snapshot")
    les = setup["les"]
    if les["model"] == "smagorinsky":
        require(close([stats["cs2_min"], stats["cs2_max"]], les["cs2"]),
                f"native step {step}: incorrect Smagorinsky coefficient")
    else:
        require(stats["cs2_max"] <= les["max_cs2"]*(1+1e-12),
                f"native step {step}: dynamic SGS coefficient exceeds its cap")
    work = stats["discrete_work"] - (stats["interior_work"]+stats["boundary_work"])
    scale = max(1, abs(stats["discrete_work"]), abs(stats["interior_work"]))
    require(abs(work) <= 2e-10*scale and close(work, stats["work_residual"], atol=2e-10*scale) and
            close(stats["boundary_work"], 0) and close(stats["outlet_work"], 0),
            f"native step {step}: old-endpoint SGS work budget does not close")
    return stats


def native_momentum(row, setup, walls, previous, older, bdf2):
    step = row["step"]
    dt = setup["dt"]
    value = row["native_dual_bulk_velocity"]
    require(finite_scalar(value), f"native step {step}: invalid dual bulk velocity")
    require(previous is not None and (not bdf2 or older is not None),
            f"native step {step}: missing incoming velocity history")
    previous_value, previous_walls = previous
    if bdf2:
        storage = (1.5*(value-previous_value)-0.5*(previous_value-older[0]))/dt
        time_walls = walls
    else:
        storage = (value-previous_value)/dt
        time_walls = 0.5*(walls+previous_walls)
    wall_rate = float((time_walls[1]-time_walls[0])/sum(setup["native_dual_dy"]))
    force = setup["acceleration"]
    residual = storage-force-wall_rate
    fields = row["native_momentum"]
    for name, expected in (("storage_rate", storage), ("body_acceleration", force),
                           ("wall_rate", wall_rate), ("residual", residual)):
        require(finite_scalar(fields[name]) and close(fields[name], expected, atol=2e-9*force),
                f"native step {step}: independently computed dual momentum {name} disagrees with report")
    require(abs(residual) <= 1e-8*force, f"native step {step}: discrete dual momentum residual does not close")
    return storage, wall_rate, residual


def retained_row(row):
    fields = ("step", "time", "pressure_time", "pressure_linf", "bulk_velocity",
              "native_dual_bulk_velocity", "max_divergence", "max_boundary_flux_error",
              "final_residual_l2", "cfl_dt")
    return {key: row[key] for key in fields if key in row}


def verify_mac_import(source, initial, setup):
    missing = [key for key in MAC_SOURCE_FIELDS + MAC_TRANSFER_ERRORS if key not in source]
    if not missing:
        try:
            mac_source_identity(source)
        except RuntimeError as error:
            raise AuditError(str(error)) from error

    for source_key, native_key in (("mac_bulk_velocity", "bulk_velocity"),
                                   ("mac_kinetic_energy", "kinetic_energy")):
        if source_key in source:
            require(finite_scalar(source[source_key]) and close(initial[native_key], source[source_key]),
                    f"initial native {native_key} disagrees with the source MAC checkpoint")

    if "mac_max_divergence" in source:
        divergence = source["mac_max_divergence"]
        require(finite_scalar(divergence) and 0 <= divergence <= setup["solver_options"]["divergence_tolerance"],
                "source MAC divergence exceeds the native continuity tolerance")

    if "mac_kinetic_energy" in source:
        energy = source["mac_kinetic_energy"]
        minimum = 0.5*source.get("mac_bulk_velocity", initial["bulk_velocity"])**2
        require(energy >= 0 and (energy >= minimum or close(energy, minimum)),
                "nonphysical source MAC kinetic energy")

    return {"verified": not missing, "missing_fields": missing}


def read_native(paths):
    setup = checkpoint = import_evidence = previous_final = previous_profile = None
    previous = older = None
    run_id = None
    rows = []
    provenance = []
    for path in paths:
        report = strict_json(path.read_text(encoding="utf-8"))
        signature = physical_setup(report)
        require(setup is None or signature == setup, f"{path}: incompatible native restart configuration")
        setup = signature
        imported = report["initial_checkpoint"]
        require(isinstance(imported["run_id"], str) and imported["run_id"] and
                type(imported["step"]) is int and imported["step"] >= 0 and
                finite_scalar(imported["dt"]) and imported["dt"] > 0 and
                finite_scalar(imported["time"]) and close(imported["time"], imported["step"]*imported["dt"]),
                f"{path}: invalid source MAC checkpoint provenance")
        require(checkpoint is None or imported == checkpoint, f"{path}: source MAC checkpoint differs across segments")
        checkpoint = imported
        series = report["series"]
        require(isinstance(series, list) and len(series) >= 2, f"{path}: incomplete native series")
        start = report.get("initial_step", series[0]["step"])
        end = report.get("stop_after", report["steps"])
        require(type(start) is int and type(end) is int and type(report["steps"]) is int and 0 <= start < end and
                len(series) == end-start+1 and report["steps"] >= end, f"{path}: invalid segment extent")
        require(report["status"] == ("COMPLETED" if end == report["steps"] else "CHECKPOINTED"),
                f"{path}: segment status disagrees with its endpoint")
        if "run_id" in report or run_id is not None:
            require(isinstance(report.get("run_id"), str) and report["run_id"] and
                    (run_id is None or report["run_id"] == run_id), f"{path}: inconsistent native run identity")
            run_id = report["run_id"]
            require(report["initialization"] == ("mac_checkpoint" if start == 0 else "native_checkpoint"),
                    f"{path}: wrong native restart initialization")
        require((previous_final is None and start == 0) or
                (previous_final is not None and start == previous_final["step"]),
                f"{path}: missing, overlapping or out-of-order native restart segments")
        initial = series[0]
        clock(report, initial, start)
        initial_walls = signed_shear(initial, setup)
        initial_center = profile_state(initial, setup, initial_walls)
        require(0 <= initial["max_divergence"] <= setup["solver_options"]["divergence_tolerance"],
                f"{path}: initial native divergence exceeds its configured tolerance")
        if previous_final is None:
            import_evidence = verify_mac_import(imported, initial, setup)
            rows.append((retained_row(initial), initial_center, initial_walls, None, None))
            previous = (initial.get("native_dual_bulk_velocity"), initial_walls)
        else:
            require(close(initial_center, previous_profile) and
                    close(initial["pressure_linf"], previous_final["pressure_linf"]) and
                    close(initial_walls, previous[1]), f"{path}: restart state differs from incoming final state")

        for step, row in enumerate(series[1:], start+1):
            bdf2 = clock(report, row, step)
            stats = accepted_step(report, setup, row, bdf2)
            walls = signed_shear(row, setup) if "bulk_velocity" in row else None
            profile = profile_state(row, setup, walls) if "center" in row else None
            require(step % setup["sample_interval"] != 0 or profile is not None,
                    f"{path}: missing native profile sample at step {step}")
            momentum = None
            if setup["native_dual_dy"] is not None:
                require(walls is not None, f"{path}: missing per-step native wall traction")
                momentum = native_momentum(row, setup, walls, previous, older, bdf2)
                older, previous = previous, (row["native_dual_bulk_velocity"], walls)
            stats = {name: stats[name] for name in ("modeled_dissipation", "discrete_work", "eddy_viscosity_max")}
            rows.append((retained_row(row), profile, walls, stats, momentum))
        final, previous_profile, final_walls, *_ = rows[-1]
        require(previous_profile is not None, f"{path}: final native endpoint profile is missing")
        previous_final = final
        previous = (final.get("native_dual_bulk_velocity"), final_walls)
        provenance.append({"path": str(path), "sha256": hash_file(path), "start_step": start, "end_step": end,
                           "backend": report["backend"], "native_run_id": report.get("run_id"),
                           "initialization": report.get("initialization"), "restart_file": report.get("restart_file")})
    return setup, checkpoint, rows, provenance, import_evidence


def endpoint_mean(times, values, start, end):
    mean = np.zeros_like(values[0], dtype=float)
    samples = 0
    for i, duration, alpha, counted in sample_overlaps(times, start, end):
        mean += duration*((1-alpha)*values[i]+alpha*values[i+1])
        samples += counted
    return mean/(end-start), samples


def native_statistics(setup, times, centers, wall_times, walls, start, end):
    center, samples = endpoint_mean(times, centers, start, end)
    wall, _ = endpoint_mean(wall_times, walls, start, end)
    return center_wall_statistics(setup, center, wall, wall, samples)


def analyze(paths, dns_directory, start_step=0, n_blocks=8):
    require(n_blocks >= 8 and start_step >= 0, "native audit requires at least eight blocks and a nonnegative start step")
    setup, checkpoint, records, provenance, import_evidence = read_native(paths)
    profile_stride = setup["sample_interval"]
    require(start_step % profile_stride == 0, "native averaging start must align with the global profile cadence")
    selected = [record for record in records if record[0]["step"] >= start_step and
                record[0]["step"] % profile_stride == 0]
    require(len(selected) >= 2 and selected[0][0]["step"] == start_step and all(r[1] is not None for r in selected),
            "incomplete native post-spin-up profile window")
    start, end = selected[0][0]["time"], selected[-1][0]["time"]
    duration = end-start
    force = setup["acceleration"]
    dt = setup["dt"]
    outer_time = setup["half_height"]/math.sqrt(force*setup["half_height"])
    # The verified native clock starts with the imported state. Only native
    # steps preceding the first sampled endpoint contribute to VWiS spinup.
    native_spinup_steps = start_step-records[0][0]["step"]
    native_spinup_outer_times = native_spinup_steps*dt/outer_time
    source_mac_outer_times = checkpoint["time"]/outer_time
    times = [sample[0]["time"] for sample in selected]
    centers = [sample[1] for sample in selected]
    endpoint_records = [r for r in records if start_step <= r[0]["step"] <= selected[-1][0]["step"] and r[2] is not None]
    wall_times = [r[0]["time"] for r in endpoint_records]
    walls = [r[2] for r in endpoint_records]
    stats, physical = native_statistics(setup, times, centers, wall_times, walls, start, end)
    edges = np.linspace(start, end, n_blocks+1)
    blocks = []
    block_profiles = []
    for a, b in zip(edges, edges[1:]):
        block, profile = native_statistics(setup, times, centers, wall_times, walls, float(a), float(b))
        blocks.append({"start_time": float(a), "end_time": float(b), **block})
        block_profiles.append(profile)
    profile_sd = {key: np.std([block[key] for block in block_profiles], axis=0, ddof=1)
                  for key in block_profiles[0]}
    middle = (start+end)/2
    first, _ = native_statistics(setup, times, centers, wall_times, walls, start, middle)
    last, _ = native_statistics(setup, times, centers, wall_times, walls, middle, end)
    split = {key: relative_difference(first[key], last[key]) for key in ("bulk_velocity", "bulk_k_plus_drive")}
    split["peak_minus_uv_plus_drive"] = relative_difference(first["peak_minus_uv_plus_drive"]["value"],
                                                           last["peak_minus_uv_plus_drive"]["value"])

    # Physical volume drives the DNS profiles and Ub. Native momentum is
    # conserved with streamwise dual volumes, which differ on stretched cells.
    physical_storage = (selected[-1][0]["bulk_velocity"]-selected[0][0]["bulk_velocity"])/duration
    physical_wall = -stats["wall_shear_mean"]/setup["half_height"]
    physical_defect = physical_storage-force-physical_wall
    admitted = [record for record in records if start_step < record[0]["step"] <= selected[-1][0]["step"]]
    balances = np.asarray([record[-1] for record in admitted if record[-1] is not None])
    exact = len(balances) == len(admitted)
    guard = {
        "reported_steps_verified": True,
        "positive_bulk_and_wall_drag": stats["bulk_velocity"] > 0 and
            stats["wall_shear_lower"] > 0 and stats["wall_shear_upper"] < 0,
        "transverse_turbulence": min(stats["peak_v_rms_plus_drive"]["value"],
                                     stats["peak_w_rms_plus_drive"]["value"]) > 0.15,
        "resolved_tke_and_shear": stats["bulk_k_plus_drive"] > 0.10 and stats["peak_minus_uv_plus_drive"]["value"] > 0.05,
        "dissipative_sgs": bool(np.mean([record[3]["modeled_dissipation"] for record in admitted]) > 0 and
                                np.mean([record[3]["discrete_work"] for record in admitted]) <= 0),
        "native_momentum_balance": exact or abs(physical_defect) <= 0.02*force,
    }
    production = {
        "verified_mac_source_import": import_evidence["verified"],
        "discrete_native_budget_available": exact,
        "physical_volume_consistency": abs(physical_defect) <= 0.02*force,
        "native_outer_sampling_time": duration/outer_time >= 20,
        "native_spinup_outer_time": native_spinup_outer_times >= MIN_NATIVE_SPINUP_OUTER_TIMES,
        "minimum_block_outer_time": duration/(outer_time*n_blocks) >= 2,
        "minimum_profiles_per_block": min(block["samples"] for block in blocks) >= 16,
        "bulk_split_drift": split["bulk_velocity"] <= 0.02,
        "turbulence_split_drift": max(split["bulk_k_plus_drive"], split["peak_minus_uv_plus_drive"]) <= 0.15,
        "wall_shear_stability": max(abs(stats["wall_shear_lower"]/force-1),
                                    abs(-stats["wall_shear_upper"]/force-1),
                                    stats["wall_shear_asymmetry_over_drive"]) <= 0.05,
    }
    production_ready = all(guard.values()) and all(production.values())
    dns_reference, comparison, table = compare_to_dns(setup, stats, physical, {}, profile_sd, dns_directory)
    numerical_agreement = {
        normalization: comparison["available"] and bool(comparison.get(normalization)) and all(
            target["within_target"] for target in comparison[normalization]["reference_targets"].values()
        )
        for normalization in ("drive", "measured")
    }
    balance_report = {
        "available": exact,
        "method": "stepwise CN/BDF2 storage on native streamwise dual volumes and molecular wall traction",
        "windows": len(admitted),
        "drive": force,
    }
    if exact:
        balance_report.update({
            "mean_scheme_storage": float(balances[:, 0].mean()),
            "mean_wall_rate": float(balances[:, 1].mean()),
            "mean_residual": float(balances[:, 2].mean()),
            "max_abs_residual": float(np.abs(balances[:, 2]).max()),
            "dual_height": sum(setup["native_dual_dy"]),
        })
    return {
        "schema_version": SCHEMA,
        "method": "native_vwis_implicit",
        "configuration": setup,
        "initial_checkpoint": checkpoint,
        "mac_source_import": import_evidence,
        "segments": provenance,
        "guard": {"passed": all(guard.values()), "checks": guard},
        "production_readiness": {"passed": production_ready, "checks": production},
        "dns_agreement": {"passed": production_ready and all(numerical_agreement.values()),
                          "production_required": True, "both_normalizations_required": True,
                          "numerical_targets_passed": numerical_agreement},
        "statistics": stats,
        "sampling": {"start_step": start_step, "last_sample_step": selected[-1][0]["step"],
                     "start_time": start, "end_time": end, "elapsed_time": duration,
                     "sample_outer_times": duration/outer_time,
                     "time_unit": "half_height/u_tau_drive",
                     "native_spinup_steps": native_spinup_steps,
                     "native_spinup_outer_times": native_spinup_outer_times,
                     "minimum_native_spinup_outer_times": MIN_NATIVE_SPINUP_OUTER_TIMES,
                     "source_mac_outer_times": source_mac_outer_times,
                     "first_half": first, "second_half": last, "split_relative_difference": split,
                     "blocks": blocks, "block_dispersion": block_dispersion(blocks),
                     "moments": "physical cell-width weighted, raw endpoints pooled before folding/subtraction"},
        "native_step_diagnostics": {
            "verified_steps": len(admitted),
            "max_divergence": max(record[0]["max_divergence"] for record in admitted),
            "max_boundary_flux_error": max(record[0]["max_boundary_flux_error"] for record in admitted),
            "max_nonlinear_residual_l2": max(record[0]["final_residual_l2"] for record in admitted),
            "max_dt_over_native_cfl_dt": max(dt/record[0]["cfl_dt"] for record in admitted),
            "mean_old_modeled_dissipation": float(np.mean([record[3]["modeled_dissipation"] for record in admitted])),
            "mean_old_sgs_work": float(np.mean([record[3]["discrete_work"] for record in admitted])),
            "max_eddy_viscosity": max(record[3]["eddy_viscosity_max"] for record in admitted),
        },
        "momentum_balance": {
            "discrete_vwis": balance_report,
            "finite_window_face_integral": {
                "available": False,
                "applicable": False,
                "reason": "This diagnostic requires a plane-resolved MAC face flux budget. "
                          "The native VWiS momentum budget covers streamwise dual-volume bulk flow.",
            },
            "physical_volume_estimate": {"storage": float(physical_storage), "drive": force, "wall_rate": physical_wall,
                                         "defect": float(physical_defect), "method": "endpoint wall-stress trapezoid",
                                         "endpoint_count": len(endpoint_records)},
        },
        "dns_reference": dns_reference,
        "dns_comparison": comparison,
    }, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segment", type=Path, action="append", required=True, help="report path in restart order")
    parser.add_argument("--dns-dir", type=Path, required=True)
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiles", type=Path)
    acceptance = parser.add_mutually_exclusive_group()
    acceptance.add_argument("--require-production", action="store_true",
                            help="require native physical and sampling readiness, independent of DNS availability")
    acceptance.add_argument("--require-agreement", action="store_true",
                            help="require production readiness and both DNS normalization comparisons")
    args = parser.parse_args()
    inputs = args.segment + [args.dns_dir/name for name, _, _ in DNS_FILES]
    try:
        check_output_paths(inputs, [args.output] + ([args.profiles] if args.profiles else []))
    except (OSError, ValueError) as error:
        print(f"Native DNS audit rejected destination: {error}", file=sys.stderr)
        return 1
    profile_table = None
    try:
        report, profiles = analyze(args.segment, args.dns_dir, args.start_step, args.blocks)
        if args.profiles and profiles:
            write_csv(args.profiles, profiles)
            profile_table = {"path": str(args.profiles), "sha256": hash_file(args.profiles),
                             "rows": len(profiles), "block_sd_ddof": 1}
        if args.require_agreement:
            passed = report["dns_agreement"]["passed"]
        elif args.require_production:
            passed = report["production_readiness"]["passed"]
        else:
            passed = report["dns_comparison"]["available"] and report["guard"]["passed"]
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        print(f"Native DNS audit rejected input: {error}", file=sys.stderr)
        report = {"schema_version": SCHEMA, "method": "native_vwis_implicit",
                  "guard": {"passed": False, "integrity_error": str(error)}, "dns_comparison": None,
                  "production_readiness": {"passed": False}, "dns_agreement": {"passed": False}}
        passed = False
    report["profile_table"] = profile_table
    try:
        atomic_write(args.output, lambda f: f.write(json.dumps(report, indent=2, allow_nan=False)+"\n"))
    except (OSError, ValueError) as error:
        print(f"Could not write native DNS report: {error}", file=sys.stderr)
        return 1
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
