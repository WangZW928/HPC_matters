#!/usr/bin/env python3
"""Audit the incremental and full-pressure bump channels against native VWiS."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess

import numpy as np

from audit import PHYSICAL, require, require_cn_report
from bump_channel import (
    ADVANCES, DT, VISCOSITY, channel_subset, comparison, face_areas, initial_fields,
    metrics, native_observations, read_amrex_state, read_grid, read_native_state,
    verify_comparison, verify_native_solver, verify_physical,
)
from native_pressure_increment import COMPENSATION_FIELDS
from taylor_green import read_native

# Allow for the independent HYPRE and AMReX solve residuals and backend
# roundoff. The small late-time Phi fields need more relative headroom than
# accumulated pressure. The full-pressure replay keeps its original limits.
PRESSURE_FIELD_RELATIVE_LIMIT = 1e-8
PRESSURE_DROP_RELATIVE_LIMIT = 1e-8
INCREMENT_RELATIVE_LIMIT = 2e-6
VELOCITY_RELATIVE_LIMIT = 1e-9
FLUX_RELATIVE_LIMIT = 1e-9
OUTLET_NATIVE_FLUX_LIMIT = 1e-9
# FormBcs prints the pre-repair total with six digits after the decimal
# in scientific notation. The saved face vectors retain binary precision.
OUTLET_NATIVE_LOG_FLUX_LIMIT = 1e-5
OUTLET_NATIVE_CORRECTION_LIMIT = 1e-8
IDENTITY_LIMIT = 2e-12
TIME_LIMIT = 1e-14
AGREEMENT_LIMITS = {
    "pressure_relative_l2_after_gauge": PRESSURE_FIELD_RELATIVE_LIMIT,
    "pressure_drop_relative_error": PRESSURE_DROP_RELATIVE_LIMIT,
    "velocity_relative_l2": VELOCITY_RELATIVE_LIMIT,
    "flux_relative_l2": FLUX_RELATIVE_LIMIT,
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def linf(values):
    return float(np.max(np.abs(values)))


def gauge(values, volume):
    return values - np.average(values, weights=volume)


def weighted_l2(values, volume):
    return float(np.sqrt(np.sum(volume * values**2)))


def geometry(nodes):
    centers = sum(nodes[k:nodes.shape[0]-1+k, j:nodes.shape[1]-1+j, i:nodes.shape[2]-1+i]
                  for k in (0, 1) for j in (0, 1) for i in (0, 1)) / 8
    # Integrate x·n/3 on the two triangles of each oriented quadrilateral.
    # The volume is independent of either solver's reported metric values.
    volume = np.zeros(centers.shape[:-1])
    for d in range(3):
        axes = (2-d, 2-(d+2)%3, 2-(d+1)%3, 3)
        points = nodes.transpose(axes)
        a, b = points[:, :-1, :-1], points[:, :-1, 1:]
        c, e = points[:, 1:, 1:], points[:, 1:, :-1]
        moment = (np.sum((a+b+c) * np.cross(b-a, c-a), axis=-1) +
                  np.sum((a+c+e) * np.cross(c-a, e-a), axis=-1)) / 18
        volume += np.diff(moment.transpose(np.argsort(axes[:3])), axis=2-d)
    require(np.all(volume > 0), "channel needs positive control volumes")
    station = int(np.argmin(np.abs(centers[..., 2].mean(axis=(1, 2)) - .75)))
    return volume, centers, station


def reference_inputs(reference, nodes, flux, shape):
    for name in ("grid.dat", "initial_faces.dat", "control.dat", "bcs.dat"):
        require((reference / "original" / name).read_bytes() ==
                (reference / "projection-corrected" / name).read_bytes(),
                f"native variants differ in {name}")
    native = reference / "projection-corrected"
    control = dict(line.split(maxsplit=1) for line in (native / "control.dat").read_text().splitlines())
    required = {
        "-i_periodic": 1, "-inlet": 0, "-rstart": 0, "-totalsteps": ADVANCES-1,
        "-ren": 1/VISCOSITY, "-dt": DT, "-second_order": 1,
        "-imm": 0, "-les": 0, "-hdf5": 0, "-write_hdf5": 0, "-read_hdf5": 0, "-tio": 1,
    }
    require(all(float(control.get(key, "nan")) == value for key, value in required.items()),
            "native controls do not describe the fixed unforced channel fixture")
    require((native / "bcs.dat").read_text().split() == "7 7 1 1 5 4".split(),
            "expected native periodic I, no-slip J, inlet 5 and outlet 4")
    grid = np.fromstring((native / "grid.dat").read_text(), sep=" ")
    coordinates = nodes.transpose(3, 0, 1, 2).ravel()
    require(np.array_equal(grid[:4], (1, *(n+1 for n in shape))) and
            np.array_equal(grid[4:], coordinates), "native grid differs from official bump fixture")
    require(np.array_equal(np.fromstring((native / "initial_faces.dat").read_text(), sep=" "),
                           np.concatenate([f.ravel() for f in flux])),
            "native face input differs from the seeded discrete curl")
    initial_pressure = read_native(native / "pfield000000_0.dat", shape)[PHYSICAL]
    require(linf(initial_pressure) == 0, "channel replay must start from zero pressure")
    return native


def native_outlet_log(path):
    pattern = (r"^Time (\d+), Vel correction=(\S+), "
               r"FluxIn=(\S+), FluxOut=(\S+), Area=(\S+)$")
    rows = re.findall(pattern, path.read_text(), flags=re.MULTILINE)
    require(len(rows) == ADVANCES, "missing native type-4 outlet diagnostics")
    report = []
    for file_index, (index, correction, inlet, clipped, area) in enumerate(rows):
        require(int(index) == file_index, "native outlet diagnostics are misaligned")
        values = list(map(float, (correction, inlet, clipped, area)))
        require(np.isfinite(values).all(), "nonfinite native outlet diagnostic")
        report.append(dict(zip(("velocity_correction", "inlet_flux", "clipped_flux", "area"), values)))
    return report


def load_amrex_report(path, shape, volume, incremental):
    report = json.loads(path.read_text())
    require_cn_report(report)
    scheme = "vwis_incremental" if incremental else "full_pressure"
    # Full-pressure reports from the original executable predate the scheme tag.
    require(report.get("pressure_scheme", "full_pressure") == scheme and
            report.get("vwis_incremental", False) is incremental and
            report["discretization"] == "vwis" and report["shape"] == list(shape) and
            report["dt"] == DT and report["viscosity"] == VISCOSITY and
            len(report["series"]) == ADVANCES, f"{path}: unexpected replay metadata")
    reported_volume = np.asarray(report["volume"]).reshape(shape[::-1])
    require(np.allclose(reported_volume, volume, rtol=5e-12, atol=5e-12),
            f"{path}: reported volume differs from the independent fixture volume")
    return report


def check_amrex_advance(row, step, name):
    require(row["step"] == step and abs(row["velocity_time"] - step*DT) < TIME_LIMIT and
            abs(row["pressure_time"] - (step-.5)*DT) < TIME_LIMIT,
            f"{name} step {step}: velocity or midpoint pressure timestamp differs")
    require(0 < row["iterations"] <= 40 and 0 <= row["momentum_defect"] <= 1e-8 and
            0 <= row["divergence"] <= 1e-9 and 0 <= row["boundary_flux_error"] <= 1e-9 and
            0 <= row["wall_trace_linf"] <= 1e-12, f"{name} step {step}: advance failed")


def differences(state, native, physical, native_physical, volume, station):
    errors = comparison(state, native, volume, station)
    native_drop = native_physical["inlet_minus_outlet_pressure"]
    require(native_drop > 0.1, "insufficient native pressure drop for relative comparison")
    errors["pressure_drop_relative_error"] = (
        abs(physical["inlet_minus_outlet_pressure"] - native_drop) / native_drop)
    pressure_error = gauge(state[1]-native[1], volume)
    energy = volume * pressure_error**2
    errors["outlet_face_flux_linf"] = linf(state[2][2][-1]-native[2][2][-1])
    errors["pressure_outlet_plane_linf_after_gauge"] = linf(pressure_error[-1])
    errors["pressure_interior_volume_l2_after_gauge"] = float(np.sqrt(energy[:-3].sum()))
    total = energy.sum()
    errors["pressure_first_three_planes_squared_error_fraction"] = (
        float(energy[:3].sum()/total) if total else 0.0)
    errors["pressure_last_three_planes_squared_error_fraction"] = (
        float(energy[-3:].sum()/total) if total else 0.0)
    return errors


def advancement_identities(row, state, previous_pressure, volume, areas, initial_flux, step):
    require(not COMPENSATION_FIELDS.intersection(row),
            "compensated pressure increments require native_time.py audit")
    pressure = state[1]
    flux = state[2]
    phi = np.asarray(row["phi"]).reshape(volume.shape)
    predictor = [np.asarray(row[f"predictor_flux_{d}"]).reshape(f.shape)
                 for d, f in zip("ijk", flux)]
    exit_area = np.linalg.norm(areas[2][-1], axis=-1)
    raw, clipped, corrected = (np.asarray(row[f"outlet_flux_{stage}"]).reshape(exit_area.shape)
                               for stage in ("raw", "clipped", "corrected"))
    inlet = row["inlet_flux"]
    correction = row["outlet_velocity_correction"]
    require(all(np.isfinite(a).all() for a in (phi, *predictor, raw, clipped, corrected)) and
            np.isfinite([inlet, correction, row["outlet_area"]]).all(),
            f"incremental step {step}: nonfinite stage diagnostics")
    residual = pressure - previous_pressure - phi
    errors = {
        "pressure_update_linf": linf(residual),
        "pressure_update_linf_after_gauge": linf(gauge(residual, volume)),
        "pressure_volume_mean": float(np.average(pressure, weights=volume)),
        "increment_volume_mean": float(np.average(phi, weights=volume)),
        "outlet_clipping_linf": linf(clipped - (raw if step == 1 else np.maximum(raw, 0))),
        "outlet_startup_linf": linf(raw-initial_flux[2][-1]) if step == 1 else 0.0,
        "outlet_area_error": abs(row["outlet_area"]-exit_area.sum()),
        "inlet_flux_error": abs(inlet-initial_flux[2][0].sum()),
        "outlet_correction_error": abs(correction-(inlet-clipped.sum())/exit_area.sum()),
        "outlet_uniform_correction_linf": linf(corrected-clipped-correction*exit_area),
        "outlet_predictor_linf": linf(predictor[2][-1]-corrected),
        "outlet_balance_error": abs(corrected.sum()-inlet),
        "inlet_profile_linf": linf(flux[2][0]-initial_flux[2][0]),
        "periodic_seam_linf": linf(flux[0][..., 0]-flux[0][..., -1]),
        "predictor_wall_flux_linf": linf(predictor[1][:, [0, -1]]),
        "projection_normal_boundary_change_linf": max(
            linf(predictor[1][:, [0, -1]]-flux[1][:, [0, -1]]),
            linf(predictor[2][[0, -1]]-flux[2][[0, -1]])),
    }
    # Pressure gauges are free. Check the accumulated update in the chosen
    # volume gauge and retain the raw residual to expose shifts in the report.
    gauge_dependent = {"pressure_update_linf", "pressure_volume_mean", "increment_volume_mean"}
    problems = [f"incremental step {step}: {name} = {value:.6g}"
                for name, value in errors.items()
                if name not in gauge_dependent and value > IDENTITY_LIMIT]
    return phi, (raw, clipped, corrected), errors, problems


def outlet_comparison(row, native_log, candidate, native, area, step):
    raw, clipped, corrected = candidate
    native_correction = native_log["velocity_correction"]
    errors = {
        "raw_face_flux_min": float(raw.min()),
        "raw_negative_faces": int(np.count_nonzero(raw < 0)),
        "reported_velocity_correction": row["outlet_velocity_correction"],
        "native_velocity_correction": native_correction,
        "velocity_correction_absolute_error": abs(row["outlet_velocity_correction"]-native_correction),
        "clipped_total_absolute_error": abs(float(clipped.sum())-native_log["clipped_flux"]),
        "native_reported_clipped_total": native_log["clipped_flux"],
    }
    if native is not None:
        native_corrected = native[2][2][-1]
        # Type 4 keeps the physical outlet face unchanged in projection.
        # No IBM faces exist, so the postprojection outlet equals the
        # clipped predictor plus FormBcs' single area-weighted correction.
        native_clipped = native_corrected-native_correction*area
        errors["corrected_native_flux_linf"] = linf(corrected-native_corrected)
        errors["clipped_native_flux_linf"] = linf(clipped-native_clipped)
        positive = native_clipped > 0
        errors["native_positive_clipped_faces"] = int(np.count_nonzero(positive))
        if positive.any():
            # The extrapolated raw and clipped values coincide on native
            # outgoing faces. The saved snapshot cannot recover backflow.
            errors["raw_native_outgoing_flux_linf"] = linf(raw[positive]-native_clipped[positive])
    require(abs(native_log["inlet_flux"]-5) < 1e-8 and
            abs(native_log["area"]-area.sum()) < 1e-6,
            f"native step {step}: inconsistent type-4 outlet information")
    problems = []
    if errors["velocity_correction_absolute_error"] > OUTLET_NATIVE_CORRECTION_LIMIT:
        problems.append(f"incremental step {step}: native outlet velocity correction differs")
    if errors["clipped_total_absolute_error"] > OUTLET_NATIVE_LOG_FLUX_LIMIT or any(
            errors.get(key, 0.0) > OUTLET_NATIVE_FLUX_LIMIT
            for key in ("corrected_native_flux_linf", "clipped_native_flux_linf",
                        "raw_native_outgoing_flux_linf")):
        problems.append(f"incremental step {step}: native outlet flux differs")
    return errors, problems


def pressure_increment_error(phi, native_phi, volume, step):
    ref = gauge(native_phi, volume)
    error = gauge(phi-native_phi, volume)
    ref_norm = weighted_l2(ref, volume)
    require(ref_norm > 1e-8, f"native step {step}: pressure increment is trivial")
    return {
        "relative_l2_after_gauge": weighted_l2(error, volume)/ref_norm,
        "native_l2_after_gauge": ref_norm,
        "native_comparison_linf_after_gauge": linf(error),
    }


def run_candidate(opts, native):
    output = opts.work / "incremental.json"
    command = [*shlex.split(opts.launcher), str(opts.amrex.resolve()),
               f"grid={native/'grid.dat'}", f"initial_faces={native/'initial_faces.dat'}",
               f"report={output}", f"dt={DT}", f"viscosity={VISCOSITY}", f"steps={ADVANCES}",
               f"box_size={opts.box_size}", "vwis_stencil=1", "vwis_incremental=1"]
    with (opts.work / "incremental.log").open("x") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path,
                        help="artifact directory from the paired bump_channel.py replay")
    parser.add_argument("--full-pressure-report", type=Path,
                        help="full-pressure AMReX report (default: REFERENCE/amrex.json)")
    candidate = parser.add_mutually_exclusive_group(required=True)
    candidate.add_argument("--amrex", type=Path, help="run this avwis_nasa_bump_channel")
    candidate.add_argument("--incremental-report", type=Path, help="audit a completed AMReX run")
    parser.add_argument("--launcher", default="", help='optional AMReX launcher, e.g. "mpiexec -n 2"')
    parser.add_argument("--box-size", type=int, default=16, help="AMReX box size when running the executable")
    parser.add_argument("--work", required=True, type=Path, help="new audit output directory")
    opts = parser.parse_args()
    opts.reference = opts.reference.resolve()
    opts.work = opts.work.resolve()
    opts.work.mkdir(parents=True, exist_ok=False)
    print(f"Incremental pressure audit artifacts: {opts.work}", flush=True)

    nodes = channel_subset(read_grid(opts.grid))
    shape = tuple(n-1 for n in nodes.shape[:-1][::-1])
    volume, centers, station = geometry(nodes)
    areas = face_areas(nodes)
    face_shapes = [a.shape[:3] for a in areas]
    section_area = np.linalg.norm(areas[2][[0, -1]], axis=-1)
    seed_flux, seed_velocity = initial_fields(nodes, areas)
    native = reference_inputs(opts.reference, nodes, seed_flux, shape)
    source_audit = json.loads((opts.reference / "audit.json").read_text())
    require(source_audit["status"] == "PASS" and source_audit["grid_sha256"] == sha256(opts.grid)
            and source_audit["paired_grid_sha256"] == sha256(native / "grid.dat")
            and source_audit["initial_faces_sha256"] == sha256(native / "initial_faces.dat"),
            "reference provenance does not match the paired bump-channel audit")
    native_log = native / "original.log"
    corrected = native_observations(native_log)
    uncorrected = native_observations(opts.reference / "original" / "original.log")
    original_projection_defect = uncorrected[0]["maxdiv"] > 1e-9
    problems = [problem for entry in corrected for problem in verify_native_solver(entry)]
    if not original_projection_defect:
        problems.append("unchanged native run did not reproduce the projection defect")
    native_outlets = native_outlet_log(native_log)

    old_path = opts.full_pressure_report or opts.reference / "amrex.json"
    new_path = opts.incremental_report or run_candidate(opts, native)
    old = load_amrex_report(old_path, shape, volume, incremental=False)
    new = load_amrex_report(new_path, shape, volume, incremental=True)
    require(old["metric_fingerprint"] == new["metric_fingerprint"],
            "full-pressure and incremental runs used different grid metrics")

    previous_p = np.zeros_like(volume)
    previous_native_p = None
    history = []
    for step, (old_row, new_row) in enumerate(zip(old["series"], new["series"]), start=1):
        check_amrex_advance(old_row, step, "full pressure")
        check_amrex_advance(new_row, step, "incremental")
        full = read_amrex_state(old_row, shape, face_shapes)
        inc = read_amrex_state(new_row, shape, face_shapes)
        full_physical = metrics(full, volume, section_area, centers, station, seed_velocity)
        inc_physical = metrics(inc, volume, section_area, centers, station, seed_velocity)
        problems.extend(verify_physical("full pressure", step, full_physical))
        problems.extend(verify_physical("incremental", step, inc_physical))
        phi, exit_faces, identities, failures = advancement_identities(
            new_row, inc, previous_p, volume, areas, seed_flux, step)
        problems.extend(failures)
        previous_p = inc[1]
        native_state = read_native_state(native, shape, step) if step > 1 else None
        outlet, failures = outlet_comparison(new_row, native_outlets[step-1], exit_faces,
                                            native_state, section_area[-1], step)
        problems.extend(failures)
        entry = {
            "advance": step,
            "velocity_time": new_row["velocity_time"],
            "incremental_pressure_time": new_row["pressure_time"],
            "full_pressure_time": old_row["pressure_time"],
            "incremental": inc_physical,
            "full_pressure": full_physical,
            "incremental_identities": identities,
            "outlet": outlet,
        }
        history.append(entry)
        if native_state is None:
            continue
        native_physical = metrics(native_state, volume, section_area, centers, station, seed_velocity)
        problems.extend(verify_physical("projection-corrected native", step, native_physical))
        full_error = differences(full, native_state, full_physical, native_physical, volume, station)
        inc_error = differences(inc, native_state, inc_physical, native_physical, volume, station)
        problems.extend(verify_comparison(step, native_physical, full_error))
        for name, limit in AGREEMENT_LIMITS.items():
            if inc_error[name] > limit:
                problems.append(f"incremental step {step}: {name} = {inc_error[name]:.6g} exceeds {limit:g}")
        entry.update({
            "native_file_index": step-1,
            "native_outer_loop_time": (step-1)*DT,
            # main.C writes after the solve and clock advance. The midpoint
            # pressure drives Crank–Nicolson momentum (getTimeCoeff() == 1).
            "native_velocity_time": step*DT,
            "native_pressure_time": (step-.5)*DT,
            "native_projection_corrected": native_physical,
            "full_pressure_difference": full_error,
            "incremental_difference": inc_error,
        })
        if previous_native_p is not None:
            # UpdatePressure adds Phi to P before writing P. The initial
            # restart file is a seed, because WriteData skips iteration zero.
            error = pressure_increment_error(phi, native_state[1]-previous_native_p, volume, step)
            entry["native_increment_difference"] = error
            if error["relative_l2_after_gauge"] > INCREMENT_RELATIVE_LIMIT:
                problems.append(f"incremental step {step}: native pressure increment differs")
        previous_native_p = native_state[1]

    paired = history[1:]
    worst = {mode: {name: max(entry[f"{mode}_difference"][name] for entry in paired)
                    for name in AGREEMENT_LIMITS}
             for mode in ("full_pressure", "incremental")}
    for name in ("pressure_relative_l2_after_gauge", "pressure_drop_relative_error"):
        if worst["incremental"][name] >= worst["full_pressure"][name]:
            problems.append(f"incremental worst {name} did not improve on full pressure")
    report = {
        "status": "FAIL" if problems else "PASS",
        "errors": problems,
        "shape": shape,
        "dt": DT,
        "viscosity": VISCOSITY,
        "reference": str(opts.reference),
        "native_pressure_output_advances": list(range(2, ADVANCES+1)),
        "native_reconstructed_increment_advances": list(range(3, ADVANCES+1)),
        "native_source_sha256": source_audit["native_source_sha256"],
        "native_original_expected_projection_defect": original_projection_defect,
        "native_corrected_solver": corrected,
        "grid_sha256": sha256(opts.grid),
        "paired_grid_sha256": sha256(native / "grid.dat"),
        "initial_faces_sha256": sha256(native / "initial_faces.dat"),
        "native_control_sha256": sha256(native / "control.dat"),
        "native_bc_sha256": sha256(native / "bcs.dat"),
        "metric_fingerprint": new["metric_fingerprint"],
        "full_pressure_report": str(old_path.resolve()),
        "full_pressure_report_sha256": sha256(old_path),
        "incremental_report": str(new_path.resolve()),
        "incremental_report_sha256": sha256(new_path),
        "incremental_limits": {**AGREEMENT_LIMITS, "native_increment_relative_l2_after_gauge":
                               INCREMENT_RELATIVE_LIMIT, "native_outlet_flux_linf":
                               OUTLET_NATIVE_FLUX_LIMIT, "native_outlet_logged_total_absolute_error":
                               OUTLET_NATIVE_LOG_FLUX_LIMIT, "native_outlet_correction_absolute_error":
                               OUTLET_NATIVE_CORRECTION_LIMIT, "identity_linf": IDENTITY_LIMIT},
        "worst_native_disagreement": worst,
        "series": history,
    }
    summary = opts.work / "pressure_audit.json"
    summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    require(not problems, f"incremental pressure audit failed; see {summary}")


if __name__ == "__main__":
    main()
