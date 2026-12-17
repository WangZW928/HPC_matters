#!/usr/bin/env python3
"""Audit accepted channel samples and compare their profiles with Lee–Moser DNS."""

import argparse
import csv
from collections import Counter
import hashlib
import io
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np


SCHEMA = 1
DNS_SOURCE = "https://turbulence.oden.utexas.edu/channel2015/data/"
DNS_DOI = "https://doi.org/10.1017/jfm.2015.268"
DNS_RETAU = 182.088
DNS_RETAU_RELATIVE_TOLERANCE = 0.005
NEAR_WALL_Y_PLUS_MAX = 50.0
DNS_UTAU = 0.0637309
DNS_BULK_PLUS = 1 / DNS_UTAU
DNS_FILES = (
    ("LM_Channel_0180_mean_prof.dat", "a020248f04de754fa85ec6e22a94e0e57cfcb920fede39147dcb8aee420f2a65", 6),
    ("LM_Channel_0180_vel_fluc_prof.dat", "b27326b6e8638f741287f32f366b6f583c4ecb887578a36f3e27be36e9efacdf", 9),
)
CENTER = ("u", "v", "w", "uu", "vv", "ww", "uv")
FACE = ("uv", "viscous", "sgs", "total")
PROFILE = ("U_plus", "u_rms_plus", "v_rms_plus", "w_rms_plus", "minus_uv_plus", "k_plus")
IMMUTABLE = ("run_id", "nx", "ny", "nz", "lx", "lz", "stretch", "retau", "nu", "cs",
             "dt", "spinup", "sample_interval", "seed", "perturbation", "laminar",
             "integrate_budget", "acceleration", "density", "half_height",
             "cfl_limit", "diffusion_limit", "divergence_limit",
             "y_face", "y_center", "dy")


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def close(actual, expected, *, atol=2e-11, rtol=2e-11):
    return np.allclose(actual, expected, atol=atol, rtol=rtol)


def finite_scalar(value):
    return type(value) in (int, float) and math.isfinite(value)


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def object_keys(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key")
    return result


def reject_constant(token):
    raise AuditError(f"invalid JSON numeric constant {token}")


def strict_json(text):
    return json.loads(text, object_pairs_hook=object_keys, parse_constant=reject_constant)


def read_dns(directory):
    arrays = []
    for name, expected_hash, columns in DNS_FILES:
        raw = (directory / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected_hash, f"{name}: DNS SHA256 mismatch")
        data = np.loadtxt(io.BytesIO(raw), comments="%")
        require(data.shape == (96, columns) and np.isfinite(data).all(), f"{name}: malformed DNS profile")
        require((np.diff(data[:, 0]) > 0).all() and 0 <= data[0, 0] < 1e-12 and data[-1, 0] < 1,
                f"{name}: invalid wall distances")
        require(close(data[:, 1], DNS_RETAU * data[:, 0], atol=5e-4, rtol=0),
                f"{name}: y+ inconsistent with nominal Re_tau")
        arrays.append(data)
    mean, stress = arrays
    require(close(mean[:, :2], stress[:, :2], atol=0, rtol=0), "DNS mean and stress grids differ")
    require((stress[:, 2:5] >= 0).all() and (stress[:, 5] <= 0).all(), "DNS Reynolds stress has wrong sign")
    require(close(stress[:, 8], 0.5 * stress[:, 2:5].sum(axis=1)), "DNS TKE disagrees with variances")
    profiles = dict(zip(PROFILE, [mean[:, 2], *np.sqrt(stress[:, 2:5]).T, -stress[:, 5], stress[:, 8]]))
    profiles["native_minus_uv_plus"] = profiles["minus_uv_plus"]
    profiles["viscous_plus"] = mean[:, 3]
    profiles["native_total_plus"] = mean[:, 3] - stress[:, 5]
    require(close(profiles["native_total_plus"], 1 - mean[:, 0], atol=3e-3, rtol=0),
            "DNS mean shear and Reynolds stress do not balance the unit drive")
    y = mean[:, 0].copy()
    # The DNS labels the wall as 1.11e-16 from coordinate roundoff.
    require(mean[0, 2] == 0 and mean[0, 3] == 1, "DNS wall data disagree with no slip and unit shear")
    y[0] = 0
    return y, profiles


def field(obj, key, length):
    values = obj[key]
    require(isinstance(values, list) and len(values) == length and all(map(finite_scalar, values)),
            f"invalid profile field {key}")
    return np.asarray(values, dtype=float)


def columns(obj, keys, length):
    return np.stack([field(obj, key, length) for key in keys])


def config(report):
    require(isinstance(report, dict) and report.get("schema_version") == SCHEMA,
            "unsupported channel report schema")
    for key in ("nx", "ny", "nz", "sample_interval", "seed", "spinup"):
        require(type(report[key]) is int and report[key] >= (0 if key in ("seed", "spinup") else 1),
                f"invalid channel metadata {key}")
    for key in ("lx", "lz", "retau", "nu", "dt", "half_height", "acceleration", "density",
                "cfl_limit", "diffusion_limit", "divergence_limit"):
        require(finite_scalar(report[key]) and report[key] > 0, f"invalid channel metadata {key}")
    for key in ("stretch", "cs", "perturbation"):
        require(finite_scalar(report[key]) and report[key] >= 0, f"invalid channel metadata {key}")
    require(type(report["laminar"]) is bool and report["integrate_budget"] is True,
            "budget integration and explicit laminar metadata are required")
    require(isinstance(report["run_id"], str) and report["run_id"], "missing channel run ID")
    ny = report["ny"]
    require(ny >= 4, "channel grid requires at least four wall-normal cells")
    y = field(report, "y_face", ny+1)
    yc = field(report, "y_center", ny)
    dy = field(report, "dy", ny)
    half = report["half_height"]
    require(close(y[0], 0) and close(y[-1], 2*half) and (dy > 0).all() and close(dy, np.diff(y)) and
            close(yc, 0.5*(y[1:]+y[:-1])) and close(y, 2*half-y[::-1]),
            "inconsistent physical channel geometry")
    drive_stress = report["acceleration"]*half
    require(finite_scalar(drive_stress) and drive_stress > 0, "invalid imposed drive stress scale")
    utau = math.sqrt(drive_stress)
    require(close(report["nu"]*report["retau"], utau*half),
            "viscosity, imposed drive and target friction Reynolds number disagree")
    return {key: report[key] for key in IMMUTABLE}


def covariance(moment, label):
    variance = moment[3:6] - moment[:3]**2
    stress = moment[6] - moment[0]*moment[1]
    tolerance = 2e-11*max(1, float(np.abs(moment).max()))
    require((variance >= -tolerance).all(), f"{label}: negative resolved variance")
    variance = np.maximum(0, variance)
    require((stress**2 <= variance[0]*variance[1] + tolerance).all(),
            f"{label}: inconsistent UV covariance")
    return variance, stress


def face_budget(face, label, drive_stress):
    uv, viscous, sgs, total = face
    require(close(total, viscous+sgs-uv), f"{label}: total shear does not match native flux components")
    require(close(uv[[0, -1]], 0) and close(sgs[[0, -1]], 0),
            f"{label}: nonzero convective or SGS wall flux")
    require(viscous[0] >= -1e-10*drive_stress and viscous[-1] <= 1e-10*drive_stress,
            f"{label}: signed wall shear opposes the prescribed drive")


def read_state(row, setup, label):
    ny = setup["ny"]
    center = columns(row["center"], CENTER, ny)
    face = columns(row["face"], FACE, ny+1)
    dy = np.asarray(setup["dy"])
    weight = dy / (2*setup["half_height"])
    var, _ = covariance(center, label)
    tau_drive = setup["acceleration"]*setup["half_height"]
    face_budget(face, label, tau_drive)
    for key in ("bulk_velocity", "kinetic_energy", "fluctuation_kinetic_energy",
                "wall_shear_lower", "wall_shear_upper", "wall_gradient_lower", "wall_gradient_upper",
                "max_abs_divergence", "l2_divergence", "cfl", "diffusive_cfl",
                "max_abs_wall_normal_velocity", "max_abs_wall_tangential_velocity",
                "max_eddy_viscosity", "mac_kinetic_energy", "friction_velocity", "retau_measured"):
        require(finite_scalar(row[key]), f"{label}: invalid {key}")
    require(close(center[0] @ weight, row["bulk_velocity"]) and
            close(0.5*(center[3:6].sum(axis=0) @ weight), row["kinetic_energy"]) and
            close(0.5*(var.sum(axis=0) @ weight), row["fluctuation_kinetic_energy"]),
            f"{label}: reported scalar moments disagree with the plane profile")
    yc = np.asarray(setup["y_center"])
    rate = np.r_[2*center[0, 0]/dy[0], np.diff(center[0])/np.diff(yc), -2*center[0, -1]/dy[-1]]
    require(close(face[1], setup["nu"]*rate, atol=2e-10*tau_drive),
            f"{label}: native molecular shear disagrees with the plane velocity gradient")
    require(np.abs(center[1]).max() <= 2*setup["half_height"]*setup["divergence_limit"] and
            row["mac_kinetic_energy"] >= row["kinetic_energy"]-2e-10,
            f"{label}: plane normal mass flux or MAC kinetic energy is inconsistent")
    friction = math.sqrt(max(0.0, 0.5*(face[1, 0]-face[1, -1])))
    require(close(friction, row["friction_velocity"]) and
            close(friction*setup["half_height"]/setup["nu"], row["retau_measured"]),
            f"{label}: friction velocity disagrees with wall shear")
    for i, side in ((0, "lower"), (-1, "upper")):
        require(close(row[f"wall_shear_{side}"], face[1, i]) and
                close(row[f"wall_gradient_{side}"]*setup["nu"], face[1, i]),
                f"{label}: wall gradient and native shear disagree")
    for key, limit in (("max_abs_divergence", setup["divergence_limit"]),
                       ("l2_divergence", setup["divergence_limit"]), ("cfl", setup["cfl_limit"]),
                       ("diffusive_cfl", setup["diffusion_limit"]),
                       ("max_abs_wall_normal_velocity", 1e-10*math.sqrt(tau_drive)),
                       ("max_abs_wall_tangential_velocity", 1e-10*math.sqrt(tau_drive)),
                       ("max_eddy_viscosity", math.inf)):
        require(0 <= row[key] <= limit*(1+1e-10), f"{label}: {key} violates the numerical guard")
    return center, face


def read_segments(segments):
    setup = None
    previous = None
    accepted = []
    provenance = []
    final_state = None
    remaining = Counter(sample_file.resolve() for _, sample_file in segments)
    file_cursor = {}
    sample_hashes = {}
    for report_file, sample_file in segments:
        sample_path = sample_file.resolve()
        remaining[sample_path] -= 1
        report = strict_json(report_file.read_text(encoding="utf-8"))
        metadata = config(report)
        require(setup is None or setup == metadata, f"{report_file}: incompatible restart configuration")
        setup = metadata
        require(report["guard_passed"] is True, f"{report_file}: solver guard failed")
        end_step, start_step = report["step"], report["start_step"]
        require(type(start_step) is int and type(end_step) is int and 0 <= start_step <= end_step,
                f"{report_file}: invalid endpoint metadata")
        require(finite_scalar(report["time"]) and close(report["time"], end_step*setup["dt"]),
                f"{report_file}: report endpoint clock disagrees with its step")
        if provenance:
            require(start_step == provenance[-1]["end_step"], f"{report_file}: incomplete restart chain")
        elif start_step > setup["spinup"]:
            raise AuditError("first segment starts after the spin-up anchor")
        require(isinstance(report["backend"], str) and report["backend"], f"{report_file}: invalid backend")
        initial = report["initial"]
        require(initial["kind"] == "initial" and initial["step"] == start_step and
                initial["run_id"] == setup["run_id"] and close(initial["time"], start_step*setup["dt"]),
                f"{report_file}: inconsistent initial state metadata")
        initial_state = read_state(initial, setup, f"{report_file}: initial state")
        if final_state is not None:
            require(all(close(a, b) for a, b in zip(initial_state, final_state)),
                    f"{report_file}: restart state differs from the preceding final state")
        before = len(accepted)
        with sample_file.open(encoding="utf-8") as lines:
            for line_number, line in enumerate(lines, 1):
                if line_number <= file_cursor.get(sample_path, 0):
                    continue
                label = f"{sample_file}:{line_number}"
                row = strict_json(line)
                require(row.get("schema_version") == SCHEMA and row.get("run_id") == setup["run_id"],
                        f"{label}: sample belongs to a different schema or run")
                for key in ("step", "sample_index", "window_steps", "window_start_step"):
                    require(type(row[key]) is int, f"{label}: invalid {key}")
                # The native driver can append multiple restart segments to
                # the same log. A prefix belongs to its own report endpoint.
                if row["step"] > end_step and remaining[sample_path]:
                    break
                index = 0 if previous is None else len(accepted)
                step = setup["spinup"] + index*setup["sample_interval"]
                dt = setup["dt"]
                require(row["step"] == step and row["sample_index"] == index and start_step <= step <= end_step,
                        f"{label}: missing, repeated, or out-of-order sample")
                require(finite_scalar(row["time"]) and close(row["time"], step*dt),
                        f"{label}: sample clock disagrees with its step")
                center, face = read_state(row, setup, label)
                if index == 0:
                    require(row["kind"] == "anchor" and row["window_steps"] == 0 and
                            row["window_start_step"] == step and row["budget"] is None,
                            f"{label}: missing initial storage anchor")
                    accepted.append((step, center, face, None, 0.0))
                else:
                    old_step, old_center = previous[:2]
                    window = step-old_step
                    require(row["kind"] == "sample" and row["window_start_step"] == old_step and
                            row["window_steps"] == window and isinstance(row["budget"], dict),
                            f"{label}: missing or inconsistent stage momentum window")
                    budget = columns(row["budget"], FACE, setup["ny"]+1)
                    force = setup["acceleration"]
                    face_budget(budget, label + " integrated budget", force*setup["half_height"])
                    dy = np.asarray(setup["dy"])
                    storage = (center[0]-old_center[0])/(window*dt)
                    residual = storage-force-np.diff(budget[-1])/dy
                    defect = float(np.abs(residual).max())
                    require(defect <= 2e-8*force, f"{label}: discrete streamwise momentum budget does not close ({defect:g})")
                    accepted.append((step, center, face, budget, defect))
                previous = accepted[-1]
                file_cursor[sample_path] = line_number
                if step == start_step:
                    require(close(center, initial_state[0]) and close(face, initial_state[1]),
                            f"{label}: sample at segment start disagrees with the initial state")
        expected = max(0, 1+(end_step-setup["spinup"])//setup["sample_interval"]) if end_step >= setup["spinup"] else 0
        require(len(accepted) == expected, f"{sample_file}: missing accepted data before the report endpoint")
        require(report["sample_index"] == expected-1 and report["sample_step"] == (accepted[-1][0] if accepted else -1),
                f"{report_file}: inconsistent last-sample metadata")
        final = report["final"]
        require(final["kind"] == "final" and final["step"] == end_step and
                final["run_id"] == setup["run_id"] and close(final["time"], report["time"]),
                f"{report_file}: inconsistent final state metadata")
        final_state = read_state(final, setup, f"{report_file}: final state")
        center, face = final_state
        if expected and end_step == accepted[-1][0]:
            require(close(center, accepted[-1][1]) and close(face, accepted[-1][2]),
                    f"{report_file}: final state disagrees with the terminal sample")
        if sample_path not in sample_hashes:
            sample_hashes[sample_path] = hash_file(sample_file)
        provenance.append({"report": str(report_file), "report_sha256": hash_file(report_file),
                           "samples": str(sample_file), "samples_sha256": sample_hashes[sample_path],
                           "backend": report["backend"], "start_step": start_step, "end_step": end_step,
                           "rows": len(accepted)-before})
    require(len(accepted) > 1, "no complete post-spin-up sample window")
    return setup, accepted, provenance


def fold(values, parity):
    n = (len(values)+1)//2
    return 0.5*(values[:n] + parity*values[-n:][::-1])


def fold_face(values):
    n = (len(values)+1)//2
    return 0.5*(values[:n] - values[-n:][::-1])


def folded_center_mesh(setup):
    ny = setup["ny"]
    n = (ny+1)//2
    widths = np.array(setup["dy"][:n], dtype=float)
    if ny % 2:
        # The central cell contributes its lower half to the folded volume.
        widths[-1] *= 0.5
    return np.asarray(setup["y_center"][:n])/setup["half_height"], widths


def folded_face_mesh(setup):
    n = setup["ny"]//2
    half = setup["half_height"]
    faces = np.asarray(setup["y_face"][:n+1])/half
    widths = np.diff([0, *setup["y_center"][:n], half])
    return faces, widths


def sample_overlaps(times, start, end):
    clock_epsilon = 2e-13*max(1, abs(start), abs(end))
    for index, (a, b) in enumerate(zip(times, times[1:])):
        lo, hi = max(a, start), min(b, end)
        if hi > lo:
            alpha = ((lo-a)+(hi-a))/(2*(b-a))
            yield index, hi-lo, alpha, start + clock_epsilon < b <= end + clock_epsilon


def pool(setup, accepted, start, end):
    """Integrate raw endpoint moments linearly and stage budgets by their windows."""
    dc = np.zeros_like(accepted[0][1])
    df = np.zeros_like(accepted[0][2])
    native = np.zeros_like(df)
    samples = 0
    times = [record[0]*setup["dt"] for record in accepted]
    for index, window, alpha, counted in sample_overlaps(times, start, end):
        left, right = accepted[index:index+2]
        dc += window*((1-alpha)*left[1]+alpha*right[1])
        df += window*((1-alpha)*left[2]+alpha*right[2])
        native += window*right[3]
        samples += counted
    duration = end-start
    return dc/duration, df/duration, native/duration, samples


def peak(y, values):
    index = int(np.argmax(values))
    return {"value": float(values[index]), "y_over_delta": float(y[index])}


def weighted(values, widths):
    return float(values @ widths / widths.sum())


def center_wall_statistics(setup, center, wall_shear, endpoint_wall_shear, samples):
    half = setup["half_height"]
    force = setup["acceleration"]
    udrive = math.sqrt(force*half)
    y, dy = folded_center_mesh(setup)
    n = len(y)
    folded = np.stack([fold(values, -1 if key in ("v", "uv") else 1)
                       for key, values in zip(CENTER, center)])
    var, uv = covariance(folded, "time- and wall-pooled moments")
    physical = dict(zip(PROFILE, [folded[0], *np.sqrt(var), -uv, 0.5*var.sum(axis=0)]))
    full_var, full_uv = covariance(center, "unfolded time-pooled moments")
    tau_lower, tau_upper = float(wall_shear[0]), float(-wall_shear[1])
    measured_tau = 0.5*(tau_lower+tau_upper)
    utau = math.sqrt(measured_tau) if measured_tau > 0 else None
    bulk = weighted(physical["U_plus"], dy)
    lower_bulk = weighted(center[0, :n], dy)
    upper_bulk = weighted(center[0, -n:][::-1], dy)
    lower_tke = weighted(0.5*full_var[:, :n].sum(axis=0), dy)
    upper_tke = weighted(0.5*full_var[:, -n:].sum(axis=0)[::-1], dy)
    minus_uv_lower = -full_uv[:n]/(udrive*udrive)
    minus_uv_upper = full_uv[-n:][::-1]/(udrive*udrive)
    summary = {
        "samples": samples,
        "bulk_velocity": bulk,
        "bulk_plus_drive": bulk/udrive,
        "bulk_plus_measured": bulk/utau if utau else None,
        "bulk_k_plus_drive": weighted(physical["k_plus"], dy)/(udrive*udrive),
        "cf_drive": 2*udrive*udrive/bulk**2 if bulk != 0 else None,
        "cf_measured": 2*measured_tau/bulk**2 if bulk != 0 else None,
        "wall_shear_lower": tau_lower,
        "wall_shear_upper": -tau_upper,
        "wall_shear_mean": measured_tau,
        "wall_shear_endpoint_lower": float(endpoint_wall_shear[0]),
        "wall_shear_endpoint_upper": float(endpoint_wall_shear[1]),
        "u_tau_measured": utau,
        "re_tau_measured": utau*half/setup["nu"] if utau else None,
        "re_tau_lower": math.sqrt(tau_lower)*half/setup["nu"] if tau_lower > 0 else None,
        "re_tau_upper": math.sqrt(tau_upper)*half/setup["nu"] if tau_upper > 0 else None,
        "wall_shear_asymmetry_over_drive": abs(tau_lower-tau_upper)/(force*half),
        "wall_bulk_relative_difference": relative_difference(lower_bulk, upper_bulk),
        "wall_k_relative_difference": relative_difference(lower_tke, upper_tke),
        "wall_minus_uv_peak_relative_difference": relative_difference(float(minus_uv_lower.max()),
                                                                     float(minus_uv_upper.max())),
        "peak_minus_uv_plus_drive": peak(y, physical["minus_uv_plus"]/(udrive*udrive)),
        "peak_v_rms_plus_drive": peak(y, physical["v_rms_plus"]/udrive),
        "peak_w_rms_plus_drive": peak(y, physical["w_rms_plus"]/udrive),
        "peak_abs_unfolded_v_plus_drive": float(np.abs(center[1]).max())/udrive,
    }
    return summary, physical


def statistics(setup, pooled):
    center, endpoint_face, native, samples = pooled
    summary, physical = center_wall_statistics(
        setup, center, native[-1, [0, -1]], endpoint_face[-1, [0, -1]], samples
    )
    half = setup["half_height"]
    force = setup["acceleration"]
    ny = setup["ny"]
    summary["unfolded_midplane_total_shear_plus_drive"] = (
        float(native[-1, ny//2])/(force*half) if ny % 2 == 0 else None
    )
    native_folded = dict(zip(("native_minus_uv_plus", "viscous_plus", "sgs_plus", "native_total_plus"),
                             [fold_face(-native[0]), *map(fold_face, native[1:])]))
    fy, _ = folded_face_mesh(setup)
    native_folded["drive_linear_plus"] = (1-fy)*force*half
    return summary, physical, native_folded


def finite_window_face_integral(setup, first_u, last_u, duration, total_shear):
    """Reconstruct the accepted mean total stress from the endpoint velocities."""
    y_faces = np.asarray(setup["y_face"])
    dy = np.asarray(setup["dy"])
    half = setup["half_height"]
    force = setup["acceleration"]
    tau_drive = force*half
    acceleration = (last_u-first_u)/duration
    bulk_acceleration = weighted(acceleration, dy)
    storage_from_lower_wall = np.r_[0, np.cumsum(dy*acceleration)]

    # On the full channel a wall stress supplies the integration constant.
    # Folding cancels that constant. The folded stress has a centerline
    # zero by symmetry, even when the grid has no physical face there.
    full_height = total_shear[0] + storage_from_lower_wall - force*(y_faces-y_faces[0])
    storage_to_center = -fold_face(storage_from_lower_wall)
    folded_y, _ = folded_face_mesh(setup)
    linear_drive = tau_drive*(1-folded_y)
    folded = linear_drive-storage_to_center
    native_folded = fold_face(total_shear)

    info = {
        "available": True,
        "integration": "Cellwise endpoint dU/dt times physical dy, evaluated on actual wall-normal faces",
        "folded_reconstruction": "Imposed linear stress minus the folded storage integral to the centerline",
        "signed_reconstruction_anchor": "Lower-wall time-mean native total stress",
        "bulk_velocity_start": weighted(first_u, dy),
        "bulk_velocity_end": weighted(last_u, dy),
        "bulk_acceleration_over_drive": bulk_acceleration/force,
        "wall_integrated_storage_plus": float(storage_to_center[0])/tau_drive,
        "peak_abs_integrated_storage_plus": float(np.abs(storage_to_center).max())/tau_drive,
        "peak_abs_folded_closure_plus": float(np.abs(folded-native_folded).max())/tau_drive,
        "peak_abs_signed_closure_plus": float(np.abs(full_height-total_shear).max())/tau_drive,
        "peak_abs_native_departure_from_linear_plus": float(np.abs(native_folded-linear_drive).max())/tau_drive,
    }
    return bulk_acceleration, info, folded, storage_to_center


def relative_difference(left, right):
    average = 0.5*(abs(left)+abs(right))
    return abs(left-right)/average if average else 0.0


def profile_error(y, widths, values, dns_y, reference):
    valid = (y >= dns_y[0]) & (y <= dns_y[-1])
    require(valid.any(), "mesh and DNS do not share any supported wall distances")
    coords, widths, values = y[valid], widths[valid], values[valid]
    dns = np.interp(coords, dns_y, reference)
    err = values-dns
    rms = math.sqrt(weighted(err**2, widths))
    ref_rms = math.sqrt(weighted(dns**2, widths))
    imax = int(np.argmax(np.abs(err)))
    return {
        "dy_weighted_l2": rms,
        "dy_weighted_relative_l2": rms/ref_rms if ref_rms else None,
        "linf": float(abs(err[imax])),
        "linf_y_over_delta": float(coords[imax]),
        "simulation_peak": peak(coords, values),
        "dns_peak": peak(dns_y, reference),
        "dns_peak_on_comparison_grid": peak(coords, dns),
        "peak_value_error": float(values.max()-reference.max()),
        "peak_location_error_y_over_delta": float(coords[np.argmax(values)]-dns_y[np.argmax(reference)]),
        "samples_compared": int(valid.sum()),
        "samples_outside_dns": int((~valid).sum()),
        "covered_width": float(widths.sum()),
    }


def wall_unit_scale(quantity, utau):
    return utau if quantity == "U_plus" or "_rms_" in quantity else utau**2


def near_wall_profile_errors(y, widths, y_plus, profiles, dns_y, dns):
    support = ((y_plus <= NEAR_WALL_Y_PLUS_MAX) & (y >= dns_y[0]) & (y <= dns_y[-1]))
    positions = y[support]
    wall_positions = y_plus[support]
    supported_widths = widths[support]
    errors = {}
    for key, values in profiles.items():
        if positions.size:
            relative_l2 = profile_error(positions, supported_widths, values[support], dns_y, dns[key])[
                "dy_weighted_relative_l2"]
            reason = "Zero DNS reference norm"
        else:
            relative_l2 = None
            reason = "No original center in both the drive y+ window and DNS support"
        errors[key] = {"available": relative_l2 is not None, "dy_weighted_relative_l2": relative_l2}
        if relative_l2 is None:
            errors[key]["reason"] = reason
    return {
        "available": any(profile["available"] for profile in errors.values()),
        "used_in_acceptance": False,
        "y_plus_max": NEAR_WALL_Y_PLUS_MAX,
        "selection": "Original cell centers on common physical DNS support, using full layer widths",
        "point_count": int(positions.size),
        "covered_width": float(supported_widths.sum()),
        "y_over_delta_range": [float(positions[0]), float(positions[-1])] if positions.size else None,
        "y_plus_range": [float(wall_positions[0]), float(wall_positions[-1])] if positions.size else None,
        "profiles": errors,
    }


def drive_shear_reference_norms(y, widths, native, drive_stress, dns_y, dns_shear):
    support = (dns_y[0] <= y) & (y <= dns_y[-1])
    reference = np.interp(y[support], dns_y, dns_shear)
    supported_widths = widths[support]
    reference_rms = math.sqrt(weighted(reference**2, supported_widths))

    def relative_rms(delta):
        return math.sqrt(weighted(delta**2, supported_widths))/reference_rms if reference_rms else None

    total = native["native_total_plus"][support]/drive_stress
    linear = native["drive_linear_plus"][support]/drive_stress
    storage = native["integrated_storage_plus"][support]/drive_stress
    return {
        "norm": "Face-dual-width weighted RMS on DNS support divided by the DNS total-shear RMS",
        "raw_total_vs_dns_relative_l2": relative_rms(total-reference),
        "integrated_storage_relative_l2": relative_rms(storage),
        "native_departure_from_linear_relative_l2": relative_rms(total-linear),
        "dns_departure_from_linear_relative_l2": relative_rms(reference-linear),
    }


def comparisons(setup, summary, physical, native, block_profiles, dns_y, dns):
    half = setup["half_height"]
    yc, dy = folded_center_mesh(setup)
    yf, face_dy = folded_face_mesh(setup)
    result = {}
    rows = []
    for label, utau in (("drive", math.sqrt(setup["acceleration"]*half)), ("measured", summary["u_tau_measured"])):
        if not utau:
            result[label] = None
            continue
        profile_err = {}
        for values, y, widths, groups in ((physical, yc, dy, "center"), (native, yf, face_dy, "face")):
            for key, profile in values.items():
                scale = wall_unit_scale(key, utau)
                wall_units = profile/scale
                sd = block_profiles.get(key)
                sd_plus = sd/scale if sd is not None else [None]*len(y)
                if key in dns:
                    profile_err[key] = profile_error(y, widths, wall_units, dns_y, dns[key])
                for coordinate, width, raw, value, uncertainty in zip(y, widths, profile, wall_units, sd_plus):
                    ref = None
                    if key in dns and dns_y[0] <= coordinate <= dns_y[-1]:
                        ref = float(np.interp(coordinate, dns_y, dns[key]))
                    rows.append({"location": groups, "normalization": label, "quantity": key,
                                 "y_over_delta": float(coordinate), "y_plus": float(coordinate*half*utau/setup["nu"]),
                                 "dy": float(width), "value_physical": float(raw),
                                 "value_plus": float(value), "dns_value_plus": ref,
                                 "block_sd_plus": None if uncertainty is None else float(uncertainty)})
        bulk = summary["bulk_velocity"]/utau
        targets = {"bulk_plus": 0.05, "U_plus": 0.05, "u_rms_plus": 0.15, "v_rms_plus": 0.15,
                   "w_rms_plus": 0.15, "minus_uv_plus": 0.15}
        target_errors = {"bulk_plus": abs(bulk-DNS_BULK_PLUS)/DNS_BULK_PLUS}
        target_errors.update({key: profile_err[key]["dy_weighted_relative_l2"] for key in PROFILE if key in targets})
        result[label] = {"bulk_plus": bulk, "bulk_error_relative": target_errors["bulk_plus"],
                         "cf": 2/(bulk*bulk) if bulk != 0 else None, "profiles": profile_err,
                         "reference_targets": {key: {"relative_target": target,
                                                     "within_target": target_errors[key] is not None
                                                     and target_errors[key] <= target}
                                               for key, target in targets.items()}}
        if label == "drive":
            wall_profiles = {key: physical[key]/wall_unit_scale(key, utau) for key in PROFILE}
            result[label]["near_wall_profile_errors"] = near_wall_profile_errors(
                yc, dy, yc*half*utau/setup["nu"], wall_profiles, dns_y, dns
            )
        if label == "drive" and "integrated_storage_plus" in native:
            result[label]["finite_window_face_integral"] = drive_shear_reference_norms(
                yf, face_dy, native, setup["acceleration"]*half, dns_y, dns["native_total_plus"]
            )
    return result, rows


def block_dispersion(blocks):
    paths = (("bulk_plus_drive",), ("bulk_k_plus_drive",), ("peak_minus_uv_plus_drive", "value"),
             ("wall_shear_lower",), ("wall_shear_upper",), ("re_tau_measured",))
    result = {}
    for path in paths:
        values = np.array([b[path[0]][path[1]] if len(path) == 2 else b[path[0]] for b in blocks])
        if any(value is None for value in values):
            continue
        centered = values-values.mean()
        denominator = centered@centered
        lag = float(centered[1:]@centered[:-1]/denominator) if denominator else None
        result[path[0]] = {"sample_stddev": float(values.std(ddof=1)), "successive_block_lag1": lag,
                           "minimum": float(values.min()), "maximum": float(values.max())}
    return result


def compare_to_dns(setup, summary, physical, native, profile_sd, dns_directory):
    reference = {"source": DNS_SOURCE, "doi": DNS_DOI, "nominal_re_tau": 180, "re_tau": DNS_RETAU,
                 "bulk_plus": DNS_BULK_PLUS, "cf": 2/DNS_BULK_PLUS**2, "grid": [1024, 192, 512],
                 "lx_over_delta": 8*math.pi, "lz_over_delta": 3*math.pi,
                 "profiles": {name: checksum for name, checksum, _ in DNS_FILES},
                 "exact_center_available": False}
    reference["drive_re_tau_relative_difference"] = abs(setup["retau"]/DNS_RETAU-1)
    reference["drive_re_tau_relative_tolerance"] = DNS_RETAU_RELATIVE_TOLERANCE
    try:
        require(reference["drive_re_tau_relative_difference"] <= DNS_RETAU_RELATIVE_TOLERANCE,
                f'imposed Re_tau {setup["retau"]:g} is outside the Lee–Moser {DNS_RETAU:g} comparison range')
        dns_y, dns = read_dns(dns_directory)
        reference["max_y_over_delta"] = float(dns_y[-1])
        comparison, rows = comparisons(setup, summary, physical, native, profile_sd, dns_y, dns)
        comparison["available"] = True
    except (OSError, ValueError) as error:
        comparison, rows = {"available": False, "error": str(error)}, []
    return reference, comparison, rows


def analyze(segments, dns_directory, n_blocks=8):
    require(n_blocks >= 8, "at least eight equal-time blocks are required")
    setup, accepted, provenance = read_segments(segments)
    dt = setup["dt"]
    start, end = accepted[0][0]*dt, accepted[-1][0]*dt
    duration = end-start
    force = setup["acceleration"]
    half = setup["half_height"]
    tau_drive = force*half
    scale_time = half/math.sqrt(tau_drive)
    require(math.isfinite(duration) and duration > 0, "invalid elapsed time for the accepted sample window")
    edges = np.linspace(start, end, n_blocks+1)
    require((np.diff(edges) > 0).all(), "equal-time blocks are unresolved on the sample clock")

    pooled = pool(setup, accepted, start, end)
    summary, physical, native = statistics(setup, pooled)
    blocks = []
    block_profiles = []
    for a, b in zip(edges, edges[1:]):
        block, cell_profile, face_profile = statistics(setup, pool(setup, accepted, float(a), float(b)))
        blocks.append({"start_time": float(a), "end_time": float(b), **block})
        block_profiles.append(dict(cell_profile, **face_profile))
    profile_sd = {key: np.std([block[key] for block in block_profiles], axis=0, ddof=1)
                  for key in block_profiles[0]}
    middle = start+0.5*duration
    first, _, _ = statistics(setup, pool(setup, accepted, start, middle))
    last, _, _ = statistics(setup, pool(setup, accepted, middle, end))
    split = {key: relative_difference(first[key], last[key]) for key in ("bulk_velocity", "bulk_k_plus_drive")}
    split["peak_minus_uv_plus_drive"] = relative_difference(first["peak_minus_uv_plus_drive"]["value"],
                                                           last["peak_minus_uv_plus_drive"]["value"])

    storage, face_integral, reconstructed, integrated_storage = finite_window_face_integral(
        setup, accepted[0][1][0], accepted[-1][1][0], duration, pooled[2][-1]
    )
    native["storage_adjusted_total_plus"] = reconstructed
    native["integrated_storage_plus"] = integrated_storage
    balance = storage-force+summary["wall_shear_mean"]/half
    require(abs(balance) <= 2e-8*force, "time-integrated bulk storage and wall drag do not balance drive")
    guard = {
        "input_not_laminar": not setup["laminar"],
        "enough_samples": len(accepted)-1 >= 2*n_blocks and min(b["samples"] for b in blocks) >= 2,
        "positive_bulk_flow": summary["bulk_velocity"] > 0,
        "positive_wall_drag": summary["wall_shear_lower"] > 0 and summary["wall_shear_upper"] < 0,
        "transverse_fluctuations": min(summary["peak_v_rms_plus_drive"]["value"],
                                      summary["peak_w_rms_plus_drive"]["value"]) > 0.15,
        "resolved_shear": summary["peak_minus_uv_plus_drive"]["value"] > 0.05,
        "resolved_tke": summary["bulk_k_plus_drive"] > 0.10,
        "wall_symmetry": summary["wall_shear_asymmetry_over_drive"] <= 0.25,
        "wall_drag_near_drive": abs(summary["wall_shear_mean"]/tau_drive-1) <= 0.15,
        "bulk_stationarity": split["bulk_velocity"] <= 0.08,
        "turbulence_stationarity": max(split["bulk_k_plus_drive"], split["peak_minus_uv_plus_drive"]) <= 0.50,
    }
    production = {
        "spinup_outer_times": start/scale_time >= 10,
        "sampling_outer_times": duration/scale_time >= 20,
        "block_outer_times": duration/(n_blocks*scale_time) >= 2,
        "samples_per_block": min(b["samples"] for b in blocks) >= 16,
        "bulk_split": split["bulk_velocity"] <= 0.02,
        "turbulence_split": max(split["bulk_k_plus_drive"], split["peak_minus_uv_plus_drive"]) <= 0.15,
        "wall_drive_agreement": max(abs(summary["wall_shear_lower"]/tau_drive-1),
                                    abs(-summary["wall_shear_upper"]/tau_drive-1)) <= 0.05,
        "wall_symmetry": summary["wall_shear_asymmetry_over_drive"] <= 0.05,
    }
    reference, comparison, rows = compare_to_dns(
        setup, summary, physical, native, profile_sd, dns_directory
    )
    production_passed = all(guard.values()) and all(production.values())
    agreement = {
        normalization: bool(comparison.get(normalization)) and all(
            target["within_target"] for target in comparison[normalization]["reference_targets"].values()
        )
        for normalization in ("drive", "measured")
    }
    return {
        "schema_version": SCHEMA,
        "configuration": setup,
        "segments": provenance,
        "momentum_balance": {"bulk_storage": storage, "drive": force,
                             "wall_drag_per_volume": summary["wall_shear_mean"]/half,
                             "bulk_defect": balance, "max_plane_window_defect": max(a[-1] for a in accepted),
                             "finite_window_face_integral": face_integral},
        "sampling": {"anchor_step": accepted[0][0], "last_sample_step": accepted[-1][0],
                     "start_time": start, "end_time": end, "elapsed_time": duration,
                     "spinup_outer_times": start/scale_time, "sample_outer_times": duration/scale_time,
                     "time_unit": "half_height/u_tau_drive",
                     "moments": "uniform xz means, linearly integrated raw endpoint moments, two-wall parity fold before subtraction",
                     "native_stress": "RK-integrated face flux on every accepted window, signed viscous + SGS - UV",
                     "block_uncertainty": "descriptive block dispersion and lag-1 only; blocks are not assumed independent",
                     "split_relative_difference": split, "first_half": first, "second_half": last,
                     "blocks": blocks, "block_dispersion": block_dispersion(blocks)},
        "guard": {"passed": all(guard.values()), "checks": guard},
        "production_readiness": {"passed": production_passed, "checks": production},
        "dns_agreement": {"passed": production_passed and all(agreement.values()),
                          "production_required": True, "both_normalizations_required": True,
                          "numerical_targets_passed": agreement},
        "statistics": summary,
        "dns_reference": reference,
        "dns_comparison": comparison,
    }, rows


def check_output_paths(inputs, destinations):
    def aliases(first, second):
        return first.resolve() == second.resolve() or (
            first.exists() and second.exists() and first.samefile(second)
        )
    for i, destination in enumerate(destinations):
        require(not any(aliases(destination, path) for path in [*inputs, *destinations[:i]]),
                f"{destination}: output overlaps an input or another output")


def atomic_write(path, writer):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as f:
            temporary = Path(f.name)
            writer(f)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def write_csv(path, rows):
    def write(f):
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(path, write)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segment", nargs=2, action="append", required=True, metavar=("REPORT", "SAMPLES"),
                        help="one report and JSONL samples file; repeat in restart order")
    parser.add_argument("--dns-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiles", type=Path)
    parser.add_argument("--blocks", type=int, default=8)
    acceptance = parser.add_mutually_exclusive_group()
    acceptance.add_argument("--require-production", action="store_true",
                            help="gate only on physical sampling readiness, independent of DNS availability")
    acceptance.add_argument("--require-agreement", action="store_true",
                            help="require production readiness and all DNS comparison thresholds")
    args = parser.parse_args()
    segments = [tuple(map(Path, segment)) for segment in args.segment]
    outputs = [args.output] + ([args.profiles] if args.profiles else [])
    inputs = [path for segment in segments for path in segment]
    inputs.extend(args.dns_dir/name for name, _, _ in DNS_FILES)
    try:
        check_output_paths(inputs, outputs)
    except (OSError, ValueError) as error:
        print(f"Channel DNS audit rejected destination: {error}", file=sys.stderr)
        return 1

    profile_table = None
    try:
        report, profiles = analyze(segments, args.dns_dir, args.blocks)
        available = report["dns_comparison"]["available"]
        if not available:
            print(f'DNS comparison unavailable: {report["dns_comparison"]["error"]}', file=sys.stderr)
        if args.profiles and profiles:
            write_csv(args.profiles, profiles)
            profile_table = {"path": str(args.profiles), "sha256": hash_file(args.profiles),
                             "rows": len(profiles), "block_sd_ddof": 1}
        if args.require_agreement:
            passed = report["dns_agreement"]["passed"]
        elif args.require_production:
            passed = report["production_readiness"]["passed"]
        else:
            passed = available and report["guard"]["passed"]
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        print(f"Channel DNS audit rejected input: {error}", file=sys.stderr)
        report = {"schema_version": SCHEMA, "guard": {"passed": False, "integrity_error": str(error)},
                  "production_readiness": {"passed": False}, "dns_agreement": {"passed": False},
                  "dns_comparison": None}
        passed = False
    report["profile_table"] = profile_table
    if args.profiles and profile_table is None and args.profiles.exists():
        print(f"Profile table from an earlier invocation was left intact and is not associated with this audit: "
              f"{args.profiles}", file=sys.stderr)
    try:
        def write_report(f):
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
        atomic_write(args.output, write_report)
    except (OSError, ValueError) as error:
        print(f"Could not write channel DNS audit report: {error}", file=sys.stderr)
        return 1
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
