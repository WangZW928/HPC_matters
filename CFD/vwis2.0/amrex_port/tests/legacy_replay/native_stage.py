#!/usr/bin/env python3
"""Check byte identity and measure intermediate fields on the NASA bump replay."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from audit import PHYSICAL, require, require_cn_report
from bump_channel import ADVANCES, DT, VISCOSITY, signed_net_flux
from native_pressure_increment import COMPENSATION_FIELDS
from taylor_green import read_native

OLD_FACE_FIELDS = {
    "dp_old": "old_pressure_gradient_flux",
    "rhs_old": "old_momentum_rate_flux",
}


def stage_path(directory, field, ti):
    return directory / f"stage-{field}{ti:06d}_0.dat"


def read_stage(directory, shape, ti, field):
    """Return physical cells or I/J/K faces in (k, j, i) order for native ti."""
    path = stage_path(directory, field, ti)
    if field in ("pressure", "phi"):
        return read_native(path, shape)[PHYSICAL]
    raw = read_native(path, shape, 3)
    return (raw[1:-1, 1:-1, :-1, 0], raw[1:-1, :-1, 1:-1, 1], raw[:-1, 1:-1, 1:-1, 2])


def require_identical(candidate, reference):
    require(candidate.read_bytes() == reference.read_bytes(), f"{candidate} differs from {reference}")


def verify_snapshots(trace, reference, shape):
    for name in ("grid.dat", "initial_faces.dat", "bcs.dat", "control.dat",
                 "pfield000000_0.dat", "vfield000000_0.dat", "ufield000000_0.dat",
                 "nvfield000000_0.dat"):
        require_identical(trace / name, reference / name)
    # At ti=0 the restart writer preserves the input files instead of writing
    # the first advance. Phase checks below use the actual ti=0 stage dumps.
    for ti in range(1, ADVANCES):
        for field in "puv":
            name = f"{field}field{ti:06d}_0.dat"
            require_identical(trace / name, reference / name)
        read_native(trace / f"ufield{ti:06d}_0.dat", shape, 3)
        require_identical(stage_path(trace, "pressure", ti), reference / f"pfield{ti:06d}_0.dat")
        require_identical(stage_path(trace, "flux-corrected", ti), reference / f"vfield{ti:06d}_0.dat")


def linf(values):
    return float(np.max(np.abs(values)))


def difference(actual, native, volume=None, *, delta=None):
    if delta is None:
        delta = actual - native
    result = {"linf": linf(delta)}
    if volume is not None:
        # Pressure is defined up to a constant. Keep the raw discrepancy and
        # remove its volume-weighted mean for the gauge-invariant norms.
        mean = np.average(delta, weights=volume)
        result["mean_difference"] = float(mean)
        delta = delta - mean
        native = native - np.average(native, weights=volume)
        result["linf_after_gauge"] = linf(delta)
    weight = volume if volume is not None else 1
    l2 = float(np.sqrt(np.sum(weight * delta**2)))
    normalizer = float(np.sqrt(np.sum(weight * native**2)))
    result["l2"] = l2
    result["relative_l2"] = l2 / normalizer if normalizer > 0 else None
    return result


def candidate_field(row, key, shape):
    values = np.asarray(row[key], dtype=float)
    require(values.shape == (math.prod(shape),) and np.isfinite(values).all(),
            f"invalid shape or nonfinite AMReX {key} at advance {row['step']}")
    return values.reshape(shape)


def candidate_faces(row, prefix, native_faces):
    return tuple(candidate_field(row, f"{prefix}_{axis}", values.shape)
                 for axis, values in zip("ijk", native_faces))


def face_differences(actual, native):
    return {axis: difference(a, n) for axis, a, n in zip("ijk", actual, native)}


def require_flux_sum(expected, actual, context):
    scale = max(float(np.sum(np.abs(expected))), float(np.sum(np.abs(actual))), 1)
    tolerance = 64 * np.finfo(float).eps * scale
    require(abs(np.sum(actual) - np.sum(expected)) <= tolerance, f"{context}: flux sums differ")


def compare_amrex(row, volume, pressure, phi, clipped, repaired, *, phi_delta=None):
    require(phi_delta is not None or not COMPENSATION_FIELDS.intersection(row),
            "compensated pressure increments require native_time.py audit")
    predictor = candidate_faces(row, "predictor_flux", repaired)
    inlet, outlet = predictor[2][[0, -1]]
    raw = candidate_field(row, "outlet_flux_raw", outlet.shape)
    candidate_clipped = candidate_field(row, "outlet_flux_clipped", outlet.shape)
    candidate_outlet = candidate_field(row, "outlet_flux_corrected", outlet.shape)
    step = row["step"]
    expected_clip = raw if step == 1 else np.maximum(raw, 0)
    require(np.array_equal(candidate_clipped, expected_clip), f"AMReX advance {step}: outlet clip differs")
    require(np.array_equal(candidate_outlet, outlet), f"AMReX advance {step}: corrected outlet differs")
    area = row["outlet_area"]
    correction = row["outlet_velocity_correction"]
    inlet_flux = row["inlet_flux"]
    require(np.isfinite([area, correction, inlet_flux]).all() and area > 0,
            f"AMReX advance {step}: invalid outlet repair scalars")
    # Scale mass checks by flux magnitude to accommodate reduction roundoff.
    require_flux_sum(inlet, outlet, f"AMReX advance {step}")
    require_flux_sum(inlet, np.asarray(inlet_flux), f"AMReX advance {step} inlet diagnostic")
    require_flux_sum(np.asarray(area * correction), outlet - candidate_clipped,
                           f"AMReX advance {step} outlet repair diagnostic")
    return {
        "pressure": difference(candidate_field(row, "pressure", pressure.shape), pressure, volume),
        "phi": difference(candidate_field(row, "phi", phi.shape), phi, volume, delta=phi_delta),
        "predictor_repaired": face_differences(predictor, repaired),
        "predictor_net_flux_difference_linf": linf(signed_net_flux(predictor) - signed_net_flux(repaired)),
        "outlet_clipped": difference(candidate_clipped, clipped[2][-1]),
        "outlet_repaired": difference(outlet, repaired[2][-1]),
    }


def boundary_velocity_magnitudes(velocity):
    return {
        "j_low": linf(velocity[1:-1, 0, 1:-1]),
        "j_high": linf(velocity[1:-1, -1, 1:-1]),
        "k_low": linf(velocity[0, 1:-1, 1:-1]),
        "k_high": linf(velocity[-1, 1:-1, 1:-1]),
    }


def stage_series(trace, shape, amrex):
    require(not any(trace.glob("stage-flux-older*.dat")),
            "this midpoint-pressure audit requires CN; use native_time.py for BDF2")
    old_pressure = read_native(trace / "pfield000000_0.dat", shape)[PHYSICAL]
    volume = None
    old_fields = {}
    if amrex is not None:
        require_cn_report(amrex)
        require(amrex["shape"] == list(shape) and amrex["dt"] == DT and
                amrex["viscosity"] == VISCOSITY and amrex["discretization"] == "vwis" and
                amrex["vwis_incremental"] is True and len(amrex["series"]) == ADVANCES,
                "AMReX and native replay metadata differ")
        volume = np.asarray(amrex["volume"], dtype=float).reshape(shape[::-1])
        require(np.isfinite(volume).all() and np.min(volume) > 0, "invalid AMReX cell volumes")
        for field, prefix in OLD_FACE_FIELDS.items():
            present = [f"{prefix}_{axis}" in row for row in amrex["series"] for axis in "ijk"]
            require(all(present) or not any(present),
                    f"AMReX {prefix} must cover all directions and advances")
            old_fields[field] = all(present)

    series = []
    trace_velocity = any(trace.glob("stage-velocity*-old*.dat"))
    for ti in range(ADVANCES):
        pressure = read_stage(trace, shape, ti, "pressure")
        phi = read_stage(trace, shape, ti, "phi")
        require(np.array_equal(pressure, old_pressure + phi), f"native P += Phi failed at ti={ti}")
        old_pressure = pressure
        snes = read_stage(trace, shape, ti, "predictor-snes")
        clipped = read_stage(trace, shape, ti, "predictor-clipped")
        repaired = read_stage(trace, shape, ti, "predictor-repaired")
        corrected = read_stage(trace, shape, ti, "flux-corrected")
        dp_old = read_stage(trace, shape, ti, "dp-old")
        rhs_old = read_stage(trace, shape, ti, "rhs-old")
        inlet, outlet = repaired[2][[0, -1]]
        require_flux_sum(inlet, outlet, f"native ti={ti}")
        require(np.array_equal(repaired[2][[0, -1]], corrected[2][[0, -1]]),
                f"native ti={ti}: projection changed prescribed inlet or outlet flux")
        row = {
            "advance": ti + 1,
            "ti": ti,
            "pressure_linf": linf(pressure),
            "phi_linf": linf(phi),
            "dp_old_linf": max(map(linf, dp_old)),
            "rhs_old_linf": max(map(linf, rhs_old)),
            "repaired_net_flux_linf": linf(signed_net_flux(repaired)),
            "corrected_net_flux_linf": linf(signed_net_flux(corrected)),
            "outlet_snes_to_clipped_linf": linf(clipped[2][-1] - snes[2][-1]),
            "outlet_clipped_to_repaired_linf": linf(repaired[2][-1] - clipped[2][-1]),
        }
        if trace_velocity:
            global_old = read_native(stage_path(trace, "velocity-old", ti), shape, 3)
            local_old = read_native(stage_path(trace, "velocity-local-old", ti), shape, 3)
            row["velocity_old_boundary_linf"] = {
                "global": boundary_velocity_magnitudes(global_old),
                "local": boundary_velocity_magnitudes(local_old),
                "local_minus_global": boundary_velocity_magnitudes(local_old - global_old),
            }
        if amrex is not None:
            candidate = amrex["series"][ti]
            step = ti + 1
            require(candidate["step"] == step and
                    abs(candidate["velocity_time"] - step * DT) < 1e-14 and
                    abs(candidate["pressure_time"] - (step - 0.5) * DT) < 1e-14,
                    f"AMReX advance {step} has misaligned velocity or pressure time")
            amrex_diff = compare_amrex(candidate, volume, pressure, phi, clipped, repaired)
            for field, native in (("dp_old", dp_old), ("rhs_old", rhs_old)):
                if old_fields[field]:
                    faces = candidate_faces(candidate, OLD_FACE_FIELDS[field], native)
                    amrex_diff[field] = face_differences(faces, native)
            row["amrex_difference"] = amrex_diff
        series.append(row)
    return series


def limit(text):
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("limit must be finite and nonnegative")
    return value


def numerical_failures(series, args):
    failures = []
    for row in series:
        advance = row["advance"]
        diff = row["amrex_difference"]
        checks = (
            ("pressure relative L2", diff["pressure"]["relative_l2"], args.pressure_relative_l2_limit),
            ("Phi relative L2", diff["phi"]["relative_l2"], args.phi_relative_l2_limit),
            ("predictor Linf", max(face["linf"] for face in diff["predictor_repaired"].values()),
             args.predictor_linf_limit),
        )
        for field, error, maximum in checks:
            if maximum is not None and (error is None or error > maximum):
                failures.append(f"advance {advance} {field} error {error} exceeds limit {maximum}")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path, help="native stage trace run directory")
    parser.add_argument("--reference", required=True, type=Path,
                        help="uninstrumented native projection-corrected run directory")
    parser.add_argument("--amrex", type=Path, help="incremental VWiS NASA bump JSON report")
    parser.add_argument("--pressure-relative-l2-limit", type=limit,
                        help="per-advance volume-weighted pressure error limit after gauge removal")
    parser.add_argument("--phi-relative-l2-limit", type=limit,
                        help="per-advance volume-weighted Phi error limit after gauge removal")
    parser.add_argument("--predictor-linf-limit", type=limit,
                        help="per-advance absolute predictor flux error limit across all faces")
    args = parser.parse_args()
    if args.amrex is None and any(bound is not None for bound in (
            args.pressure_relative_l2_limit, args.phi_relative_l2_limit, args.predictor_linf_limit)):
        parser.error("numerical limits require --amrex")
    require(args.trace.resolve() != args.reference.resolve(), "trace and reference must be separate runs")
    with (args.reference / "grid.dat").open() as grid:
        require(grid.readline().strip() == "1", "expected a single-block replay grid")
        shape = tuple(int(nodes) - 1 for nodes in grid.readline().split())
        require(len(shape) == 3 and min(shape) > 0, "invalid replay grid shape")
    verify_snapshots(args.trace, args.reference, shape)
    amrex = json.loads(args.amrex.read_text()) if args.amrex else None
    series = stage_series(args.trace, shape, amrex)
    failures = numerical_failures(series, args) if amrex is not None else []
    print(json.dumps({
        "shape": shape,
        "physical_snapshots_byte_identical": 3 * (ADVANCES - 1),
        "pressure_and_flux_stages_byte_identical": 2 * (ADVANCES - 1),
        "numerical_limit_failures": failures,
        "series": series,
    }, indent=2, allow_nan=False))
    if failures:
        parser.exit(1, f"{len(failures)} stage comparisons exceeded numerical limits\n")


if __name__ == "__main__":
    main()
