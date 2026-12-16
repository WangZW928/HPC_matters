#!/usr/bin/env python3
"""Compare complete NASA native archives with AMReX compact scalars and snapshots."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from audit import require
from bump_channel import comparison, metrics, read_amrex_state
from bump_channel_full_state import linf, load_inputs, write_json
from native_pressure_increment import COMPENSATION_FIELDS
import native_time as nt


SCALAR_LIMITS = {
    "kinetic_energy_relative_error": nt.FIELD_LIMITS["velocity_relative_l2"],
    "max_speed_relative_error": nt.FIELD_LIMITS["velocity_relative_l2"],
    "section_flux_relative_linf": nt.FIELD_LIMITS["flux_relative_l2"],
    "pressure_drop_relative_error": nt.FIELD_LIMITS["pressure_drop_relative_error"],
    "cfl_dt_relative_error": nt.CFL_DT_RELATIVE_LIMIT,
}


def scalar_differences(reference, row, volume, section_areas):
    u, pressure, flux, _ = reference
    speed_squared = np.einsum("...i,...i->...", u, u)
    sections = flux[2].sum(axis=(1, 2))
    pressure_drop = np.average(pressure[0], weights=section_areas[0]) - np.average(
        pressure[-1], weights=section_areas[1])
    values = {
        "kinetic_energy_relative_error": (0.5 * np.sum(volume * speed_squared), row["kinetic_energy"]),
        "max_speed_relative_error": (np.sqrt(speed_squared.max()), row["max_speed"]),
        "pressure_drop_relative_error": (pressure_drop, row["pressure_drop"]),
    }
    candidate_sections = np.asarray(row["section_flux"])
    require(candidate_sections.shape == sections.shape and np.isfinite(candidate_sections).all(),
            f"advance {row['step']}: invalid compact section flows")
    section = int(np.argmax(np.abs(candidate_sections - sections)))
    values["section_flux_relative_linf"] = sections[section], candidate_sections[section]
    errors = {}
    for key, (native, amrex) in values.items():
        normalizer = abs(float(sections[0] if key == "section_flux_relative_linf" else native))
        require(normalizer > 0 and all(math.isfinite(x) for x in (normalizer, native, amrex)),
                f"advance {row['step']}: invalid scalar comparison for {key}")
        error = abs(float(amrex) - float(native))
        errors[key] = {"value": error / normalizer, "absolute_error": error, "normalizer": normalizer,
                       "native": float(native), "amrex": float(amrex), "advance": row["step"]}
    errors["section_flux_relative_linf"]["section_k"] = section
    return errors


def compare_trajectory(directory, config, data, report, checked_steps):
    initial_flux, initial_velocity, volume, centers, station, section_areas = data
    shape = volume.shape[::-1]
    face_shapes = [f.shape for f in initial_flux]
    snapshots = report["snapshots"]
    require("les" not in report["series"][0] and all("les" not in snapshot for snapshot in snapshots),
            "unexpected LES data in compact initial state or snapshots")
    require(not COMPENSATION_FIELDS.intersection(report["series"][0]) and
            all(not COMPENSATION_FIELDS.intersection(snapshot) for snapshot in snapshots),
            "unexpected compensated pressure fields in compact initial state or snapshots")
    require(checked_steps and checked_steps[0] == 0 and
            [snapshot["step"] for snapshot in snapshots] == checked_steps,
            "compact snapshot coverage differs from the fully audited series")
    rows = report["series"]
    first_spacing = rows[1]["min_spacing"]
    initial = {**snapshots[0], "wall_trace_linf": rows[0]["wall_trace_linf"]}
    u, p, flux, _ = read_amrex_state(initial, shape, face_shapes)
    require(linf(u - initial_velocity) < 1e-10 and linf(p) < 1e-12 and
            max(linf(a - b) for a, b in zip(flux, initial_flux)) < 1e-13,
            "AMReX initial snapshot differs from the archived NASA seed")
    problems = []
    pairs = []
    scalar_maxima = {}
    snapshots_at_step = {snapshot["step"]: snapshot for snapshot in snapshots[1:]}
    dt = config["dt"]

    def measure(state):
        return metrics(state, volume, section_areas, centers, station, initial_velocity)

    for step, row in enumerate(rows[1:], start=1):
        native_row = config["series"][step - 1]
        require(row["step"] == native_row["advance"] == step and native_row["ti"] == step - 1 and
                row["time_scheme"] == native_row["time_scheme"] and
                row["time_coefficient"] == native_row["coefficient"] and
                all(abs(row[key] - native_row[key]) <= 1e-11 * max(abs(native_row[key]), dt)
                    for key in ("velocity_time", "pressure_time")),
                f"advance {step}: AMReX and native accepted times or time scheme differ")
        cfl = nt.compare_cfl(native_row, row, first_spacing, problems)
        reference = nt.archived_state(directory, shape, step)
        errors = scalar_differences(reference, row, volume, section_areas)
        for key, result in errors.items():
            value, limit = result["value"], SCALAR_LIMITS[key]
            require(math.isfinite(value), f"advance {step}: nonfinite scalar difference for {key}")
            if value > limit:
                problems.append(f"advance {step}: scalar {key}={value} exceeds {limit:g}")
        errors["cfl_dt_relative_error"] = cfl
        for key, result in errors.items():
            if key not in scalar_maxima or result["value"] > scalar_maxima[key]["value"]:
                scalar_maxima[key] = result

        snapshot = snapshots_at_step.get(step)
        if snapshot is None:
            continue
        require(all(snapshot[key] == row[key] for key in ("velocity_time", "pressure_time")),
                f"snapshot {step}: saved field and compact scalar clocks differ")
        candidate = read_amrex_state({**snapshot, "wall_trace_linf": row["wall_trace_linf"]}, shape, face_shapes)
        amrex_physics = measure(candidate)
        native_physics = measure(reference)
        problems.extend(nt.verify_conservation("native", step, native_physics))
        if (linf(reference[2][2][0] - initial_flux[2][0]) > 1e-12 or
                linf(reference[2][0][..., 0] - reference[2][0][..., -1]) > 1e-12):
            problems.append(f"native advance {step}: inlet or periodic seam differs")
        errors = comparison(candidate, reference, volume, station)
        native_drop = native_physics["inlet_minus_outlet_pressure"]
        amrex_drop = amrex_physics["inlet_minus_outlet_pressure"]
        drop_error = abs(amrex_drop - native_drop)
        errors["pressure_drop_absolute_error"] = drop_error
        errors["pressure_drop_relative_error"] = drop_error / abs(native_drop) if native_drop else None
        for key, limit in nt.FIELD_LIMITS.items():
            if errors[key] is None or not 0 <= errors[key] <= limit:
                problems.append(f"snapshot {step}: {key}={errors[key]} exceeds {limit:g}")
        pairs.append({
            "advance": step, "native_ti": step - 1, "time_scheme": row["time_scheme"],
            "time_coefficient": row["time_coefficient"], "native_velocity_time": native_row["velocity_time"],
            "native_pressure_time": native_row["pressure_time"], "amrex_velocity_time": row["velocity_time"],
            "amrex_pressure_time": row["pressure_time"], "native_pressure_drop": native_drop,
            "amrex_pressure_drop": amrex_drop, "difference": errors,
        })
    return pairs, scalar_maxima, problems


def audit_snapshots(args):
    archive_hash = nt.sha256(args.work / "native.json")
    config, data = nt.load_archive(args.work)
    require(nt.sha256(args.work / "native.json") == archive_hash, "native manifest changed during validation")
    require("les" not in config, "LES archives require native_time.py audit with complete fields")

    # The compact-series checker lives next to this directory in the full test tree.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from vwis_time_series_audit import audit as audit_compact

    require(config["dataset"] == "full_nasa" and config["zero_padded_restart"] is False,
            "expected the physical restart of a complete NASA native archive")
    inputs = load_inputs(args.inputs)
    require(inputs["nasa_grid_sha256"] == config["nasa_source_sha256"] and
            inputs["grid_sha256"] == config["seed_sha256"]["grid.dat"] and
            inputs["initial_faces_sha256"] == config["seed_sha256"]["initial_faces.dat"],
            "prepared NASA geometry or initial face flux differs from the native archive")

    expected = SimpleNamespace(inputs=args.inputs, report=args.report, scheme=config["time_scheme"],
                               solver=nt.CANDIDATE_SOLVER, steps=config["advances"], dt=config["dt"],
                               ranks=args.ranks, backend=args.backend,
                               expect_zero_outlet_corners=config["zero_padded_outlet_corners"])
    audited = audit_compact(expected)
    payload = args.report.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == audited["report_sha256"],
            "compact report changed after complete time-series validation")
    report = json.loads(payload)
    del payload
    # Compact reports contain an initial state row. Apply the shared native
    # replay header and tolerance gates to the accepted advances.
    nt.validate_candidate({**report, "series": report["series"][1:]}, config, data[2], args.backend, args.ranks,
                          compact=True)
    pairs, scalar_maxima, problems = compare_trajectory(
        args.work / "native", config, data, report, audited["checked_snapshots"])
    maxima = {}
    for key in nt.FIELD_LIMITS:
        available = [pair for pair in pairs if pair["difference"][key] is not None]
        if available:
            worst = max(available, key=lambda pair: pair["difference"][key])
            maxima[key] = {"value": worst["difference"][key], "advance": worst["advance"]}
    compensated_steps = [row["step"] for row in report["series"][1:] if row.get("pressure_compensated_increment")]
    result = {
        "passed": not problems, "problems": problems, "comparison_scope": "compact_physical_snapshots",
        "predictor_fields_available": False, "native_archive": str(args.work), "native_archive_sha256": archive_hash,
        "native_nonlinear_solver": nt.NATIVE_SOLVER, "native_project_neumann_rhs": config["project_neumann_rhs"],
        "amrex_nonlinear_solver": nt.CANDIDATE_SOLVER, "time_scheme": config["time_scheme"],
        "dt": config["dt"], "advances": config["advances"], "shape": config["shape"],
        "zero_padded_restart": config["zero_padded_restart"],
        "zero_padded_outlet_corners": config["zero_padded_outlet_corners"],
        "amrex_time_series_audit": audited, "comparison_limits": nt.FIELD_LIMITS,
        "maxima": maxima, "comparisons": pairs,
        "scalar_comparison": {"checked_advances": config["advances"], "limits": SCALAR_LIMITS, "maxima": scalar_maxima},
    }
    if compensated_steps:
        result["pressure_compensation"] = {"scalar_steps": compensated_steps, "field_reconstruction": False}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "inputs", "report", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda", "hip", "sycl"))
    parser.add_argument("--ranks", type=int)
    args = parser.parse_args()
    if args.ranks is not None and args.ranks < 1:
        parser.error("expected a positive rank count")
    try:
        result = audit_snapshots(args)
        write_json(args.output, result)
    except (ArithmeticError, OSError, ImportError, KeyError, ValueError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    count = len(result["comparisons"])
    print(f"{args.output}: {result['advances']} scalar advances and {count} paired physical snapshots, "
          f"{len(result['problems'])} failures")
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
