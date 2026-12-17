#!/usr/bin/env python3
"""Run and audit a checkpoint continuation of a complete NASA type-4 channel."""

import argparse
from dataclasses import dataclass
import hashlib
from itertools import chain
import json
import math
from pathlib import Path
import shlex
import subprocess
import tempfile
import time

import numpy as np

from vwis_time_restart_audit import (
    CHANNEL_RESTART_FIELDS, channel_step_differences, check_pressure_compensation, require, time_rows,
)
from vwis_les_restart import check_full_les, les_field_sizes, les_step_differences, restart_les_configuration
from vwis_time_series_audit import (
    LES_MODELS, LIMITS, PRESSURE_PRECONDITIONERS, VISCOSITY, add_les_treatment_arguments, audit_geometry,
    checksum, full_initial_fields, les_configuration, les_runtime_controls, read_les_seed, recover_velocity,
    requested_les_treatments, require_no_les, staged_flux, validate_les_seed, vwis_reconstruction_geometry,
)


OPTIONS = {
    "relative_tolerance": 1e-13, "absolute_tolerance": 1e-15, "max_iterations": 40,
    "divergence_tolerance": 1e-9, "pressure_relative_tolerance": 1e-12,
    "pressure_absolute_tolerance": 1e-13, "pressure_max_iterations": 3000,
    "krylov_restart": 20, "max_linear_iterations": 200,
}
SCHEMES = ("vwis_cn", "vwis_bdf2")
BACKENDS = ("cpu", "cuda")


@dataclass(frozen=True)
class Launch:
    executable: Path
    executable_sha256: str
    mpi: tuple
    ranks: int
    box_size: int
    backend: str = "cpu"
    preconditioner: str = "normal_ldlt"

    @classmethod
    def build(cls, binary, mpi_exec, mpi_args, ranks, box_size, backend, preconditioner):
        require(ranks > 0 and box_size > 0, "MPI rank count and box size must be positive")
        require(ranks == 1 or mpi_exec, "multiple ranks require an MPI launcher")
        require(mpi_exec or not mpi_args, "MPI arguments require an MPI launcher")
        binary = binary.resolve(strict=True)
        mpi = (mpi_exec, *shlex.split(mpi_args), "-n", str(ranks)) if mpi_exec else ()
        return cls(binary, checksum(binary), mpi, ranks, box_size, backend, preconditioner)

    def identity(self):
        return {"executable_sha256": self.executable_sha256, "mpi": list(self.mpi),
                "ranks": self.ranks, "box_size": self.box_size, "backend": self.backend,
                "pressure_preconditioner": self.preconditioner}

    def layout(self):
        return self.ranks, self.box_size

    def comparison_configuration(self):
        return self.backend, self.preconditioner, self.layout()


def save(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def run_case(work, name, launch, args, identity, extra):
    run_dir = work / name
    run_dir.mkdir()
    report = run_dir / "report.json"
    les_controls = les_runtime_controls(identity.get("les", {}))
    command = [
        *launch.mpi, str(launch.executable), f"grid={args.inputs / 'grid.dat'}",
        f"box_size={launch.box_size}", f"time_scheme={args.scheme}", "nonlinear_solver=newton_gmres",
        f"dt={args.dt:.17g}", f"steps={args.steps}", f"viscosity={VISCOSITY:.17g}",
        f"pressure_preconditioner={launch.preconditioner}", "vwis_stencil=1", "vwis_incremental=1",
        "vwis_zero_padded_restart=0", "vwis_zero_padded_outlet_corners=1", "compact_report=0",
        *[f"{key}={value}" for key, value in OPTIONS.items() if key != "divergence_tolerance"],
        *les_controls, *extra, f"report={report}",
    ]
    receipt = {"role": name, "command": command, "report": str(report), "returncode": None,
               "run_contract": identity, "launch": launch.identity()}
    started = time.monotonic()
    with (run_dir / "run.log").open("w") as log:
        try:
            require(checksum(launch.executable) == launch.executable_sha256,
                    f"{name} executable changed before launch")
            if les_controls:
                check_les_input_files(args, identity)
            receipt["returncode"] = subprocess.run(command, cwd=run_dir, stdout=log,
                                                  stderr=subprocess.STDOUT, timeout=args.timeout).returncode
            if les_controls:
                check_les_input_files(args, identity)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as failure:
            receipt["returncode"] = None
            receipt["launch_error"] = str(failure)
    receipt["elapsed_seconds"] = time.monotonic()-started
    if report.is_file():
        receipt["report_sha256"] = checksum(report)
    save(run_dir / "run-status.json", receipt)
    return receipt


def check_les_input_files(args, identity):
    require(checksum(args.inputs / "grid.dat") == identity["grid_sha256"] and
            checksum(args.les_seed) == identity["initial_faces_sha256"],
            "LES grid or seed changed after validation")


def reuse_continuous(path, launch, identity):
    path = path.resolve(strict=True)
    receipt = json.loads(path.with_name("run-status.json").read_text())
    recorded_launch = receipt["launch"]
    if ("les" not in receipt["run_contract"] and "backend" not in recorded_launch and
            "pressure_preconditioner" not in recorded_launch):
        # Receipts from the original CPU-only runner recorded the pressure
        # implementation in the run contract. Check the report backend again
        # during audit, including when reading these earlier receipts.
        recorded_launch = {**recorded_launch, "backend": "cpu",
                           "pressure_preconditioner": receipt["run_contract"].get("pressure_preconditioner")}
    require(receipt["role"] == "continuous" and receipt["returncode"] == 0 and
            receipt["run_contract"] == identity and recorded_launch == launch.identity() and
            receipt["report_sha256"] == checksum(path),
            "continuous report provenance does not match this reader, seed or solver controls")
    return {**receipt, "report": str(path), "reused": True}


def field_sizes(shape):
    cells = math.prod(shape)
    sizes = {"velocity": 3*cells, "pressure": cells, "phi": cells}
    for d, name in enumerate(("i", "j", "k")):
        count = math.prod(n+int(axis == d) for axis, n in enumerate(shape))
        for prefix in ("", "predictor_", "old_momentum_rate_", "old_pressure_gradient_"):
            sizes[f"{prefix}flux_{name}"] = count
    for stage in ("raw", "clipped", "corrected"):
        sizes[f"outlet_flux_{stage}"] = shape[0]*shape[1]
    require(set(sizes) == set(CHANNEL_RESTART_FIELDS), "field size rules do not cover the restart comparator")
    return sizes


def load_report(receipt):
    require(receipt["returncode"] == 0 and "report_sha256" in receipt,
            f"{receipt['role']} failed or published no report")
    path = Path(receipt["report"])
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == receipt["report_sha256"],
            f"{receipt['role']} report changed after execution")
    def invalid_constant(value):
        raise RuntimeError(f"{receipt['role']} has a nonfinite JSON number: {value}")
    return json.loads(payload, parse_constant=invalid_constant)


def check_report(report, args, geometry, launch, role, first, last, old_time=None, old_velocity=None):
    expected_les = restart_les_configuration(args)
    if expected_les is None:
        require_no_les(report, role)
    else:
        configuration = les_configuration(report, expected_les["model"], **requested_les_treatments(args))
        require(configuration == expected_les, f"{role}: report uses unexpected LES controls")
        old_time = 0 if first == 0 else old_time
        require(type(old_time) in (int, float) and math.isclose(old_time, first*args.dt, abs_tol=1e-16) and
                np.shape(old_velocity) == (3*geometry.volume.size,) and np.isfinite(old_velocity).all(),
                f"{role}: missing accepted incoming LES velocity or time")
    shape = list(geometry.volume.shape[::-1])
    expected_boxes = math.prod((n+launch.box_size-1)//launch.box_size for n in shape)
    require(report["backend"] == launch.backend,
            f"{role}: expected {launch.backend} backend, report uses {report['backend']}")
    require(type(report["nprocs"]) is int and report["nprocs"] == launch.ranks and
            type(report["box_count"]) is int and report["box_count"] == expected_boxes,
            f"{role}: expected {launch.ranks} ranks and {expected_boxes} boxes")
    require(report["shape"] == shape and report["metric_fingerprint"] == geometry.fingerprint(),
            f"{role}: report uses the wrong NASA geometry")
    require(report["dt"] == args.dt and report["steps"] == args.steps and report["viscosity"] == VISCOSITY and
            report["discretization"] == "vwis" and report["pressure_scheme"] == "vwis_incremental" and
            report["vwis_incremental"] is True and report["vwis_zero_padded_restart"] is False and
            report["vwis_zero_padded_outlet_corners"] is True and "report_format" not in report and
            "snapshots" not in report, f"{role}: wrong startup, time controls or output mode")
    require(report["pressure_preconditioner"] == launch.preconditioner and
            report["solver_options"]["pressure_preconditioner"] == launch.preconditioner,
            f"{role}: expected {launch.preconditioner} pressure preconditioner")
    require(report["solver_options"] == {**OPTIONS, "pressure_preconditioner": launch.preconditioner},
            f"{role}: wrong solver controls")
    for row in report["series"]:
        if expected_les is None:
            require_no_les(row, f"{role} step {row['step']}")
        for key in ("pressure_residual_l2", "initial_residual_l2", "final_residual_l2", "momentum_defect"):
            value = row[key]
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                    f"{role} step {row['step']}: nonfinite or negative {key}")
    time_rows(report, args.scheme, first, last, args.dt, ranks=launch.ranks)
    final = report["series"][-1]
    require(report["accepted_time"] == final["velocity_time"] and
            report["accepted_pressure_time"] == final["pressure_time"], f"{role}: inconsistent final clocks")
    volume = np.asarray(report["volume"])
    require(volume.shape == (geometry.volume.size,) and np.issubdtype(volume.dtype, np.number) and
            np.isfinite(volume).all() and np.all(volume > 0), f"{role}: missing or nonfinite cell geometry")
    require(geometry.diagnostics(volume.reshape(geometry.volume.shape))["reported_volume_max_relative_difference"] <= 1e-9,
            f"{role}: cell volumes disagree with the complete NASA mesh")
    sizes = field_sizes(shape)
    les_sizes = None if expected_les is None else les_field_sizes(shape, expected_les)
    for row in report["series"]:
        label = f"{role} step {row['step']}"
        require(type(row["step"]) is int and all(math.isfinite(val) for val in row.values()
                                               if type(val) in (int, float)),
                f"{label}: nonfinite diagnostics or invalid step")
        require(row["pressure_solves"] == 1 and 0 < row["iterations"] <= OPTIONS["max_iterations"] and
                0 <= row["pressure_iterations"] <= OPTIONS["pressure_max_iterations"] and
                0 <= row["pressure_residual_l2"] and
                0 <= row["divergence"] <= LIMITS["divergence"] and
                0 <= row["wall_trace_linf"] <= LIMITS["wall_trace"] and
                0 <= row["boundary_flux_error"] <= LIMITS["boundary_flux"] and
                0 <= row["momentum_defect"] <= LIMITS["momentum_defect"] and
                row["final_residual_l2"] <= (OPTIONS["absolute_tolerance"] +
                                             OPTIONS["relative_tolerance"]*row["initial_residual_l2"]),
                f"{label}: pressure, momentum, or boundary acceptance gate failed")
        check_pressure_compensation(row, native=True, full=True, cell_count=sizes["phi"],
                                    absolute_tolerance=OPTIONS["pressure_absolute_tolerance"])
        for field, count in sizes.items():
            require(field in row, f"{label}: missing field {field}")
            values = np.asarray(row[field])
            require(values.shape == (count,) and np.issubdtype(values.dtype, np.number) and
                    np.isfinite(values).all(), f"{label}: incomplete or nonfinite field {field}")
            row[field] = values
        if les_sizes is not None:
            check_full_les(row, expected_les, les_sizes, old_time, old_velocity,
                           volume.reshape(geometry.volume.shape), label)
            old_time, old_velocity = row["velocity_time"], row["velocity"]


def compare_reports(direct, resumed, split, same_layout, les_model="none", *, time=None, wall=None):
    for original, continued in zip(direct["series"][split:], resumed["series"]):
        require(all(original[key] == continued[key] for key in ("velocity_time", "pressure_time")),
                "continuous and resumed records use different accepted clocks")
    configuration = les_configuration(direct, les_model, time=time, wall=wall)
    require(configuration == les_configuration(resumed, les_model, time=time, wall=wall),
            "continuation has different LES controls")
    comparisons = channel_step_differences(direct, resumed, split, same_layout)
    if configuration is not None:
        comparisons = chain(comparisons, les_step_differences(direct, resumed, split, same_layout, configuration))
    else:
        for report in (direct, resumed):
            for row in report["series"]:
                require_no_les(row, f"step {row['step']}")
    fields, failures = {}, []
    for field, step, label, tolerance, difference in comparisons:
        values = {"step": step, **difference}
        record = fields.setdefault(field, {"tolerance": tolerance, "compared_steps": 0, "failed_steps": [],
                                           "worst_relative": values, "worst_absolute": values})
        record["compared_steps"] += 1
        if values["relative_l2"] > record["worst_relative"]["relative_l2"]:
            record["worst_relative"] = values
        if values["l2_difference"] > record["worst_absolute"]["l2_difference"]:
            record["worst_absolute"] = values
        if values["l2_difference"] > tolerance*values["denominator"]:
            record["failed_steps"].append(step)
            failures.append({"label": label, "field": field, "tolerance": tolerance, **values})
    return fields, failures


def prepare_les_restart_seed(args, inputs, geometry):
    prepared, _ = full_initial_fields(geometry.nodes, geometry.areas, inputs["outlet"])
    require(all(np.array_equal(a, b) for a, b in zip(prepared, staged_flux(args.inputs, geometry.areas))),
            "staged flux does not match the independently regenerated seed")
    flux, digest = read_les_seed(args.les_seed, geometry)
    recovery, differences = vwis_reconstruction_geometry(geometry)
    checks = validate_les_seed(flux, prepared, recovery)
    velocity = recover_velocity(flux, recovery.areas)
    return velocity.transpose(3, 0, 1, 2).ravel(), {
        "path": str(args.les_seed), "sha256": digest, "prepared_faces_sha256": inputs["initial_faces_sha256"],
        "reconstruction_area_differences": differences, **checks,
    }


def check_les_checkpoint(path, configuration):
    with (path / "Header").open() as header:
        version = header.readline().strip()
        if "time_treatment" not in configuration:
            require(version == "avwis-general-checkpoint-v3", "missing LES checkpoint contract")
            return
        require(version == "avwis-general-checkpoint-v4", "missing LES treatment checkpoint contract")
        header.readline()
        header.readline()
        require(header.readline().split() == [configuration["time_treatment"], configuration["wall_treatment"]],
                "LES checkpoint treatments do not match the run")


def audit(args, work):
    inputs, geometry = audit_geometry(args.inputs)
    require(inputs["outlet"] == "type4", "expected a complete NASA type-4 input")
    configuration = restart_les_configuration(args)
    seed_file = getattr(args, "les_seed", None)
    require((seed_file is not None) == (configuration is not None),
            "--les-seed and an enabled --les-model are required together")
    reader = Launch.build(args.reader_exe, args.mpi_exec, args.mpi_args, args.ranks, args.box_size,
                          args.backend, args.preconditioner)
    writer_ranks = args.writer_ranks if args.writer_ranks is not None else reader.ranks
    writer_mpi = args.writer_mpi_exec
    writer_mpi_args = args.writer_mpi_args
    if args.writer_ranks is None or writer_ranks > 1:
        writer_mpi = writer_mpi or args.mpi_exec
        if writer_mpi_args is None and writer_mpi == args.mpi_exec:
            writer_mpi_args = args.mpi_args
    writer = Launch.build(args.writer_exe or args.reader_exe, writer_mpi, writer_mpi_args or "",
                          writer_ranks, args.writer_box_size if args.writer_box_size is not None else args.box_size,
                          args.writer_backend or reader.backend, args.writer_preconditioner or reader.preconditioner)
    run_contract = {"shape": inputs["solver_cells_ijk"], "grid_sha256": inputs["grid_sha256"],
                    "initial_faces_sha256": inputs["initial_faces_sha256"], "time_scheme": args.scheme,
                    "nonlinear_solver": "newton_gmres", "dt": args.dt, "steps": args.steps, "viscosity": VISCOSITY,
                    "pressure_preconditioner": reader.preconditioner, "solver_options": OPTIONS,
                    "zero_padded_outlet_corners": True}
    seed_velocity = None
    seed = None
    if configuration is not None:
        seed_velocity, seed = prepare_les_restart_seed(args, inputs, geometry)
        run_contract.update(les=configuration, initial_faces_sha256=seed["sha256"])
    writer_contract = {**run_contract, "pressure_preconditioner": writer.preconditioner}
    same_layout = writer.layout() == reader.layout()
    strict_comparison = writer.comparison_configuration() == reader.comparison_configuration()
    if args.continuous_report:
        continuous = reuse_continuous(args.continuous_report, reader, run_contract)
    seed_path = seed_file if seed_file is not None else args.inputs / "initial_faces.dat"
    initial = f"initial_faces={seed_path}"
    checkpoint = work / "checkpoint"
    summary = {"status": "FAIL", "same_layout": same_layout, "strict_comparison": strict_comparison,
               "input_contract": run_contract, "split": args.split, "runs": []}
    if seed is not None:
        summary["les_seed"] = seed
    try:
        written = run_case(work, "writer", writer, args, writer_contract,
                           [initial, f"checkpoint_file={checkpoint}", f"stop_after={args.split}"])
        summary["runs"].append(written)
        writer_report = load_report(written)
        check_report(writer_report, args, geometry, writer, "writer", 0, args.split, old_velocity=seed_velocity)
        require(checkpoint.is_dir(), "writer did not publish a checkpoint")
        if configuration is not None:
            check_les_checkpoint(checkpoint, configuration)
            summary["checkpoint_manifest_sha256"] = checksum(checkpoint / "Manifest")
        resumed = run_case(work, "reader", reader, args, run_contract, [f"restart_file={checkpoint}"])
        summary["runs"].append(resumed)
        continued = load_report(resumed)
        saved_endpoint = writer_report["series"][-1]
        check_report(continued, args, geometry, reader, "reader", args.split, args.steps,
                     saved_endpoint["velocity_time"], saved_endpoint["velocity"])
        if not args.continuous_report:
            continuous = run_case(work, "continuous", reader, args, run_contract, [initial])
        summary["runs"].append(continuous)
        direct = load_report(continuous)
        check_report(direct, args, geometry, reader, "continuous", 0, args.steps, old_velocity=seed_velocity)
        compensated = {
            role: [row["step"] for row in report["series"] if row.get("pressure_compensated_increment")]
            for role, report in (("writer", writer_report), ("reader", continued), ("continuous", direct))
        }
        if any(compensated.values()):
            summary["pressure_compensated_steps"] = compensated
        model = "none" if configuration is None else configuration["model"]
        treatments = requested_les_treatments(args)
        fields, failures = compare_reports(direct, continued, args.split, strict_comparison, model, **treatments)
        if configuration is not None:
            prefix = {**direct, "series": direct["series"][:args.split]}
            writer_fields, writer_failures = compare_reports(
                prefix, writer_report, 0, strict_comparison, model, **treatments)
            summary.update(writer_fields=writer_fields, writer_failed_comparisons=writer_failures)
            failures.extend(writer_failures)
        summary.update(fields=fields, failed_comparisons=failures, status="FAIL" if failures else "PASS")
    except (RuntimeError, OSError, KeyError, TypeError, ValueError) as failure:
        summary["error"] = str(failure)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--reader-exe", type=Path, required=True, help="NASA channel executable")
    parser.add_argument("--writer-exe", type=Path, help="defaults to the reader executable")
    parser.add_argument("--backend", choices=BACKENDS, default="cpu", help="reader execution backend")
    parser.add_argument("--writer-backend", choices=BACKENDS, help="defaults to the reader backend")
    parser.add_argument("--work", type=Path, required=True, help="parent for a new evidence directory")
    parser.add_argument("--scheme", choices=SCHEMES, required=True)
    parser.add_argument("--dt", type=float, default=4e-5)
    parser.add_argument("--steps", type=int, default=21)
    parser.add_argument("--split", type=int, required=True)
    parser.add_argument("--preconditioner", choices=PRESSURE_PRECONDITIONERS, default="normal_ldlt")
    parser.add_argument("--writer-preconditioner", choices=PRESSURE_PRECONDITIONERS,
                        help="defaults to the reader pressure preconditioner")
    parser.add_argument("--box-size", type=int, default=16)
    parser.add_argument("--writer-box-size", type=int, help="defaults to the reader box size")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--mpi-exec")
    parser.add_argument("--mpi-args", default="", help="quoted launcher arguments before the rank count")
    parser.add_argument("--writer-ranks", type=int, help="defaults to the reader rank count")
    parser.add_argument("--writer-mpi-exec")
    parser.add_argument("--writer-mpi-args")
    parser.add_argument("--timeout", type=int, default=600, help="process timeout in seconds")
    parser.add_argument("--continuous-report", type=Path, help="reuse a report produced by this script with matching run-status.json")
    parser.add_argument("--les-model", choices=LES_MODELS, default="none")
    add_les_treatment_arguments(parser)
    parser.add_argument("--les-seed", type=Path, help="three-dimensional initial face flux file for LES")
    parser.add_argument("--les-filter", choices=("full", "ik"))
    parser.add_argument("--les-average", choices=("local", "i", "j", "k", "ik"))
    for field in ("cs2", "max_cs2", "epsilon"):
        parser.add_argument("--les-" + field.replace("_", "-"), type=float)
    args = parser.parse_args()
    if not (0 < args.split < args.steps and 0 < args.dt < math.inf and args.timeout > 0):
        parser.error("use a finite positive dt, a positive timeout, and a split strictly inside the requested run")
    if (args.les_seed is not None) != (args.les_model != "none"):
        parser.error("--les-seed and an enabled --les-model are required together")
    try:
        restart_les_configuration(args)
    except RuntimeError as failure:
        parser.error(str(failure))
    args.inputs = args.inputs.resolve()
    if args.les_seed is not None:
        args.les_seed = args.les_seed.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"{args.scheme}-", dir=args.work.resolve()))
    print(f"NASA restart audit artifacts: {work}", flush=True)
    try:
        result = audit(args, work)
    except (RuntimeError, OSError, KeyError, TypeError, ValueError) as failure:
        result = {"status": "FAIL", "error": str(failure)}
    save(work / "audit.json", result)
    print(f"{result['status']}: {work / 'audit.json'}")
    return int(result["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
