#!/usr/bin/env python3
"""Compare saved general-flow fields and verify geometric MG workspace reuse."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from general_flow_audit import backend_errors, read_fields, require, validate_report


LIMITS = {"F": 1e-9, "Ucat": 1e-9, "P": 1e-7, "P_half": 1e-7}
MATCHED = ("mapping", "grid_fingerprint", "grid_blocks", "n_cell", "box_count",
           "steps", "dt", "viscosity", "pressure_sample_time", "pressure_sample_bracket",
           "pressure_max_iterations", "energy_constraint")
SCHEME = {"pressure_operator": "general_face", "velocity_authority": "integrated_face_flux",
          "local_conservation": False}


def read_run(path, kind, backend, ranks):
    report = json.loads(path.read_text())
    grid = report["n_cell"][0]
    steps = report["steps"]
    dt, sample = report["dt"], report["pressure_sample_time"]
    method = report["pressure_preconditioner"]
    require(type(grid) is int and grid > 0 and type(steps) is int and steps > 0 and
            math.isfinite(dt) and dt > 0 and math.isfinite(sample) and sample > 0 and
            math.isfinite(report["viscosity"]) and type(report["ranks"]) is int and report["ranks"] > 0,
            f"{path}: invalid grid, step count, time, viscosity or rank count")
    require(report["backend"] in ("CPU", "CUDA"), f"{path}: unrecognized backend")
    require(report["grid_fingerprint"] == "warped-periodic-channel-v1" and report["grid_blocks"] == [] and
            report["initial_step"] == 0 and report["stop_after"] == steps,
            f"{path}: expected a complete run on the built-in warped channel")
    require(report["pressure_sample_ready"] is True, f"{path}: aligned pressure sample is missing")
    require(all(report.get(key) == value for key, value in SCHEME.items()) and
            report["local_conservation"] is False, f"{path}: missing or wrong pressure or velocity scheme")
    valid_reference = ((method == "boomer_amg" and report["backend"] == "CPU" and report["ranks"] > 1) or
                       (method == "diagonal" and report["backend"] == "CUDA"))
    require(valid_reference if kind == "reference" else method == "geometric_mg",
            f"{path}: unexpected {kind} backend or pressure preconditioner")
    require(backend is None or backend == report["backend"], f"{path}: expected backend {backend}")
    require(ranks is None or ranks == report["ranks"], f"{path}: expected {ranks} ranks")
    try:
        summary = validate_report(report, grid, steps, dt, sample, report["ranks"],
                                  report["energy_constraint"])
    except (KeyError, RuntimeError, ValueError) as error:
        raise RuntimeError(f"{path}: {error}") from error

    series = report["series"]
    reuse = []
    for row in series:
        builds, reuses = (row["pressure_preconditioner_builds"], row["pressure_preconditioner_reuses"])
        require(type(builds) is int and type(reuses) is int and builds >= 0 and reuses >= 0 and
                type(row["iterations"]) is int and type(row["pressure_iterations"]) is int and
                math.isfinite(row["pressure_preconditioner_setup_seconds"]) and
                row["pressure_preconditioner_setup_seconds"] >= 0,
                f"{path}: invalid workspace counters at step {row['step']}")
        if kind == "candidate":
            # The general-flow driver performs one pressure solve per outer iteration.
            expected_builds = int(row["step"] == 1)
            require(builds == expected_builds and reuses == row["iterations"] - expected_builds,
                    f"{path}: expected one initial build and reuse on every later solve (step {row['step']})")
        reuse.append({"step": row["step"], "outer_iterations": row["iterations"],
                      "pressure_iterations": row["pressure_iterations"], "builds": builds, "reuses": reuses})
    summary.update({"report": str(path.resolve()), "pressure_preconditioner": method,
                    "iterations": reuse, "preconditioner_builds": sum(row["builds"] for row in reuse),
                    "preconditioner_reuses": sum(row["reuses"] for row in reuse)})
    return report, summary


def compare(args):
    require(not args.reference_report.samefile(args.candidate_report) and
            not args.reference_fields.samefile(args.candidate_fields),
            "reference and candidate must use separate report and field files")
    reference, baseline = read_run(args.reference_report, "reference", args.expect_reference_backend,
                                   args.expect_reference_ranks)
    candidate, observed = read_run(args.candidate_report, "candidate", args.expect_candidate_backend,
                                   args.expect_candidate_ranks)
    for key in MATCHED:
        require(reference[key] == candidate[key], f"reference and candidate reports disagree on {key}")
    for key in ("discretization", "pressure_scheme", "time_integrator"):
        require(reference.get(key) == candidate.get(key), f"reference and candidate reports disagree on {key}")

    grid = baseline["grid"]
    for summary, path in ((baseline, args.reference_fields), (observed, args.candidate_fields)):
        summary["fields"] = str(path.resolve())
    baseline_fields = read_fields(args.reference_fields, grid)
    candidate_fields = read_fields(args.candidate_fields, grid)
    for label, fields in (("reference", baseline_fields), ("candidate", candidate_fields)):
        for key, values in fields.items():
            norm = np.linalg.norm(values)
            require(math.isfinite(norm) and norm > 0, f"{label} {key} has no finite nonzero signal")
    errors = backend_errors(candidate_fields, baseline_fields)
    require(all(math.isfinite(value) for value in errors.values()), "nonfinite relative field error")
    passed = all(errors[key] <= limit for key, limit in LIMITS.items())
    return {"status": "PASS" if passed else "FAIL", "grid_fingerprint": candidate["grid_fingerprint"],
            "relative_l2": errors, "limits": LIMITS, "reference": baseline, "candidate": observed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for kind in ("reference", "candidate"):
        parser.add_argument(f"--{kind}-report", required=True, type=Path)
        parser.add_argument(f"--{kind}-fields", required=True, type=Path)
        parser.add_argument(f"--expect-{kind}-backend", type=str.upper, choices=("CPU", "CUDA"))
        parser.add_argument(f"--expect-{kind}-ranks", type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = compare(args)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    if result["status"] != "PASS":
        parser.exit(1, f"{parser.prog}: relative field error exceeds tolerance (see {args.output})\n")


if __name__ == "__main__":
    main()
