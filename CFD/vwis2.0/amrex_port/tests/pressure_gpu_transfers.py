#!/usr/bin/env python3
"""Audit exact scalar-field CUDA memcpy counts in paired NASA channel profiles."""

import argparse
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3


DIRECTIONS = ("htod", "dtoh")
COPY_FIELDS = ("copies", "bytes", "full_field_copies", "larger_copies", "larger_bytes")
REPORT_CONTROLS = (
    "shape", "metric_fingerprint", "backend", "nprocs", "box_count", "solver_options",
    "dt", "viscosity", "discretization", "pressure_scheme", "vwis_incremental",
    "vwis_zero_padded_restart", "snapshot_interval", "audit_discrete_work",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_report(path):
    report = json.loads(path.read_text())
    require(report["report_format"] == "compact-v1" and report["backend"] == "cuda",
            f"{path}: expected a compact CUDA channel report")
    shape = report["shape"]
    require(isinstance(shape, list) and len(shape) == 3 and
            all(type(n) is int and n > 0 for n in shape) and
            type(report["nprocs"]) is int and report["nprocs"] > 0 and
            bool(report["metric_fingerprint"]),
            f"{path}: invalid grid or rank count")
    method = report["solver_options"]["pressure_preconditioner"]
    require(method in ("normal_ldlt", "geometric_mg") and report["pressure_preconditioner"] == method,
            f"{path}: expected consistent normal_ldlt or geometric_mg metadata")

    series = report["series"]
    steps = len(series) - 1
    require(steps >= 1 and [row["step"] for row in series] == list(range(steps + 1)),
            f"{path}: incomplete step history")
    iterations = [row["pressure_iterations"] for row in series]
    require(all(type(n) is int and n >= 0 for n in iterations) and
            iterations[0] == 0 and sum(iterations) > 0,
            f"{path}: invalid pressure iteration history")
    snapshots = [row["step"] for row in report["snapshots"]]
    require(snapshots and all(type(n) is int for n in snapshots) and
            snapshots == sorted(set(snapshots)) and snapshots[0] == 0 and snapshots[-1] == steps,
            f"{path}: invalid snapshot history")

    details = {"report": str(path.resolve()), "steps": steps,
               "pressure_iterations": sum(iterations), "snapshot_steps": snapshots}
    return report, details


def compare_manifests(short_path, long_path, short, long):
    manifests = []
    for path, details in ((short_path, short), (long_path, long)):
        sidecar = path.with_suffix(path.suffix + ".run.json")
        if sidecar.is_file():
            manifest = json.loads(sidecar.read_text())
            controls = manifest["controls"]
            require(int(controls["steps"]) == details["steps"], f"{sidecar}: step count disagrees with report")
            manifests.append((manifest, {k: v for k, v in controls.items() if k != "steps"}))
    if len(manifests) < 2:
        return False
    (short_manifest, short_controls), (long_manifest, long_controls) = manifests
    require(short_controls == long_controls and all(short_manifest[key] == long_manifest[key]
            for key in ("executable_sha256", "input_provenance", "mpi_ranks", "mpi_launcher")),
            "run manifests disagree on controls or input, executable, or MPI provenance")
    return True


def rank_paths(items, ranks, label):
    paths = {}
    for item in items:
        prefix, separator, filename = item.partition("=")
        if separator and prefix.isdecimal():
            rank, path = int(prefix), Path(filename)
        else:
            path = Path(item)
            match = re.search(r"-(\d+)\.sqlite$", path.name)
            require(ranks == 1 or match is not None,
                    f"{label}: give the rank for {path} as RANK=PATH or end its name with -RANK.sqlite")
            rank = 0 if ranks == 1 else int(match[1])
        require(rank not in paths, f"{label}: duplicate trace for rank {rank}")
        paths[rank] = path.resolve()
    require(set(paths) == set(range(ranks)), f"{label}: expected one trace per rank 0 through {ranks - 1}")
    return paths


def read_trace(path, field_bytes):
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as database:
            kernel_count, = database.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
            require(kernel_count > 0, f"{path}: no CUDA kernels recorded")
            invalid, = database.execute("""
                SELECT EXISTS(SELECT 1 FROM CUPTI_ACTIVITY_KIND_MEMCPY
                              WHERE typeof(bytes) != 'integer' OR bytes < 0
                                 OR typeof(copyKind) != 'integer' OR copyKind < 0)
            """).fetchone()
            require(not invalid, f"{path}: invalid CUDA memcpy record")
            copies = database.execute("""
                SELECT copyKind, COUNT(*), SUM(bytes), SUM(bytes = ?), SUM(bytes > ?),
                       SUM(CASE WHEN bytes > ? THEN bytes ELSE 0 END)
                FROM CUPTI_ACTIVITY_KIND_MEMCPY
                WHERE copyKind IN (1, 2)
                GROUP BY copyKind
            """, (field_bytes,) * 3).fetchall()
    except sqlite3.Error as error:
        raise ValueError(f"{path}: invalid Nsight CUDA trace ({error})") from error

    by_kind = {row[0]: row[1:] for row in copies}
    metrics = {"kernel_count": kernel_count}
    for kind, direction in enumerate(DIRECTIONS, 1):
        metrics.update({f"{direction}_{name}": value
                        for name, value in zip(COPY_FIELDS, by_kind.get(kind, (0,) * len(COPY_FIELDS)))})
    for name in ("copies", "bytes"):
        metrics[f"host_{name}"] = sum(metrics[f"{direction}_{name}"] for direction in DIRECTIONS)
    require(metrics["host_copies"] > 0, f"{path}: no host/device CUDA memcpy activity recorded")
    return metrics


def read_case(details, paths, field_bytes, observed):
    details["ranks"] = {}
    for rank, path in paths.items():
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        checksum = digest.hexdigest()
        require(checksum not in observed, f"{path}: duplicate trace content also supplied as {observed.get(checksum)}")
        observed[checksum] = path
        details["ranks"][rank] = {"trace": str(path), "sha256": checksum,
                                  "metrics": read_trace(path, field_bytes)}
    rows = [row["metrics"] for row in details["ranks"].values()]
    details["total"] = {key: sum(row[key] for row in rows) for key in rows[0]}


def audit(args):
    short_report, short = read_report(args.short_report)
    long_report, long = read_report(args.long_report)
    for key in REPORT_CONTROLS:
        require(short_report.get(key) == long_report.get(key), f"compact reports disagree on {key}")
    require(len(short["snapshot_steps"]) == len(long["snapshot_steps"]),
            "compact reports must have the same snapshot count")
    require(long["steps"] > short["steps"] and long["pressure_iterations"] > short["pressure_iterations"],
            "long report must extend both the step and pressure iteration counts")
    manifests_matched = compare_manifests(args.short_report, args.long_report, short, long)

    shape, ranks = short_report["shape"], short_report["nprocs"]
    field_bytes = 8 * math.prod(shape)
    method = short_report["pressure_preconditioner"]
    observed = {}
    short_paths = rank_paths(args.short_trace, ranks, "short case")
    long_paths = rank_paths(args.long_trace, ranks, "long case")
    read_case(short, short_paths, field_bytes, observed)
    read_case(long, long_paths, field_bytes, observed)

    def difference(before, after):
        return {key: after[key] - value for key, value in before.items()}

    changes = {rank: difference(short["ranks"][rank]["metrics"], long["ranks"][rank]["metrics"])
               for rank in range(ranks)}
    total = difference(short["total"], long["total"])
    require(total["kernel_count"] > 0, "long profile must record more CUDA kernels than short profile")
    if method == "normal_ldlt":
        failures = [f"rank 0 {direction} full-field copy count must increase"
                    for direction in DIRECTIONS if changes[0][f"{direction}_full_field_copies"] <= 0]
    else:
        failures = [f"rank {rank} {direction} full-field copy delta is {delta}"
                    for rank, metrics in changes.items() for direction in DIRECTIONS
                    if (delta := metrics[f"{direction}_full_field_copies"]) != 0]
    return {
        "audit": "nasa_channel_cuda_memcpy", "passed": not failures, "failures": failures,
        "pressure_preconditioner": method, "shape": shape, "scalar_field_bytes": field_bytes,
        "backend": short_report["backend"], "mpi_ranks": ranks,
        "metric_fingerprint": short_report["metric_fingerprint"],
        "solver_options": short_report["solver_options"], "run_manifests_matched": manifests_matched,
        "short": short, "long": long, "delta": {"ranks": changes, "total": total},
        "interpretation": ("Counts compare transfers of exactly one float64 scalar field in these profiles. "
                           "Other traffic includes possible MPI staging and layout transfers."),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short-report", required=True, type=Path)
    parser.add_argument("--long-report", required=True, type=Path)
    for case in ("short", "long"):
        parser.add_argument(f"--{case}-trace", required=True, action="append", metavar="[RANK=]PATH",
                            help="repeat for each rank, with a -RANK.sqlite suffix or an explicit rank")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = audit(args)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    if not result["passed"]:
        parser.exit(1, f"{parser.prog}: " + "; ".join(result["failures"]) + "\n")


if __name__ == "__main__":
    main()
