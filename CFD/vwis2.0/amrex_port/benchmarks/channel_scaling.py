#!/usr/bin/env python3
"""Measure CUDA MAC channel scaling within an existing MPI allocation.

Run this script once per allocation with --exe, --work, --ranks and --nodes.
Use --aggregate with the resulting summary.json files (including rank one)
to write comparable speedup and efficiency data to stdout. Keep each summary
with its original reports and logs. Compare one multi-rank transport at a time
using the same rank-one baseline.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess

BINDING = re.compile(r"Channel rank=(\d+) host=(\S+) cuda_device=(\d+) "
                     r"cuda_uuid=([0-9a-f]{32}) y=\[(\d+),(\d+)\)")
TRANSPORT_LINE = re.compile(r"Channel channel_gpus=(\d+) channel_gpu_aware_mpi=(\d+) "
                            r"channel_shared_pinned=(\d+)\b")
TRANSPORT_FLAGS = ("channel_gpu_aware_mpi", "channel_shared_pinned")
TRANSPORTS = {"staged": (0, 0), "shared-pinned": (0, 1), "gpu-aware": (1, 0)}
SETTINGS = {
    "lx": 25.132741228718345, "lz": 9.42477796076938, "stretch": 1.8,
    "retau": 182.088, "cs": 0.1, "dt": 0.0001, "seed": 42,
    "sample_interval": 0, "print_interval": 0, "checkpoint_interval": 0,
    "samples": "none", "cfl_limit": 1.0, "diffusion_limit": 0.5,
    "divergence_limit": 1.0e-8,
}
REPORT_SETTINGS = (
    "nx", "ny", "nz", "lx", "lz", "stretch", "retau", "cs", "dt", "seed",
    "sample_interval", "guard_interval", "cfl_limit", "diffusion_limit", "divergence_limit",
)
TIMING = ("Maximum per-rank advance time including final guard, diagnostics and progress output. "
          "Setup, initial observation and final report writing are outside this interval.")
TOLERANCE = 2.0e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def executable_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as binary:
        for block in iter(lambda: binary.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def transport_settings(transport):
    return dict(zip(TRANSPORT_FLAGS, TRANSPORTS[transport]))


def read_bindings(path, ranks, nodes, settings):
    output = path.read_text(encoding="utf-8", errors="replace")
    expected = (str(ranks), *(str(settings[key]) for key in TRANSPORT_FLAGS))
    require(TRANSPORT_LINE.findall(output) == [expected], f"{path}: incorrect CUDA transport")
    bindings = []
    for rank, host, device, uuid, begin, end in BINDING.findall(output):
        bindings.append({"rank": int(rank), "host": host, "cuda_device": int(device),
                         "cuda_uuid": uuid, "y": [int(begin), int(end)]})
    ny = settings["ny"]
    bindings.sort(key=lambda row: row["rank"])
    require([row["rank"] for row in bindings] == list(range(ranks)),
            f"{path}: expected one CUDA binding per MPI rank")
    require(len({row["cuda_uuid"] for row in bindings}) == ranks,
            f"{path}: CUDA UUIDs must be distinct")
    require(len({row["host"] for row in bindings}) == nodes,
            f"{path}: expected {nodes} distinct node names")
    for rank, row in enumerate(bindings):
        require(row["y"] == [ny * rank // ranks, ny * (rank + 1) // ranks],
                f"{path}: incorrect y interval for rank {rank}")
    return bindings


def check_report(report, settings, ranks, nodes, path):
    expected = {key: settings[key] for key in REPORT_SETTINGS}
    expected.update(backend="CUDA", mpi_ranks=ranks, channel_gpus=ranks, nodes=nodes,
                    start_step=0, step=settings["steps"], guard_checks=2)
    for key, value in expected.items():
        require(report.get(key) == value,
                f"{path}: expected {key}={value!r}, got {report.get(key)!r}")
    require(report.get("guard_passed") is True and report.get("integrate_budget") is False,
            f"{path}: expected passing guards and disabled budget integration")
    for metric, limit in (("max_cfl", "cfl_limit"), ("max_diffusive_cfl", "diffusion_limit"),
                          ("max_abs_divergence", "divergence_limit")):
        measured = report[metric]
        require(math.isfinite(measured) and 0.0 <= measured <= settings[limit],
                f"{path}: {metric} is outside its configured guard limit")
    for component in ("normal", "tangential"):
        require(report.get(f"max_abs_wall_{component}_velocity") == 0.0,
                f"{path}: nonzero {component} wall velocity")
    seconds = report["advance_seconds"]
    require(math.isfinite(seconds) and seconds > 0.0, f"{path}: invalid advance time")
    require(math.isclose(report["milliseconds_per_step"], 1000.0 * seconds / settings["steps"],
                         rel_tol=1.0e-12), f"{path}: inconsistent per-step time")


def case_directories(work, name, repeats):
    labels = ["warmup", *(f"sample-{index:02d}" for index in range(1, repeats + 1))]
    return [work / name / label for label in labels]


def read_run(work, directory, settings, ranks, nodes):
    report_path = directory / "report.json"
    log_path = directory / "stdout.log"
    report = load(report_path)
    check_report(report, settings, ranks, nodes, report_path)
    bindings = read_bindings(log_path, ranks, nodes, settings)
    record = {"report": str(report_path.relative_to(work)), "log": str(log_path.relative_to(work)),
              "bindings": bindings,
              **{key: report[key] for key in ("run_id", "backend", "advance_seconds",
                                             "milliseconds_per_step", "max_abs_divergence",
                                             "guard_passed")}}
    return record, report


def summarize_case(settings, records, path):
    require(len({row["run_id"] for row in records}) == len(records),
            f"{path}: solver run IDs are not independent")
    measured = [row["advance_seconds"] for row in records[1:]]
    middle = median(measured)
    grid = [settings[key] for key in ("nx", "ny", "nz")]
    return {"grid": grid, "warmup": records[0], "samples": records[1:],
            "median_seconds": middle, "median_ms_per_step": 1000.0 * middle / settings["steps"],
            "cell_updates_per_second": math.prod(grid) * settings["steps"] / middle,
            "min_seconds": min(measured), "max_seconds": max(measured),
            "spread_seconds": max(measured) - min(measured)}


def run_case(work, name, ny, settings, launcher, exe, ranks, nodes, repeats):
    settings = {**settings, "ny": ny}
    command = [*launcher, str(exe), *(f"{key}={value}" for key, value in settings.items()),
               f"channel_gpus={ranks}", "report=report.json"]
    records = []
    for directory in case_directories(work, name, repeats):
        directory.mkdir(parents=True)
        log_path = directory / "stdout.log"
        with log_path.open("x", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT)
        require(result.returncode == 0, f"MPI launcher exited with {result.returncode}, see {log_path}")
        record, _ = read_run(work, directory, settings, ranks, nodes)
        records.append(record)
    return {"command": command, **summarize_case(settings, records, work / name)}


def compare_statistics(reference, actual, path):
    if isinstance(reference, dict):
        require(isinstance(actual, dict) and reference.keys() == actual.keys(),
                f"{path}: statistics keys differ")
        for key in reference:
            compare_statistics(reference[key], actual[key], f"{path}.{key}")
    elif isinstance(reference, list):
        require(isinstance(actual, list) and len(reference) == len(actual),
                f"{path}: statistics lengths differ")
        for index, (a, b) in enumerate(zip(reference, actual)):
            compare_statistics(a, b, f"{path}[{index}]")
    elif type(reference) in (int, float) and type(actual) in (int, float):
        require(math.isfinite(reference) and math.isfinite(actual)
                and math.isclose(reference, actual, rel_tol=TOLERANCE, abs_tol=TOLERANCE),
                f"{path}: expected {reference!r}, got {actual!r}")
    else:
        require(reference == actual, f"{path}: expected {reference!r}, got {actual!r}")


def final_statistics(report):
    return {key: value for key, value in report["final"].items() if key not in ("run_id", "time")}


def chart_point(name, ranks, nodes, case):
    return {"case": name, "ranks": ranks, "nodes": nodes,
            "median_ms_per_step": case["median_ms_per_step"],
            "cell_updates_per_second": case["cell_updates_per_second"]}


def comparable_protocol(protocol):
    return {**protocol, "settings": {key: value for key, value in protocol["settings"].items()
                                     if key not in TRANSPORT_FLAGS}}


def verify_summary(path, summary):
    ranks, nodes = summary["ranks"], summary["nodes"]
    require(type(nodes) is int and 1 <= nodes <= ranks, f"{path}: invalid node count")
    require(summary["backend"] == "CUDA", f"{path}: expected the CUDA backend")
    protocol = summary["protocol"]
    repeats = protocol["repeats"]
    require(type(repeats) is int and repeats > 0 and protocol["warmups_per_case"] == 1,
            f"{path}: invalid measurement repetition count")
    transport = summary.get("transport", "staged")
    require(transport in TRANSPORTS and (ranks > 1 or transport == "staged"),
            f"{path}: incompatible transport {transport!r}")
    require(all(protocol["settings"].get(key) == value
                for key, value in transport_settings(transport).items()),
            f"{path}: transport does not match the protocol")

    require(summary["cases"].keys() == {"strong", "weak"}, f"{path}: missing scaling case")
    cases = {}
    strong_reports = []
    for name, case in summary["cases"].items():
        ny = protocol["strong_ny"] if name == "strong" else protocol["weak_ny_per_rank"] * ranks
        settings = {**protocol["settings"], "ny": ny}
        require(ny >= ranks and min(settings["nx"], ny, settings["nz"]) >= 4,
                f"{path}: invalid {name} grid")
        require(settings["steps"] > 0 and settings["guard_interval"] == settings["steps"],
                f"{path}: invalid advance or guard interval")
        directories = case_directories(path.parent, name, repeats)
        records, reports = zip(*(read_run(path.parent, directory, settings, ranks, nodes)
                                  for directory in directories))
        audited = summarize_case(settings, list(records), path.parent / name)
        for field, value in audited.items():
            require(case.get(field) == value, f"{path}: {name}.{field} disagrees with raw files")
        cases[name] = audited
        if name == "strong":
            strong_reports = [(directory / "report.json", final_statistics(report))
                              for directory, report in zip(directories[1:], reports[1:])]
    require(summary["chart_data"] == [chart_point(name, ranks, nodes, case)
                                     for name, case in cases.items()],
            f"{path}: chart data disagrees with raw files")
    return transport, cases, strong_reports


def aggregate(paths):
    runs = {}
    for path in paths:
        summary = load(path)
        require(summary.get("schema") == "avwis-channel-scaling-v1",
                f"{path}: incompatible scaling summary")
        ranks = summary["ranks"]
        require(type(ranks) is int and ranks > 0 and ranks not in runs,
                f"{path}: invalid or duplicate rank count {ranks}")
        runs[ranks] = path, summary
    require(1 in runs, "aggregation requires a rank-one summary")
    baseline_path, baseline = runs.pop(1)
    _, baseline_cases, strong_reports = verify_summary(baseline_path, baseline)
    reference = strong_reports[0][1]
    for report_path, statistics in strong_reports[1:]:
        compare_statistics(reference, statistics, str(report_path))

    protocol = comparable_protocol(baseline["protocol"])
    chart = [{**chart_point(name, 1, baseline["nodes"], case), "transport": "staged",
              "throughput_speedup": 1.0, "efficiency": 1.0}
             for name, case in baseline_cases.items()]
    selected_transport = None
    for ranks, (path, summary) in sorted(runs.items()):
        require(summary["executable_sha256"] == baseline["executable_sha256"],
                f"{path}: executable digest differs from rank one")
        require(comparable_protocol(summary["protocol"]) == protocol,
                f"{path}: protocol differs from rank one")
        transport, cases, strong_reports = verify_summary(path, summary)
        if selected_transport is None:
            selected_transport = transport
        require(transport == selected_transport, f"{path}: cannot mix multi-rank transports")
        for report_path, statistics in strong_reports:
            compare_statistics(reference, statistics, str(report_path))

        for name, case in cases.items():
            speedup = baseline_cases[name]["median_seconds"] / case["median_seconds"]
            chart.append({**chart_point(name, ranks, summary["nodes"], case), "transport": transport,
                          "throughput_speedup": speedup if name == "strong" else ranks * speedup,
                          "efficiency": speedup / ranks if name == "strong" else speedup})
    transport = selected_transport or "staged"
    return {"schema": "avwis-channel-scaling-aggregate-v1", "backend": baseline["backend"],
            "executable_sha256": baseline["executable_sha256"], "transport": transport,
            "protocol": {**protocol, "settings": {**protocol["settings"],
                                                   **transport_settings(transport)}},
            "strong_statistics_relative_and_absolute_tolerance": TOLERANCE,
            "chart_data": chart}


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--ranks", type=positive_int)
    parser.add_argument("--nodes", type=positive_int)
    parser.add_argument("--steps", type=positive_int, default=32)
    parser.add_argument("--repeats", type=positive_int, default=3)
    parser.add_argument("--nx", type=positive_int, default=512)
    parser.add_argument("--nz", type=positive_int, default=288)
    parser.add_argument("--strong-ny", type=positive_int, default=96)
    parser.add_argument("--weak-ny", type=positive_int, default=12, help="wall-normal rows per rank")
    parser.add_argument("--mpi-exec", default="mpirun")
    parser.add_argument("--mpi-numproc-flag", default="-n")
    parser.add_argument("--mpi-preflag", action="append", default=[],
                        help="repeat for each launcher argument; use absolute paths for files")
    parser.add_argument("--transport", choices=TRANSPORTS,
                        help="multi-rank communication mode (default: staged)")
    parser.add_argument("--aggregate", nargs="+", type=Path, metavar="SUMMARY")
    args = parser.parse_args()

    try:
        if args.aggregate:
            require(not any((args.exe, args.work, args.ranks, args.nodes, args.transport)),
                    "--aggregate takes completed summaries in place of run arguments")
            print(json.dumps(aggregate(args.aggregate), indent=2, allow_nan=False))
            return

        require(all((args.exe, args.work, args.ranks, args.nodes)),
                "running the benchmark requires --exe, --work, --ranks and --nodes")
        require(args.nodes <= args.ranks, "nodes cannot exceed MPI ranks")
        grids = {"strong": args.strong_ny, "weak": args.weak_ny * args.ranks}
        require(min(args.nx, args.nz, *grids.values()) >= 4, "each grid dimension needs four cells")
        require(all(ny >= args.ranks for ny in grids.values()), "each rank needs a nonempty slab")
        require(all(args.nx * ny * args.nz <= 2**31 - 1 for ny in grids.values()),
                "grid exceeds the channel FFT indexing range")

        work = args.work.resolve()
        work.mkdir(parents=True, exist_ok=True)
        summary_path = work / "summary.json"
        for path in (summary_path, *(work / name for name in grids)):
            require(not path.exists(), f"{path}: choose a fresh work directory")
        exe = args.exe.resolve(strict=True)
        digest = executable_digest(exe)
        # A launcher path containing a directory is relative to the caller.
        mpi_exec = str(Path(args.mpi_exec).resolve()) if "/" in args.mpi_exec else args.mpi_exec
        launcher = [mpi_exec, args.mpi_numproc_flag, str(args.ranks), *args.mpi_preflag]
        transport = args.transport if args.ranks > 1 and args.transport else "staged"
        settings = {**SETTINGS, **transport_settings(transport), "nx": args.nx, "nz": args.nz,
                    "steps": args.steps, "guard_interval": args.steps}
        protocol = {"settings": settings, "warmups_per_case": 1, "repeats": args.repeats,
                    "strong_ny": args.strong_ny, "weak_ny_per_rank": args.weak_ny, "timing": TIMING}
        cases = {name: run_case(work, name, ny, settings, launcher, exe, args.ranks,
                                args.nodes, args.repeats) for name, ny in grids.items()}
        summary = {"schema": "avwis-channel-scaling-v1", "executable_sha256": digest,
                   "backend": cases["strong"]["samples"][0]["backend"],
                   "ranks": args.ranks, "nodes": args.nodes, "transport": transport,
                   "protocol": protocol, "cases": cases,
                   "chart_data": [chart_point(name, args.ranks, args.nodes, case)
                                  for name, case in cases.items()]}
        with summary_path.open("x", encoding="utf-8") as output:
            json.dump(summary, output, indent=2, allow_nan=False)
            output.write("\n")
        print(summary_path)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
