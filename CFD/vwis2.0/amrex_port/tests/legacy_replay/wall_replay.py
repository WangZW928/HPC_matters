#!/usr/bin/env python3
"""Compare IBM interpolation samples with the method in the original WallFunctions.C.

Pass --source pointing to the directory containing vwis2.0/ and amrex_port/.
Use --exe with the CPU, MPI or CUDA avwis_ibm_interpolation executable.
No PETSc, legacy object files or fluid solver are needed by the isolated reference.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess


INPUTS = "nu roughness_size sc sb ua_x ua_y ua_z uc_x uc_y uc_z nx ny nz".split()
OUTPUTS = "ub_x ub_y ub_z ustar".split()
TOLERANCE = 2.e-13


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(source, work):
    text = source.read_bytes()
    declarations = list(re.finditer(rb"^void WallFunctions::wall_function_s\(", text, re.M))
    if len(declarations) != 1:
        raise RuntimeError("missing or ambiguous WallFunctions::wall_function_s definition")
    start = declarations[0].start()
    end = text.index(b"\n}", start) + 2
    fragment = work / "legacy_wall.inc"
    fragment.write_bytes(text[start:end] + b"\n")
    return {"name": "WallFunctions::wall_function_s", "line": 1+text.count(b"\n", 0, start),
            "extracted_sha256": digest(fragment)}


def execute(work, log_name, command, **kwargs):
    with (work / log_name).open("w") as log:
        status = subprocess.run(command, cwd=work, stdout=log, stderr=subprocess.STDOUT,
                                timeout=120, **kwargs)
    if status.returncode:
        raise RuntimeError(f"wall replay failed, see {work/log_name}")


def numbers(line, count):
    row = list(map(float, line.split()))
    if len(row) != count or not all(map(math.isfinite, row)):
        raise RuntimeError(f"invalid wall sample {line!r}")
    return row


def replay(args):
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    native = args.source.resolve() / "vwis2.0/WallFunctions.C"
    harness = Path(__file__).with_name("WallReplay.cpp").resolve()
    binary = args.exe.resolve()
    report = {"method": extract(native, work), "ranks": args.ranks, "tolerance": TOLERANCE,
              "file_sha256": {p.name: digest(p) for p in (native, harness, Path(__file__), binary)}}
    build = shlex.split(args.cxx) + ["-std=c++17", "-O0", "-fno-fast-math", "-ffp-contract=off",
                                     "-I", str(work), str(harness), "-o", str(work/"wall_replay")]
    launch = [] if args.ranks == 1 else [args.mpi_exec, "-n", str(args.ranks)]
    commands = {"build": build, "port": launch + [str(binary)], "reference": ["./wall_replay"]}
    (work / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
    execute(work, "build.log", commands["build"])
    execute(work, "port.log", commands["port"], env=dict(os.environ, AVWIS_CHECK_WALL_PROFILES="1"))
    samples = [numbers(line.split(maxsplit=1)[1], len(INPUTS)+len(OUTPUTS))
               for line in (work/"port.log").read_text().splitlines() if line.startswith("wall-sample ")]
    if len(samples) != 9:
        raise RuntimeError(f"expected nine valid samples, found {len(samples)} in {work/'port.log'}")
    payload = "".join(" ".join(map(repr, row[:len(INPUTS)])) + "\n" for row in samples)
    execute(work, "reference.log", commands["reference"], input=payload.encode("ascii"))
    reference = [numbers(line, len(OUTPUTS)) for line in (work/"reference.log").read_text().splitlines()]
    if len(reference) != len(samples):
        raise RuntimeError("incomplete reference evaluation")
    columns = INPUTS + [f"{k}_{source}" for source in ("port", "native", "error") for k in OUTPUTS]
    errors = []
    with (work/"samples.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for row, expected in zip(samples, reference):
            delta = [abs(a-b) for a,b in zip(row[len(INPUTS):], expected)]
            writer.writerow(row+expected+delta)
            errors.append(delta)
    maxima = dict(zip(OUTPUTS, map(max, zip(*errors))))
    report.update(samples=len(samples), max_abs_error=maxima,
                  scope="Valid local smooth and rough profiles only. No force integration or turbulence model.")
    (work/"audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if max(maxima.values()) > TOLERANCE:
        raise RuntimeError(f"wall profile mismatch, see {work/'samples.csv'}")
    print(f"VWiS wall samples {len(samples)} max errors {maxima}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--mpi-exec", default="mpiexec")
    options = parser.parse_args()
    if options.ranks < 1:
        parser.error("--ranks must be positive")
    replay(options)
