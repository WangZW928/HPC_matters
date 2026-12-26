#!/usr/bin/env python3
"""Replay positive-history stationary face samples using unedited VWiS fragments."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

from wall_replay import digest, numbers

NAMES = "pressure shear mean_shear UV VW WU u_rel v_rel w_rel".split()
TOLERANCE = 2.e-12


def extract(root, work):
    fragments = []

    def section(path, start, end, include_end=False):
        data = (root / path).read_bytes()
        if data.count(start) != 1:
            raise RuntimeError(f"ambiguous source anchor {start!r}")
        i = data.index(start)
        j = data.index(end, i) + (len(end) if include_end else 0)
        fragments.append(dict(source=path, first=1+data.count(b"\n", 0, i),
                              last=1+data.count(b"\n", 0, j),
                              sha256=hashlib.sha256(data[i:j]).hexdigest()))
        return data[i:j] + b"\n"

    ibm = "ImmersedBoundary.C"
    methods = section("WallFunctions.C", b"void WallFunctions::noslip(", b"\n}", True)
    methods += section("WallFunctions.C", b"void WallFunctions::wall_function_s(", b"\n}", True)
    methods += section(ibm, b"double ImmersedBoundary::ContravariantReynoldsStress(", b"\n}", True)
    (work / "native_methods.inc").write_bytes(methods)
    sample = section(ibm, b"Uc.x = (lucat[kp1][jp1][ip1].x * sk1", b"double dp_dx, dp_dy, dp_dz;")
    sample += section(ibm, b"if (d_averaging) {\n                    Cmpnts tmp;",
                      b"p[k][j][i] = (cv1 * sk1 + cv2 * sk2 + cv3 * sk3);", True)
    (work / "native_surface.inc").write_bytes(sample)
    return fragments


def replay(args):
    root = args.source.resolve() / "vwis2.0"
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    harness = Path(__file__).resolve().with_name("SurfaceStatsReplay.cpp")
    binary = args.exe.resolve()
    report = {"fragments": extract(root, work), "ranks": args.ranks, "tolerance": TOLERANCE,
              "file_sha256": {p.name: digest(p) for p in
                              (root / "ImmersedBoundary.C", root / "WallFunctions.C",
                               harness, Path(__file__), binary)}}
    commands = {
        "build": shlex.split(args.cxx) + ["-std=c++17", "-O0", "-ffp-contract=off",
                  "-fno-fast-math", "-I", str(work), str(harness), "-o", "native_surface"],
        "port": ([] if args.ranks == 1 else [args.mpi_exec, "-n", str(args.ranks)]) + [str(binary)],
        "native": ["./native_surface"],
    }
    (work / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")

    def run(name, **kwargs):
        log = work / (name + ".log")
        with log.open("w") as output:
            job = subprocess.run(commands[name], cwd=work, stdout=output, stderr=subprocess.STDOUT,
                                 timeout=180, **kwargs)
        if job.returncode:
            raise RuntimeError(f"failed {name}, see {log}")
        return log.read_text().splitlines()

    run("build")
    lines = run("port", env=dict(os.environ, AVWIS_SURFACE_SAMPLES="1"))
    samples = [numbers(line.split(maxsplit=1)[1], 56+len(NAMES))
               for line in lines if line.startswith("surface-sample ")]
    if len(samples) != 12:
        raise RuntimeError(f"expected 12 stationary records, got {len(samples)}")
    inputs = "".join(" ".join(map(repr, row[:56])) + "\n" for row in samples)
    (work / "inputs.txt").write_text(inputs)
    native = [numbers(line, len(NAMES)) for line in run("native", input=inputs.encode("ascii"))]
    if len(native) != len(samples):
        raise RuntimeError("incomplete reference output")
    errors = []
    with (work / "samples.csv").open("x", newline="") as output:
        writer = csv.writer(output)
        writer.writerow([f"{field}_{source}" for source in ("port", "native", "abs")
                         for field in NAMES])
        for sample, expected in zip(samples, native):
            delta = [abs(x-y) for x, y in zip(sample[56:], expected)]
            writer.writerow(sample[56:] + expected + delta)
            errors.append(delta)
    maxima = dict(zip(NAMES, map(max, zip(*errors))))
    report.update(rows=len(samples), max_abs_error=maxima,
                  scope="Stationary three-donor samples with two accepted histories. No flow solve or writer.")
    (work / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if max(maxima.values()) > TOLERANCE:
        raise RuntimeError(f"surface mismatch, see {work/'samples.csv'}")
    print("Stationary surface samples passed", maxima)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--mpi-exec", default="mpiexec")
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("provide positive --ranks")
    replay(args)
