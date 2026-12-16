"""Require spatial convergence on three meshes for the steady 3D mapped MMS."""
import argparse
import json
import math
from pathlib import Path
import subprocess

FIELDS = ("advection", "stress", "pressure_operator", "joint_velocity", "joint_pressure", "joint_flux")
N = (8, 16, 32)
LIMITS = (1.8, 1.6)


def audit(exe, ranks, backend, launcher, postflags):
    reports = []
    for n in N:
        run = subprocess.run([*launcher, str(exe), *postflags, f"n={n}"],
                             text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if run.returncode:
            raise RuntimeError(run.stdout)
        text = [line.removeprefix("MMS ") for line in run.stdout.splitlines()
                if line.startswith("MMS {")]
        if len(text) != 1:
            raise AssertionError(run.stdout)
        report = json.loads(text[0])
        if (report["n"] != n or report["ranks"] != ranks
                or (backend and report["backend"] != backend)
                or not math.isclose(report["time"], 0.0012, rel_tol=0, abs_tol=1e-17)
                or not 0 <= report["max_divergence"] <= 1e-10
                or set(report["errors"]) != set(FIELDS)):
            raise AssertionError(report)
        reports.append(report)

    rates = {}
    for field in FIELDS:
        errors = [report["errors"][field] for report in reports]
        if any(len(pair) != 2 or any(not math.isfinite(x) or x <= 0 for x in pair)
               for pair in errors):
            raise AssertionError(f"{field}: invalid error sequence {errors}")
        rates[field] = [[math.log2(coarse/fine) for coarse, fine in zip(a, b)]
                        for a, b in zip(errors, errors[1:])]
    print(json.dumps({"reports": reports, "rates": rates}, indent=2))
    for field, pairs in rates.items():
        for refinement, pair in enumerate(pairs):
            if any(order < threshold for order, threshold in zip(pair, LIMITS)):
                raise AssertionError(f"{field} {N[refinement]}->{N[refinement+1]} order {pair}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--backend", choices=("CPU", "CUDA"))
    parser.add_argument("--mpi-postflag", action="append", default=[])
    parser.add_argument("--launcher", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    audit(args.exe.resolve(), args.ranks, args.backend, args.launcher, args.mpi_postflag)
