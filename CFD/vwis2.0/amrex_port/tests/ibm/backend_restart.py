"""Compare a CPU reference to a CPU -> MPI -> CUDA restart chain."""

import argparse
import csv
import math
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, INTEGER_COLUMNS, check, close, run


def audit(cpu, mpi, cuda, ranks, work):
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "surface")
    key = "tandem.in"

    def solve(name, command, start, stop, *options):
        paths = {body: work/f"{name}-{body}.csv" for body in ("front", "rear")}
        output = [f"ibm.{body}.output={p}" for body, p in paths.items()]
        run(command+[str(CASES/key), f"ibm.steps={stop}"]+output+list(options), work, name)
        result = {}
        for body, path in paths.items():
            with path.open(newline="", encoding="ascii") as stream:
                rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
            check([r["step"] for r in rows] == list(range(start, stop+1)), f"{name}: time levels")
            check(all(math.isfinite(v) for r in rows for v in r.values()), f"{name}: nonfinite")
            result[body] = rows
        return result

    reference = solve("reference", [cpu], 0, 6)
    prefix = solve("prefix", [cpu], 0, 2, "ibm.checkpoint=cpu.chk")
    middle = solve("parallel", ["mpiexec", "-n", str(ranks), mpi], 3, 4, "ibm.restart=cpu.chk",
                   "ibm.checkpoint=mpi.chk", "ibm.max_grid_size=8")
    suffix = solve("device", [cuda], 5, 6, "ibm.restart=mpi.chk", "ibm.max_grid_size=12")
    maxima = {"structure": 0., "loads": 0., "other": 0.}
    for body, expected in reference.items():
        actual = prefix[body]+middle[body]+suffix[body]
        for a, b in zip(actual, expected):
            check(a.keys() == b.keys(), "schema changed on restart")
            for k, value in b.items():
                if k == "projection_iterations":
                    continue
                group = "other"
                if k in INTEGER_COLUMNS or k == "fsi_iterations" or k.startswith("fsi_area_"):
                    close(a[k], value, 0, k)
                elif "force" in k or "moment" in k or k in ("Cd", "Cl"):
                    group = "loads"
                elif k.startswith(("velocity_", "position_", "fsi_")):
                    group = "structure"
                maxima[group] = max(maxima[group], abs(a[k]-value))
                close(a[k], value, 1.e-8 if group == "loads" else 2.e-10, k, 1.e-10)
    print("CPU -> MPI -> CUDA maximum absolute differences", maxima)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "mpi", "cuda", "work-root"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=4)
    args = parser.parse_args()
    if args.ranks < 2:
        parser.error("use at least two MPI ranks")
    with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as directory:
        audit(*(str(path.resolve()) for path in (args.cpu, args.mpi, args.cuda)), args.ranks, Path(directory))
