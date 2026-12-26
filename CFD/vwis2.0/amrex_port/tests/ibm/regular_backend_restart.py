"""Move the old-time inlet history between backends at initialization and step one."""

import argparse
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, check, run
from face_cli_audit import compare, read


def audit(args, work):
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "surface")
    cpu = [str(args.cpu.resolve())]
    mpi = ["mpiexec", "-n", str(args.ranks), str(args.mpi.resolve())]
    cuda = [str(args.cuda.resolve())]

    def solve(name, command, start, last, *options):
        path = work/(name+".csv")
        run(command+[str(CASES/"static_cylinder.in"), f"ibm.steps={last}", f"ibm.output={path}",
                     "ibm.load_scheme=legacy_faces", "ibm.projection_scheme=legacy_regular",
                     "ibm.momentum_scheme=legacy_cn", *options], work, name)
        return read(path, start, last, True)

    ref = solve("continuous", cpu, 0, 4)
    first = solve("initial", cpu, 0, 0, "ibm.checkpoint=initial")
    second = solve("one", mpi, 1, 1, "ibm.restart=initial", "ibm.checkpoint=one",
                   "ibm.max_grid_size=8")
    third = solve("device", cuda, 2, 4, "ibm.restart=one", "ibm.max_grid_size=12")
    history = first+second+third
    check(all(x.keys() == y.keys() for x, y in zip(ref, history)), "unexpected restart columns")
    compare(ref, history)
    for n, row in enumerate(history):
        check(row["regular_projected"] == int(n > 0), "incorrect seed state")
        if n:
            check(0 < row["momentum_iterations"] <= 40 and row["momentum_residual"] <= 1.e-12
                  and row["divergence"] <= 1.e-10, "failed solve after restart")
    print("Maximum absolute force and moment difference",
          max(abs(x[k]-y[k]) for x, y in zip(ref, history) for k in x
              if "_force_" in k or "_moment_" in k))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "mpi", "cuda", "work-root"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=4)
    args = parser.parse_args()
    if args.ranks < 2:
        parser.error("at least two MPI ranks required")
    with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as scratch:
        audit(args, Path(scratch))
