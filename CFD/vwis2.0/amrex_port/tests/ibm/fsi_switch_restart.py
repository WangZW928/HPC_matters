"""Restart on both sides of a mask change driven by the accepted FSI solution."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, INTEGER_COLUMNS, check, close, run
from fsi_audit import read, translation


def audit(args, work, initial, event, remap):
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "surface")

    def solve(name, command, first, last, *options):
        path = work/f"{name}.csv"
        run(command+[str(CASES/"fsi_cylinder.in"), f"ibm.steps={last}", f"ibm.output={path}",
                     f"ibm.initial_displacement=0 {initial} 0", f"ibm.mirror_remap={int(remap)}",
                     *options], work, name)
        return read(path, first, last)

    ref = solve("reference", [args.cpu], 0, 6)
    translation(ref, initial, True)
    changed = [i for i, row in enumerate(ref) if row["newly_covered"] or row["newly_revealed"]]
    check(changed == [3] and ref[3][event] == 8, "expected an eight-cell switch on step three")
    prefix = solve("cpu", [args.cpu], 0, 2, "ibm.checkpoint=before")
    middle = solve("mpi", ["mpiexec", "-n", str(args.ranks), args.mpi], 3, 3,
                   "ibm.max_grid_size=8", "ibm.restart=before", "ibm.checkpoint=after")
    tail = solve("cuda", [args.cuda], 4, 6, "ibm.max_grid_size=12", "ibm.restart=after")
    chain = prefix+middle+tail
    translation(chain, initial, True)
    maxima = {"structure": 0., "loads": 0., "other": 0.}
    for a, b in zip(chain, ref):
        check(a.keys() == b.keys(), "schema changed on restart")
        for key, value in b.items():
            if key == "projection_iterations":
                continue
            group = "other"
            if key in INTEGER_COLUMNS or key == "fsi_iterations":
                close(a[key], value, 0, key)
            elif "force" in key or "moment" in key or key in ("Cd", "Cl"):
                group = "loads"
            elif key.startswith(("velocity_", "position_", "fsi_")):
                group = "structure"
            maxima[group] = max(maxima[group], abs(a[key]-value))
            close(a[key], value, 1.e-8 if group == "loads" else 2.e-10, key, 1.e-10)
    return dict(initial=initial, event=event, mirror_remap=remap, max_difference=maxima,
                positions=[r["position_y"] for r in chain[2:5]],
                lift=[r["Cl"] for r in chain[2:5]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "mpi", "cuda", "work-root"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=4)
    args = parser.parse_args()
    if args.ranks < 2:
        parser.error("use at least two MPI ranks")
    for name in ("cpu", "mpi", "cuda"):
        setattr(args, name, str(getattr(args, name).resolve()))
    results = []
    for remap in (False, True):
        for q, event in ((.0245, "newly_revealed"), (-.027, "newly_covered")):
            with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as scratch:
                results.append(audit(args, Path(scratch), q, event, remap))
    print(json.dumps(results, allow_nan=False, indent=2))
