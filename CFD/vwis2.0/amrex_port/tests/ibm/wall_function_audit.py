"""Exercise VWiS wall profiles, motion, no-slip initialization and restart identity."""
import argparse
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, check, compare, rows, run
from load_audit import read_history

def exercise(args):
    directory = args.work.resolve()
    directory.mkdir()
    run([sys.executable, "-B", str(CASES / "make_cylinder.py"), "cylinder.ucd"], directory, "surface")
    launch = ["mpiexec", "-n", str(args.ranks)] if args.ranks > 1 else []
    inlet = str(CASES / "oscillating_cylinder.in")
    # Small positive viscosity exercises both high-y+ branches.
    full = 18
    cut = 8
    def flow(name, options, steps=full, expected=None, exe=None, viscosity=1.e-5):
        path = directory / (name + ".csv")
        command = launch + [str((exe or args.exe).resolve()), inlet, f"ibm.viscosity={viscosity}",
                            f"ibm.steps={steps}", f"ibm.output={path.name}"] + options
        run(command, directory, name, expected)
        if expected is None:
            return rows(path)

    smooth = ["ibm.wallfunction=1"]
    rough = smooth + ["ibm.roughness_size=0.001"]
    data = {}
    for case, options in (("noslip", []), ("smooth", smooth), ("rough", rough)):
        flow(case, options)
        history = read_history(directory / (case + ".csv"))[0]
        check(len(history)==full+1 and sum(r["newly_covered"] for r in history)>0 and
              sum(r["newly_revealed"] for r in history)>0, "missing complete moving trajectory")
        compare(history[:1], data.get("noslip", history)[:1], "no-slip initialization")
        if args.compare:
            baseline = read_history(args.compare / (case + ".csv"))[0]
            compare(history, baseline, case)
            print(case, "backend max Cd Cl",
                  *(max(abs(a[key]-b[key]) for a,b in zip(history,baseline)) for key in ("Cd","Cl")))
        data[case] = history

    for a,b in (("noslip","smooth"), ("smooth","rough")):
        delta = max(abs(x["Cl"]-y["Cl"]) for x,y in zip(data[a],data[b]))
        check(delta>1.e-6, "wall profile has no measurable effect on lift")
        print(a,b,"max Cl change",delta)

    first = flow("first", rough+["ibm.checkpoint=rough-state"], cut)
    second = flow("second", rough+["ibm.restart=rough-state"])
    compare(first+second, data["rough"], "rough restart")
    if args.ranks == 1:
        check(first+second == data["rough"],"serial wall restart changed accepted history")
    if args.full:
        for label, changes in (("missing", []), ("smooth", smooth),
                               ("different", smooth+["ibm.roughness_size=0.002"])):
            flow("bad_restart_"+label, changes+["ibm.restart=rough-state"],
                 expected="incompatible format, geometry, surface or configuration")
        for label, options, expected in (
            ("negative", smooth+["ibm.roughness_size=-1"], "roughness_size"),
            ("disabled", ["ibm.roughness_size=0.1"], "roughness_size"),
            ("oversized", smooth+["ibm.roughness_size=100"], "Invalid IBM wall profile"),
            ("flag", ["ibm.wallfunction=2"], "ibm.wallfunction requires")):
            flow("bad_"+label, options, expected=expected)
        flow("zero_viscosity", smooth, expected="positive viscosity", viscosity=0)
    if args.previous:
        old = flow("old", ["ibm.checkpoint=old-state"], cut, exe=args.previous)
        resumed = flow("old_resumed", ["ibm.wallfunction=0","ibm.restart=old-state"])
        check(old+resumed == data["noslip"],"old no-slip checkpoint changed history")
        flow("implicit_change", smooth+["ibm.restart=old-state"],
             expected="incompatible format, geometry, surface or configuration")
        print("old no-slip checkpoint and disabled profile match bit for bit")
    print("wall profile motion and restart checks passed",directory)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--work", type=Path, help="new directory to retain all records")
    output.add_argument("--work-root", type=Path, help="existing directory for a temporary test")
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--previous", type=Path, help="previous no-slip executable to create a checkpoint")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--full", action="store_true", help="include invalid input and restart tests")
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("provide positive --ranks")
    if args.work_root:
        with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as scratch:
            args.work = Path(scratch) / "wall"
            exercise(args)
    else:
        exercise(args)
