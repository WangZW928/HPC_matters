"""Check single-body mirror remapping, restart contracts and disabled runs."""
import argparse
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, check, compare, rows, run
from fsi_audit import read, translation
from load_audit import read_history


def exercise(args):
    work = args.work.resolve()
    work.mkdir()
    run([sys.executable, "-B", str(CASES / "make_cylinder.py"), "cylinder.ucd"], work, "surface")
    launch = ["mpiexec", "-n", str(args.ranks)] if args.ranks > 1 else []

    def flow(name, options, steps=18, expected=None, exe=None, case="oscillating_cylinder.in"):
        path = work / (name + ".csv")
        command = launch + [str((exe or args.exe).resolve()), str(CASES / case),
                            f"ibm.steps={steps}", f"ibm.output={path.name}"] + options
        run(command, work, name, expected)
        return path

    enabled = ["ibm.mirror_remap=1"]
    plain = read_history(flow("plain", []))[0]
    disabled = read_history(flow("disabled", ["ibm.mirror_remap=0"]))[0]
    if args.ranks == 1:
        check(plain == disabled, "disabled mode changed history")
    else:
        compare(plain, disabled, "disabled")
    actual = read_history(flow("remap", enabled))[0]
    check(len(actual) == 19 and sum(r["newly_covered"] for r in actual) > 0 and
          sum(r["newly_revealed"] for r in actual) > 0, "incomplete moving trajectory")
    check(abs(plain[1]["Cl"] - actual[1]["Cl"]) > 1.e-6, "missing remap effect")
    if args.compare:
        for case in ("disabled", "remap"):
            compare(rows(work / (case + ".csv")), rows(args.compare / (case + ".csv")), case)
    first = rows(flow("first", enabled+["ibm.checkpoint=state"], 8))
    second = rows(flow("second", enabled+["ibm.restart=state"]))
    compare(first+second, actual, "restart")
    if args.ranks == 1:
        check(first+second == actual, "serial mirror restart changed history")
    if args.full:
        mismatch = "incompatible format, geometry, surface or configuration"
        flow("bad_restart", ["ibm.restart=state"], expected=mismatch)
        conflicts = ("viscosity=0", "stationary_increment=1", "persistent_increment=1",
                     "thin=1", "wallfunction=1")
        for i, option in enumerate(conflicts):
            flow(f"bad_{i}", enabled+["ibm."+option], expected="mirror_remap requires",
                 case="static_cylinder.in")
        flow("flag", ["ibm.mirror_remap=2"], expected="ibm.mirror_remap requires")
        coupled = flow("fsi", enabled, 3, case="fsi_cylinder.in")
        translation(read(coupled, 0, 3), 0.01, True)
    if args.previous:
        old = rows(flow("old", ["ibm.checkpoint=old-state"], 8, exe=args.previous))
        resumed = rows(flow("old_resumed", ["ibm.restart=old-state"]))
        check(old+resumed == plain, "old no-slip checkpoint changed history")
        flow("changed", enabled+["ibm.restart=old-state"],
             expected="incompatible format, geometry, surface or configuration")
    print("mirror motion and restart checks passed", work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--work", type=Path, help="new directory to retain all records")
    output.add_argument("--work-root", type=Path, help="existing directory for a temporary test")
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--previous", type=Path, help="previous executable for the old checkpoint")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--full", action="store_true", help="include rejected options and strong FSI")
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("provide positive --ranks")
    if args.work_root:
        with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as scratch:
            args.work = Path(scratch) / "remap"
            exercise(args)
    else:
        exercise(args)
