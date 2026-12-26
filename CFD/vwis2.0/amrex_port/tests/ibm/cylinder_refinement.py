"""Run a matched cylinder refinement series and retain every load history."""
import argparse
import json
import math
from pathlib import Path
import sys

from cylinder_audit import CASES, check, rows, run
from load_audit import audit


def series(exe, work, axis, increment, shear, remap=False):
    work.mkdir()
    run([sys.executable, "-B", str(CASES / "make_cylinder.py"), "cylinder.ucd"], work, "surface")
    levels = []
    counts = [(8, 24), (8, 48), (8, 96)] if axis == "time" else [(8, 24), (12, 24), (18, 24)]
    for n, steps in counts:
        name = f"d{n}-s{steps}"
        path = work / f"{name}.csv"
        dt = 0.12 / steps
        run([str(exe), str(CASES / "static_cylinder.in"), f"ibm.n_cell={6*n} {4*n} {n//2}",
             f"ibm.steps={steps}", f"ibm.dt={dt}", f"ibm.output={path.name}",
             f"ibm.stationary_increment={int(increment)}", f"ibm.mirror_remap={int(remap)}",
             f"ibm.shear_scheme={shear}"], work, name)
        history = rows(path)
        check(len(history) == steps+1, f"{name}: incomplete history")
        for row in history:
            check(row["fluid"]+row["forced"]+row["solid"] == 12*n**3, f"{name}: grid mismatch")
            check(abs(row["Cl"]) <= 1e-10*max(1, abs(row["Cd"])), f"{name}: asymmetric lift")
        levels.append((dt if axis == "time" else 1/n, path))
    report = audit(levels, 0.06, 0.12, axis=axis)
    report["stationary_increment"] = increment
    report["shear_scheme"] = shear
    report["mirror_remap"] = remap
    with (work/"audit.json").open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    comparison = report["comparisons"][0]
    print("Cd time-window mean", [level["statistics"]["Cd"]["mean"] for level in report["levels"]])
    print("Cd trace differences", comparison["trace_rms"]["Cd"])
    if increment and axis == "time":
        order = comparison["trace_rms"]["Cd"]["observed_order"]
        check(order is not None and 0.85 <= order <= 1.15, "expected first-order Cd time behavior")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path, help="new directory for CSV and JSON")
    parser.add_argument("--axis", choices=("space", "time"), default="time")
    scheme = parser.add_mutually_exclusive_group()
    scheme.add_argument("--stationary-increment", action="store_true")
    scheme.add_argument("--mirror-remap", action="store_true")
    parser.add_argument("--shear", choices=("linear_fit", "quadratic"), default="linear_fit")
    args = parser.parse_args()
    series(args.exe.resolve(), args.work.resolve(), args.axis, args.stationary_increment, args.shear, args.mirror_remap)
