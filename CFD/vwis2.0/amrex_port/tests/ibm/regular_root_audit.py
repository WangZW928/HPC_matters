"""Compare production moving-wall coupling with independent bracketed velocity roots."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, DT, check, close, run
from face_cli_audit import read

AREA = .625
SEARCH = .04
ROOT_TOL = 5.e-13
PROBE = 5.e-12
TOLERANCES = (1.e-9, 1.e-11)


def defects(x, v, force, history):
    # Substitute directly in the two BDF2 equations. Solve their linear
    # residual system to recover the unrelaxed correction at fixed load.
    (prior_x, prior_v), (old_x, old_v) = history[-2:]
    kinematic = (3*x-4*old_x+prior_x)/(2*DT)-v
    dynamic = (3*v-4*old_v+prior_v)/(2*DT)+.4*v+4*x-.01*force
    a = 1.5/DT
    dv = (dynamic-4*kinematic/a)/(a+.4+4/a)
    return (kinematic+dv)/a, dv


def fluid(row):
    check(0 <= row["divergence"] <= 1.e-10, "unconverged projection")
    check(0 <= row["momentum_residual"] <= 1.e-12, "unconverged momentum")
    close(row["regular_net"], 0, 1.e-12, "incompatible pressure RHS")
    return {k: row[k] for k in ("divergence", "momentum_residual", "regular_net")}


def brackets(path):
    with path.open(newline="", encoding="ascii") as stream:
        trace = [{k: v if k == "stage" else float(v) for k, v in r.items()} for r in csv.DictReader(stream)]
    history = [(0., 0.)]*2
    roots = []
    for step in range(1, 5):
        rows = [r for r in trace if r["step"] == step]
        names = [r["stage"] for r in rows]
        check(6 <= len(rows) <= 53 and names[:2] == ["low", "high"] and
              names[-3:] == ["left", "right", "accepted"], "invalid root trace")
        for row in rows:
            check(all(math.isfinite(v) for k, v in row.items() if k != "stage"), "nonfinite root trace")
            fluid(row)
            close(row["force"], 2*(row["pressure"]+row["viscous"])/AREA, 1.e-12, "root load")
            dx, dv = defects(row["x"], row["v"], row["force"], history)
            close(row["g"], dv, 2.e-16, "root equation")
            close(dx, dv*DT/1.5, 2.e-18, "root kinematics")
        lo, hi = rows[:2]
        check(lo["v"] == -SEARCH and hi["v"] == SEARCH and lo["g"] < 0 < hi["g"],
              "missing initial bracket")
        for point in rows[2:-3]:
            check(point["stage"] in ("secant", "midpoint") and lo["v"] < point["v"] < hi["v"],
                  "candidate outside shrinking bracket")
            if point["stage"] == "midpoint":
                close(point["v"], (lo["v"]+hi["v"])/2, 2.e-16, "midpoint")
            else:
                secant = (lo["v"]*hi["g"]-hi["v"]*lo["g"])/(hi["g"]-lo["g"])
                close(point["v"], secant, 2.e-16, "secant")
            if abs(point["g"]) <= ROOT_TOL:
                check(point is rows[-4], "solver continued past the first root")
            elif point["g"] < 0:
                lo = point
            else:
                hi = point
        root, left, right, accepted = rows[-4:]
        check(abs(root["g"]) <= ROOT_TOL and abs(accepted["g"]) <= ROOT_TOL, "unresolved root")
        close(left["v"], root["v"]-PROBE, 1.e-17, "left probe")
        close(right["v"], root["v"]+PROBE, 1.e-17, "right probe")
        check(left["g"] < 0 < right["g"] and left["v"] < accepted["v"] < right["v"],
              "root lacks a local sign bracket")
        for k in ("x", "v"):
            close(accepted[k], root[k], 0, "candidate changed on commit")
        for k in ("force", "pressure", "viscous"):
            close(accepted[k], root[k], 1.e-9, "load changed on recomputation")
        history.append((accepted["x"], accepted["v"]))
        roots.append(dict(accepted, trials=len(rows), left=left["g"], right=right["g"],
                          width=right["v"]-left["v"]))
    check(sum(r["trials"] for r in roots) == len(trace), "unexpected steps in trace")
    return roots


def compare(rows, roots, tol):
    # These bounds apply only to the four-step cylinder. Allow for the
    # propagation of local stop errors and a finite fluid solve tolerance.
    limits = dict(v=8*tol+1.e-11, x=8*4*DT*tol+3.e-13,
                  pressure=800*tol+1.e-8, viscous=4*tol+1.e-10, force=3000*tol+5.e-8)
    history = [(0., 0.)]*2
    check(rows[0]["position_x"] == rows[0]["velocity_x"] == rows[0]["regular_projected"] == 0,
          "wrong production startup")
    steps = []
    for n, (row, root) in enumerate(zip(rows[1:], roots), 1):
        check(row["step"] == root["step"] == n and row["regular_native_replay"] == 0 and
              row["regular_projected"] == 1 and row["fsi_area_x"] == AREA, "wrong production mode")
        check(1 <= row["fsi_iterations"] <= 24, "invalid iteration count")
        close(row["time"], n*DT, 1.e-14, "time")
        p, shear = row["pressure_force_x"], row["viscous_force_x"]
        actual = dict(x=row["position_x"], v=row["velocity_x"], pressure=p, viscous=shear,
                      force=2*(p+shear)/AREA)
        dx, dv = defects(actual["x"], actual["v"], actual["force"], history)
        defect = max(abs(dx), abs(dv))
        close(row["fsi_residual"], defect, 2.e-14, "unrelaxed production defect")
        check(defect <= tol+2.e-14 and row["fsi_residual"] <= tol, "premature strong acceptance")
        delta = {k: actual[k]-root[k] for k in actual}
        for key, difference in delta.items():
            close(difference, 0., limits[key], f"root difference at {n}, {key}")
        history.append((actual["x"], actual["v"]))
        steps.append(dict(step=n, iterations=row["fsi_iterations"], reported=row["fsi_residual"],
                          defect=defect, actual=actual, delta=delta, fluid=fluid(row)))
    check(any(r["iterations"] > 1 for r in steps), "missing strong iterations")
    maximum = {k: max(abs(r["delta"][k]) for r in steps) for k in limits}
    result = dict(tolerance=tol, limits=limits, max_abs_delta=maximum, steps=steps)
    print("tol", tol, "iterations", [r["iterations"] for r in steps], "max difference", maximum)
    return result


def audit(work, args):
    prefix = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "mesh")
    run(prefix+[str(args.probe.resolve())], work, "root")
    roots = brackets(work/"bracket.csv")
    print("root trials", [r["trials"] for r in roots], "brackets", [(r["left"], r["right"]) for r in roots])
    command = prefix+[str(args.exe.resolve()), str(CASES/"static_cylinder.in"),
                      "ibm.fsi=1", "ibm.dgf=1 0 0", "ibm.red_vel=2", "ibm.damp=.1", "ibm.mu_s=.01",
                      "ibm.load_scheme=legacy_faces", "ibm.legacy_force_scaling=1",
                      "ibm.projection_scheme=legacy_regular", "ibm.momentum_scheme=legacy_cn",
                      "ibm.regular_translation=moving_wall", "ibm.relaxation=.7", "ibm.aitken=1"]
    runs = []
    for tol in TOLERANCES:
        label = f"coupled_{tol:.0e}"
        run(command+["ibm.steps=4", "ibm.str=24", f"ibm.str_tol={tol}", f"ibm.output={label}.csv"],
            work, label)
        runs.append(compare(read(work/(label+".csv"), 0, 4, True), roots, tol))
    # Check trajectory convergence with tighter coupling, independently
    # of the production residual. Errors below the root/fluid resolution
    # are assessed by an absolute bound instead of a ratio.
    floors = dict(v=1.e-11, x=3.e-13, pressure=1.e-8, viscous=1.e-10, force=5.e-8)
    for k, floor in floors.items():
        coarse, fine = (result["max_abs_delta"][k] for result in runs)
        check(fine <= floor or fine < coarse, "no improvement in "+k)
    run(command+["ibm.steps=1", "ibm.str=2", "ibm.str_tol=1.e-11", "ibm.output=failed.csv",
                 "ibm.checkpoint=failed"], work, "failed", "FSI coupling did not converge")
    read(work/"failed.csv", 0, 0, True)
    check(not (work/"failed").exists(), "failed coupling published a checkpoint")
    report = dict(status="BRACKETED_MOVING_WALL_ROOTS", ranks=args.ranks, roots=roots,
                  comparison=runs, comparison_floors=floors,
                  scope="Same fluid operator, independent structural equation and scalar root search.")
    (work/"roots.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--work-root", type=Path, help="parent for temporary CTest output")
    destination.add_argument("--work", type=Path, help="new persistent directory for traces and report")
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("require positive ranks")
    if args.work:
        args.work.mkdir(parents=True)
        audit(args.work.resolve(), args)
    else:
        with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as tmp:
            audit(Path(tmp), args)
