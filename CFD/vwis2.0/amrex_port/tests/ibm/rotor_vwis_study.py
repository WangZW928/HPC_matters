"""Audit matched full turns or shaft starts with the VWiS timing options."""

import argparse
import json
import math
from pathlib import Path

from rotor_feedback import audit, close, require, same_trajectory
from rotor_implicit import check_shaft
from rotor_torque_study import MODES, WIDTHS, read, revolution_statistics
from shaft_applied import SHEAR_COLUMNS, check_shear


def turns(work, width, count):
    dt = 2 * math.tau / count
    wall = math.sin(.5*dt)/dt
    histories, results = [], {}
    for mode in ("indexed", "vwis"):
        rows = read(work / f"turn-{width}-{mode}.csv", width, count, speed=.5, angle=0.)
        for step, row in enumerate(rows):
            close(row["rotor_angle"], .5*dt*step, "prescribed angle", 2.e-12)
            close(row["rotor_wall_omega"], wall if mode == "vwis" else .5, mode+" wall speed", 2.e-14)
        results[mode] = revolution_statistics(rows, width, count, persistent=True)
        histories.append(rows)
    geometry = ("solid", "forced", "newly_covered", "newly_revealed")
    results["different_counts"] = [i for i, (a, b) in enumerate(zip(*histories))
                                   if any(a[k] != b[k] for k in geometry)]
    results["max_phase_difference"] = max(abs(a["rotor_angle"]-b["rotor_angle"])
                                          for a, b in zip(*histories))
    require(not results["different_counts"] and results["max_phase_difference"] == 0.,
            "different geometry in paired wall speed histories")
    results["wall_rate"] = wall
    return results


def drift(work, width, count):
    """Locate classification differences in the original cumulative-angle control."""
    dt = 2 * math.tau / count
    rows = {}
    for mode in ("analytic", "vwis"):
        data = read(work / f"turn-{width}-{mode}.csv", width, count, speed=.5, angle=0.)
        audit(data, None, dt=dt, hold=count, require_decomposition=True)
        for old, new in zip(data, data[1:]):
            require(new["solid"]-old["solid"] == new["newly_covered"]-new["newly_revealed"],
                    f"{mode}: mask transition imbalance")
        rows[mode] = data
    delta = [a["rotor_angle"]-b["rotor_angle"] for a, b in zip(rows["analytic"], rows["vwis"])]
    keys = ("solid", "forced", "newly_covered", "newly_revealed")
    different = [i for i, (a, b) in enumerate(zip(rows["analytic"], rows["vwis"]))
                 if any(a[k] != b[k] for k in keys)]
    return dict(max_phase_difference=max(map(abs, delta)), final_phase_difference=delta[-1],
                different_counts=different,
                sector_solid={mode: [int(r["solid"]) for r in data[::count//3]]
                              for mode, data in rows.items()})


def starts(endpoint, trapezoidal, width, count, *, zero_only=False):
    dt, hold = .36/count, 5*count//18
    results = []
    for mode in ("surface", "reaction"):
        for torque in (("0",) if zero_only else ("-0.03", "0", "0.03")):
            name = f"{mode}-{width}-{count}-{torque}.csv"
            case = dict(source=mode, external=float(torque))
            locked = []
            for rule, work in (("endpoint", endpoint), ("trapezoidal", trapezoidal)):
                rows = read(work / name, width, count)
                close(rows[hold]["time"], .1, "release time")
                close(rows[-1]["time"], .36, "end time")
                check_shear(rows, enabled=any(k in rows[0] for k in SHEAR_COLUMNS))
                stats = check_shaft(rows, MODES[mode], hold=hold, dt=dt, applied_torque=float(torque),
                                    trapezoidal=rule == "trapezoidal")
                stats["trials"] = sum(stats["iterations"])
                stats["max_divergence"] = max(row["divergence"] for row in rows)
                stats["angle"] = rows[-1]["rotor_angle"]
                case[rule] = stats
                locked.append([{key: val for key, val in row.items() if key not in SHEAR_COLUMNS}
                               for row in rows[:hold+1]])
            same_trajectory(*locked, common=True, tol=2.e-9)
            case["omega_change"] = case["trapezoidal"]["omega"] - case["endpoint"]["omega"]
            results.append(case)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=WIDTHS, required=True)
    commands = parser.add_subparsers(dest="test", required=True)
    for name in ("turns", "drift"):
        rotor = commands.add_parser(name)
        rotor.add_argument("work", type=Path)
        rotor.add_argument("--steps", type=int, default=480, choices=(480, 960))
    shaft = commands.add_parser("starts")
    shaft.add_argument("endpoint", type=Path)
    shaft.add_argument("trapezoidal", type=Path)
    shaft.add_argument("--steps", type=int, default=144, choices=(144, 288))
    shaft.add_argument("--zero-only", action="store_true", help="compare the two unloaded shafts")
    args = parser.parse_args()
    if args.test == "turns":
        data = turns(args.work, args.width, args.steps)
    elif args.test == "drift":
        data = drift(args.work, args.width, args.steps)
    else:
        data = starts(args.endpoint, args.trapezoidal, args.width, args.steps, zero_only=args.zero_only)
    status = "DIAGNOSTIC" if args.test == "drift" else "PASS"
    print(json.dumps(dict(status=status, width=args.width, steps=args.steps, results=data),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
