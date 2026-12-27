"""Compare a locked rotor and two shaft load models at matched physical times."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

from rotor_feedback import (CASES, DAMPING, INERTIA, INTERFACE, PREFIX, audit, close,
                            reaction, require, same_trajectory)


MODES = {"fixed": None, "surface": "torque_x", "reaction": PREFIX + "torque"}
WIDTHS = (36, 54, 72)
COUNTS = (144, 288)


def simulate(exe, ranks, work, mode, width, count, *, increments=False):
    size = 8 * width // 9
    name = f"{mode}-{width}-{count}"
    command = ["mpiexec", "-n", str(ranks)] if ranks > 1 else []
    dt = (2 * math.tau if mode == "turn" else .36) / count
    command += [str(exe.resolve()), str(CASES / "rotor.in"), f"ibm.output={name}.csv",
                f"ibm.steps={count}", f"ibm.dt={dt}", f"ibm.n_cell={width} {size} {size}",
                "ibm.persistent_increment=1" if increments else "ibm.rotor_reaction=1"]
    if mode != "turn":
        command += ["ibm.rotor_omega=0"]
    if mode in ("surface", "reaction"):
        command += [f"ibm.rotor_inertia={INERTIA}", f"ibm.generator_damping={DAMPING}",
                    f"ibm.rotor_hold_steps={5*count//18}", f"ibm.shaft_torque={mode}"]
    with (work / f"{name}.log").open("x") as log:
        subprocess.run(command, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True)


def read(path, width, count, *, speed=0., increments=False):
    with path.open(newline="") as stream:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    require(len(rows) == count + 1, f"{path}: incomplete time history")
    require(all(row["fluid"] + row["forced"] + row["solid"] == width * (8*width//9)**2
                for row in rows), f"{path}: incorrect grid")
    require(all(0 <= row["divergence"] <= 1.e-9 for row in rows), f"{path}: projection")
    if increments:
        require(all(PREFIX + "recorded" not in row for row in rows), f"{path}: unexpected reaction")
    else:
        require(all(reaction(row, "recorded") == (i > 0) for i, row in enumerate(rows)),
                f"{path}: missing rotor reaction")
    close(rows[0]["rotor_omega"], speed, "initial speed")
    close(rows[0]["rotor_angle"], .07, "initial angle")
    return rows


def statistics(rows, mode, count):
    dt, hold = .36 / count, 5 * count // 18
    result = audit(rows, MODES[mode], dt=dt, hold=count if mode == "fixed" else hold)
    close(rows[hold]["time"], .10, "release time")
    close(rows[-1]["time"], .36, "end time")
    require(mode != "fixed" or result["switch_steps"] == 0, "locked rotor changed geometry")

    # The explicit shaft consumes left endpoints from .10 through .36-dt.
    # The diagnostic work in audit() instead uses the actual fluid increment
    # and its simultaneous angular displacement, at right endpoints.
    loads = rows[hold:-1]

    def integral(key):
        return dt * math.fsum(row[key] for row in loads)

    actual = rows[hold+1:]
    applied = dt * math.fsum(row["torque_used"] for row in actual)
    drag = DAMPING * (rows[-1]["rotor_angle"] - rows[hold]["rotor_angle"])
    close(applied - drag, INERTIA * rows[-1]["rotor_omega"], "net shaft impulse")
    if MODES[mode]:
        close(applied, integral(MODES[mode]), "integrated lagged torque")
    result.update(omega=rows[-1]["rotor_omega"], angle=rows[-1]["rotor_angle"],
                  surface_pressure=integral("pressure_moment_x"), surface_viscous=integral("viscous_moment_x"),
                  surface=integral("torque_x"), applied=applied, generator=drag,
                  covered=int(sum(row["newly_covered"] for row in actual)),
                  revealed=int(sum(row["newly_revealed"] for row in actual)))
    if PREFIX + "recorded" not in rows[0]:
        for key in ("reaction_work", "angular_budget_residual", "interface_residual"):
            del result[key]
        return result

    for previous, current in zip(rows[1:], rows[2:]):
        close(reaction(previous, "angular_after"), reaction(current, "angular_before"),
              "angular momentum between accepted states")
    body = {key: -math.fsum(reaction(row, key) for row in loads) for key in INTERFACE}
    close(sum(body.values()), integral(PREFIX + "torque"), "integrated body impulse")
    result.update(reaction=integral(PREFIX + "torque"), components=body,
                  work_difference=result["reaction_work"]-result["applied_work"],
                  seam=math.fsum(reaction(row, "seam") for row in actual),
                  max_surface_defect=max(abs(row["torque_x"]-reaction(row, "torque"))*dt for row in actual))
    return result


def revolution(work, width, count, exe, ranks):
    """Check the same angle span, retaining the transient first sector."""
    name = f"turn-{width}-{count}"
    dt = 2 * math.tau / count
    if exe:
        simulate(exe, ranks, work, "turn", width, count)
    rows = read(work / f"{name}.csv", width, count, speed=.5)
    result = audit(rows, None, dt=dt, hold=count)
    close(rows[-1]["rotor_angle"] - rows[0]["rotor_angle"], math.tau, "one revolution")
    covered = int(sum(r["newly_covered"] for r in rows))
    require(covered == sum(r["newly_revealed"] for r in rows) > 0, "unbalanced full-turn mask changes")
    sectors = []
    for index in range(3):
        first, last = index * count // 3, (index+1) * count // 3
        for key in ("solid", "forced"):
            require(rows[last][key] == rows[0][key], "threefold mask symmetry")
        # Both torques act on the same prescribed travel. Exclude the initial
        # projection and use the right endpoint for both samples.
        segment = rows[first+1:last+1]
        parts = {key: -.5 * math.fsum(reaction(row, key) for row in segment) for key in INTERFACE}
        body = dt * .5 * math.fsum(reaction(row, "torque") for row in segment)
        close(sum(parts.values()), body, "work by angular impulse components")
        sectors.append(dict(surface=dt * math.fsum(r["aero_power"] for r in segment),
                            reaction=body, components=parts))
    result.update(covered=covered, sectors=sectors, width=width, steps=count,
                  max_divergence=max(r["divergence"] for r in rows),
                  surface_work=sum(s["surface"] for s in sectors))
    close(result["reaction_work"], sum(s["reaction"] for s in sectors), "full revolution work")
    return result


def analyze(work, modes, increments):
    results, comparisons = [], []
    for count in COUNTS:
        grids = {}
        for width in WIDTHS:
            histories = {mode: read(work / f"{mode}-{width}-{count}.csv", width, count,
                                    increments=increments) for mode in modes}
            first = 5 * count // 18 + 1
            for mode in modes[1:]:
                same_trajectory(histories["fixed"][:first], histories[mode][:first], tol=2.e-9)
            grids[width] = {mode: statistics(rows, mode, count) for mode, rows in histories.items()}
            results.append(dict(width=width, steps=count, dt=.36/count, modes=grids[width]))
        for mode in modes:
            medium, fine = (grids[w][mode] for w in (54, 72))
            keys = ("omega", "surface_pressure", "surface_viscous", "surface", "applied", "generator")
            change = {key: fine[key]-medium[key] for key in keys}
            if not increments:
                change["reaction"] = fine["reaction"]-medium["reaction"]
                change["components"] = {k: fine["components"][k]-medium["components"][k] for k in INTERFACE}
            if mode != "fixed" and fine["omega"]:
                change["relative_omega"] = abs(change["omega"]/fine["omega"])
            comparisons.append(dict(steps=count, mode=mode, fine_minus_medium=change))
    return dict(cases=results, comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="CSV directory (new if running the solver)")
    parser.add_argument("--exe", type=Path, help="generate the 18 runs before analysis")
    parser.add_argument("--ranks", type=int, default=1, choices=(1, 4))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--increments", action="store_true", help="check 12 fixed and surface runs with persistent_increment")
    group.add_argument("--turns", action="store_true", help="compare four prescribed revolutions instead")
    args = parser.parse_args()
    if args.exe:
        args.work.mkdir(parents=True)
        subprocess.run([sys.executable, "-B", str(CASES / "make_rotor.py"), "rotor.ucd"],
                       cwd=args.work, check=True)
    if args.turns:
        report = [revolution(args.work, w, n, args.exe, args.ranks)
                  for w in (36, 54) for n in (480, 960)]
    else:
        modes = ("fixed", "surface") if args.increments else tuple(MODES)
        if args.exe:
            for count in COUNTS:
                for width in WIDTHS:
                    for mode in modes:
                        simulate(args.exe, args.ranks, args.work, mode, width, count, increments=args.increments)
        report = analyze(args.work, modes, args.increments)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
