"""Compare a locked rotor and two shaft load models at matched physical times."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

from rotor_feedback import (CASES, CONSTRAINT_PARTS, DAMPING, INERTIA, INTERFACE, PREFIX,
                            audit, close, reaction, require, same_trajectory)
from rotor_implicit import AITKEN, CONTROLS, check_shaft
from shaft_applied import SHEAR_COLUMNS, check_shear


MODES = {"fixed": None, "surface": "torque_x", "reaction": PREFIX + "torque"}
WIDTHS = (36, 54, 72)
COUNTS = (144, 288)
TURN_COUNTS = (480, 960)


def simulate(exe, ranks, work, mode, width, count, *, increments=False, persistent=False,
             coupled=False, aitken=False, load_offset=None, shear_stages=False, quadratic=False):
    size = 8 * width // 9
    name = f"{mode}-{width}-{count}"
    command = ["mpiexec", "-n", str(ranks)] if ranks > 1 else []
    end = .12 if coupled else .36
    dt = (2 * math.tau if mode == "turn" else end) / count
    command += [str(exe.resolve()), str(CASES / "rotor.in"), f"ibm.output={name}.csv",
                f"ibm.steps={count}", f"ibm.dt={dt}", f"ibm.n_cell={width} {size} {size}"]
    if load_offset is not None:
        command.append(f"ibm.load_offset={load_offset}")
    if shear_stages:
        command.append("ibm.rotor_shear_stages=1")
    if quadratic:
        command.append("ibm.shear_scheme=quadratic")
    if increments or persistent:
        command.append("ibm.persistent_increment=1")
    if not increments:
        command.append("ibm.rotor_reaction=1")
    if mode != "turn":
        command += ["ibm.rotor_omega=0"]
    if mode in ("surface", "reaction"):
        hold = 5 * count // 6 if coupled else 5 * count // 18
        command += [f"ibm.rotor_inertia={INERTIA}", f"ibm.generator_damping={DAMPING}",
                    f"ibm.rotor_hold_steps={hold}", f"ibm.shaft_torque={mode}"]
        if coupled:
            command.extend(CONTROLS)
            if aitken:
                command.append(AITKEN)
    with (work / f"{name}.log").open("x") as log:
        subprocess.run(command, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True)


def read(path, width, count, *, speed=0., angle=.07, increments=False):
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
    close(rows[0]["rotor_angle"], angle, "initial angle")
    return rows


def constraint_components(rows, scale, constraint):
    parts = {key: scale * math.fsum(reaction(row, key) for row in rows) for key in CONSTRAINT_PARTS}
    close(math.fsum(parts.values()), constraint, "integrated normal constraint")
    return parts


def statistics(rows, mode, count, *, persistent=False):
    dt, hold = .36 / count, 5 * count // 18
    result = audit(rows, MODES[mode], dt=dt, hold=count if mode == "fixed" else hold,
                   require_decomposition=persistent)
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
    if "constraint_residual" in result:
        result["constraint_components"] = constraint_components(loads, -1., body["constraint"])
    return result


def shear_work(rows):
    """Use the same accepted angular travel for all four viscous moments."""
    check_shear(rows, enabled=True)
    work = {key[len("rotor_shear_"):]: math.fsum(
        new[key] * (new["rotor_angle"] - old["rotor_angle"])
        for old, new in zip(rows, rows[1:])) for key in SHEAR_COLUMNS}
    change = {new: work[new] - work[old] for old, new in zip(work, list(work)[1:])}
    return dict(work=work, change=change)


def revolution(work, width, count, exe, ranks, *, persistent=False, load_offset=None,
               shear_stages=False, quadratic=False):
    """Check the same angle span, retaining the transient first sector."""
    name = f"turn-{width}-{count}"
    if exe:
        simulate(exe, ranks, work, "turn", width, count, persistent=persistent,
                 load_offset=load_offset, shear_stages=shear_stages, quadratic=quadratic)
    rows = read(work / f"{name}.csv", width, count, speed=.5)
    return revolution_statistics(rows, width, count, persistent=persistent, shear_stages=shear_stages)


def revolution_statistics(rows, width, count, *, persistent=False, shear_stages=False):
    dt = 2 * math.tau / count
    result = audit(rows, None, dt=dt, hold=count, require_decomposition=persistent)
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
        sector = dict(surface=dt * math.fsum(r["aero_power"] for r in segment),
                      reaction=body, components=parts)
        if "constraint_residual" in result:
            sector["constraint_components"] = constraint_components(segment, -.5, parts["constraint"])
        sectors.append(sector)
    result.update(covered=covered, sectors=sectors, width=width, steps=count,
                  max_divergence=max(r["divergence"] for r in rows),
                  surface_work=sum(s["surface"] for s in sectors))
    for part in ("pressure", "viscous"):
        result[f"{part}_work"] = dt * .5 * math.fsum(row[f"{part}_moment_x"] for row in rows[1:])
    close(result["pressure_work"] + result["viscous_work"], result["surface_work"],
          "full revolution surface work decomposition")
    if shear_stages or any(k in rows[0] for k in SHEAR_COLUMNS):
        result["shear"] = shear_work(rows)
        close(result["shear"]["work"]["projected"], result["viscous_work"],
              "projected shear work")
    close(result["reaction_work"], sum(s["reaction"] for s in sectors), "full revolution work")
    result["components"] = {key: math.fsum(s["components"][key] for s in sectors) for key in INTERFACE}
    if "constraint_residual" in result:
        result["constraint_components"] = {
            key: math.fsum(s["constraint_components"][key] for s in sectors) for key in CONSTRAINT_PARTS}
    return result


def analyze(work, modes, increments, *, persistent=False):
    results, comparisons = [], []
    for count in COUNTS:
        grids = {}
        for width in WIDTHS:
            histories = {mode: read(work / f"{mode}-{width}-{count}.csv", width, count,
                                    increments=increments) for mode in modes}
            first = 5 * count // 18 + 1
            for mode in modes[1:]:
                same_trajectory(histories["fixed"][:first], histories[mode][:first], tol=2.e-9)
            grids[width] = {mode: statistics(rows, mode, count, persistent=persistent)
                            for mode, rows in histories.items()}
            results.append(dict(width=width, steps=count, dt=.36/count, modes=grids[width]))
        for mode in modes:
            medium, fine = (grids[w][mode] for w in (54, 72))
            keys = ("omega", "surface_pressure", "surface_viscous", "surface", "applied", "generator")
            change = {key: fine[key]-medium[key] for key in keys}
            if not increments:
                change["reaction"] = fine["reaction"]-medium["reaction"]
                change["components"] = {k: fine["components"][k]-medium["components"][k] for k in INTERFACE}
                if "constraint_components" in fine and "constraint_components" in medium:
                    change["constraint_components"] = {
                        key: fine["constraint_components"][key] - medium["constraint_components"][key]
                        for key in CONSTRAINT_PARTS}
            if mode != "fixed" and fine["omega"]:
                change["relative_omega"] = abs(change["omega"]/fine["omega"])
            comparisons.append(dict(steps=count, mode=mode, fine_minus_medium=change))
    return dict(cases=results, comparisons=comparisons)


def release_comparison(work, baseline, exe, ranks, *, aitken=False):
    """Hold until t=.10, compare the same .02 interval with both exchange rules."""
    results = []
    for full in COUNTS:
        steps, hold, dt = full // 3, 5 * full // 18, .36 / full
        for width in WIDTHS:
            for mode in ("surface", "reaction"):
                if exe:
                    simulate(exe, ranks, work, mode, width, steps, persistent=True,
                             coupled=True, aitken=aitken)
                old = read(baseline / f"{mode}-{width}-{full}.csv", width, full)[:steps+1]
                new = read(work / f"{mode}-{width}-{steps}.csv", width, steps)
                require("shaft_iterations" not in old[0], f"{mode}-{width}-{full}: expected weak baseline")
                require(("shaft_weight" in new[0]) == aitken,
                        f"{mode}-{width}-{steps}: shaft_weight must match --aitken")
                same_trajectory(old[:hold+1], new[:hold+1], common=True, tol=2.e-9)
                close(new[hold]["time"], .10, "release time")
                close(new[-1]["time"], .12, "short run end time")
                source = MODES[mode]
                weak = audit(old, source, hold=hold, dt=dt, require_decomposition=True)
                strong = check_shaft(new, source, hold=hold, dt=dt)
                for stats, rows in ((weak, old), (strong, new)):
                    stats["omega"] = rows[-1]["rotor_omega"]
                    # Isolate transfer lag from the difference between the two torque models.
                    stats["fluid_work_difference"] = math.fsum(
                        (r[source]-r["torque_used"]) * (r["rotor_angle"]-prev["rotor_angle"])
                        for prev, r in zip(rows[hold:], rows[hold+1:]))
                results.append(dict(width=width, mode=mode, steps=steps, dt=dt, weak=weak, strong=strong))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="CSV directory (new if running the solver)")
    parser.add_argument("--exe", type=Path, help="generate the requested histories before analysis")
    parser.add_argument("--ranks", type=int, default=1, choices=(1, 4, 8))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--increments", action="store_true", help="check 12 fixed and surface runs with persistent_increment")
    group.add_argument("--persistent", action="store_true", help="enable persistent_increment with reaction diagnostics")
    group.add_argument("--release-against", type=Path, metavar="WEAK",
                       help="compare 12 implicit starts to an existing --persistent directory")
    turns = parser.add_mutually_exclusive_group()
    turns.add_argument("--turns", action="store_true", help="compare four prescribed revolutions instead")
    turns.add_argument("--revolution", type=int, nargs=2, metavar=("WIDTH", "STEPS"),
                       help="analyze one prescribed revolution (width 36, 54 or 72, steps 480 or 960)")
    parser.add_argument("--aitken", action="store_true", help="use Aitken relaxation for implicit starts")
    parser.add_argument("--load-offset", type=float, help="surface load offset in [1, 2] for generated revolutions")
    parser.add_argument("--shear-stages", action="store_true", help="require the four angular shear histories")
    parser.add_argument("--quadratic", action="store_true", help="generate turns with quadratic shear reconstruction")
    args = parser.parse_args()
    turning = args.turns or args.revolution is not None
    if turning and (args.increments or args.release_against):
        parser.error("--turns and --revolution accept only the default or --persistent scheme")
    if args.revolution:
        width, count = args.revolution
        if width not in WIDTHS or count not in TURN_COUNTS:
            parser.error("--revolution requires WIDTH in {36,54,72} and STEPS in {480,960}")
    if args.aitken and not args.release_against:
        parser.error("--aitken requires --release-against")
    if args.shear_stages and not turning:
        parser.error("--shear-stages requires --turns or --revolution")
    if args.quadratic and not (turning and args.exe):
        parser.error("--quadratic requires --exe and either --turns or --revolution")
    if args.load_offset is not None:
        if not (turning and args.exe):
            parser.error("--load-offset requires --exe and either --turns or --revolution")
        if not 1 <= args.load_offset <= 2:
            parser.error("--load-offset must be in [1, 2]")
    if args.exe:
        args.work.mkdir(parents=True)
        subprocess.run([sys.executable, "-B", str(CASES / "make_rotor.py"), "rotor.ucd"],
                       cwd=args.work, check=True)
    if args.release_against:
        report = release_comparison(args.work, args.release_against, args.exe, args.ranks,
                                    aitken=args.aitken)
    elif args.revolution:
        report = revolution(args.work, width, count, args.exe, args.ranks, persistent=args.persistent,
                            load_offset=args.load_offset, shear_stages=args.shear_stages, quadratic=args.quadratic)
    elif args.turns:
        report = [revolution(args.work, w, n, args.exe, args.ranks, persistent=args.persistent,
                             load_offset=args.load_offset, shear_stages=args.shear_stages, quadratic=args.quadratic)
                  for w in (36, 54) for n in TURN_COUNTS]
    else:
        modes = ("fixed", "surface") if args.increments else tuple(MODES)
        if args.exe:
            for count in COUNTS:
                for width in WIDTHS:
                    for mode in modes:
                        simulate(args.exe, args.ranks, args.work, mode, width, count,
                                 increments=args.increments, persistent=args.persistent)
        report = analyze(args.work, modes, args.increments, persistent=args.persistent)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
