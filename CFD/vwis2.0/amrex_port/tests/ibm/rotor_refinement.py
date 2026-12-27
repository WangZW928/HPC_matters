"""Audit matched release at t=0.10 and endpoint t=0.36 on three rotor grids."""

import argparse
import json
import math
from bisect import bisect_left
from pathlib import Path
import subprocess
import sys

from rotor_audit import CASES, DAMPING, INERTIA, audit, close, require


MOMENTS = ("pressure_moment_x", "viscous_moment_x")


def matched_history(path, steps, width):
    dt = 0.36/steps
    hold = round(0.1/dt)
    rows = audit(path, steps, dt, 0., True, hold=hold)
    require(rows[hold+1]["rotor_omega"] > 0, "failed to start on release")
    require(all(row["fluid"]+row["forced"]+row["solid"] == width*(8*width//9)**2
                for row in rows), "wrong grid or cell counts")
    return rows, dt, hold


def evaluate(path, steps, width):
    rows, dt, hold = matched_history(path, steps, width)
    # The shaft uses the old torque. Its first load comes from the last held pose.
    impulse = [math.fsum(row[key] for row in rows[hold:-1])*dt for key in MOMENTS]
    return {"grid": width, "dt": dt, "omega": rows[-1]["rotor_omega"],
            "torque": rows[-1]["torque_x"], "pressure_impulse": impulse[0],
            "viscous_impulse": impulse[1], "fallbacks": int(sum(r["fallback_stencils"] for r in rows)),
            "switches": int(sum(r["newly_covered"]+r["newly_revealed"] for r in rows))}


def study(work, exe, fine=False):
    if exe:
        work.mkdir(parents=True)
        subprocess.run([sys.executable, str(CASES/"make_rotor.py"), "rotor.ucd"], cwd=work, check=True)
    results = []
    cases = [(36,144), (54,144), (72,144), (72,72)]
    if fine:
        cases.extend((width,288) for width in (36,54,72))
    for width, steps in cases:
        path = work/f"held-{width}-{steps}.csv"
        if exe:
            dt = 0.36/steps
            cells = f"{width} {8*width//9} {8*width//9}"
            command = [str(exe), str(CASES/"rotor.in"), f"ibm.output={path.name}",
                       f"ibm.steps={steps}", f"ibm.dt={dt}", f"ibm.n_cell={cells}",
                       "ibm.rotor_omega=0", f"ibm.rotor_inertia={INERTIA}",
                       f"ibm.generator_damping={DAMPING}", f"ibm.rotor_hold_steps={round(0.1/dt)}"]
            with path.with_suffix(".log").open("x") as log:
                subprocess.run(command, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True)
        results.append(evaluate(path,steps,width))
    return results


def switched(row):
    return row["newly_covered"] + row["newly_revealed"] > 0


def sample(left, right, fraction):
    exact = left is right
    return dict(lower_step=int(left["step"]), upper_step=int(right["step"]), fraction=fraction,
                time=left["time"] + fraction*(right["time"]-left["time"]),
                rotor_angle=left["rotor_angle"] + fraction*(right["rotor_angle"]-left["rotor_angle"]),
                switch_sample=exact and switched(right),
                switch_bracket=not exact and switched(right),
                moments={key: left[key] + fraction*(right[key]-left[key]) for key in MOMENTS})


def paired_sample(coordinate, reference, comparison):
    exact_switch = reference["switch_sample"] or comparison["switch_sample"]
    bracket_switch = reference["switch_bracket"] or comparison["switch_bracket"]
    category = "switch_sample" if exact_switch else "switch_bracket" if bracket_switch else "other"
    return dict(coordinate=coordinate, grid54=reference, grid72=comparison, category=category,
                difference={key: comparison["moments"][key]-reference["moments"][key] for key in MOMENTS})


def paired_statistics(pairs):
    groups = {"all": pairs}
    for category in ("switch_sample", "switch_bracket", "other"):
        groups[category] = [item for item in pairs if item["category"] == category]
    result = {}
    for category, selected in groups.items():
        count = len(selected)
        result[category] = {"samples": count}
        if not count:
            continue
        for key in MOMENTS:
            difference = [item["difference"][key] for item in selected]
            result[category][key] = dict(mean=math.fsum(difference)/count,
                                        rms=math.sqrt(math.fsum(x*x for x in difference)/count),
                                        max_abs=max(map(abs, difference)))
    return result


def angle_sample(angle, coordinates, rows):
    upper = bisect_left(coordinates, angle)
    if upper < len(coordinates) and angle == coordinates[upper]:
        return sample(rows[upper], rows[upper], 0.)
    require(0 < upper < len(coordinates), "azimuth sample outside common interval")
    lower = upper-1
    fraction = (angle-coordinates[lower])/(coordinates[upper]-coordinates[lower])
    return sample(rows[lower], rows[upper], fraction)


def applied_impulses(rows, coordinate, interval):
    segments = []
    for prev, row in zip(rows, rows[1:]):
        lo, hi = prev[coordinate], row[coordinate]
        overlap = min(hi, interval[1])-max(lo, interval[0])
        if overlap > 0:
            duration = (row["time"]-prev["time"])*overlap/(hi-lo)
            segments.append((prev, row, duration))

    groups = {"all": segments, "switch_steps": [s for s in segments if switched(s[1])],
              "other_steps": [s for s in segments if not switched(s[1])]}
    result = {}
    for name, steps in groups.items():
        pressure, viscous = [math.fsum(dt*prev[key] for prev, _, dt in steps) for key in MOMENTS]
        used = math.fsum(dt*row["torque_used"] for _, row, dt in steps)
        close(pressure+viscous, used, "integrated old torque")
        result[name] = dict(steps=len(steps), elapsed_time=math.fsum(dt for _, _, dt in steps),
                            pressure_impulse=pressure, viscous_impulse=viscous, torque_used_impulse=used)
    return result


def comparison_report(pairs, coordinate, interval, rows54, rows72):
    impulse54 = applied_impulses(rows54, coordinate, interval)
    impulse72 = applied_impulses(rows72, coordinate, interval)
    delta = {group: {name: impulse72[group][name]-impulse54[group][name]
                     for name in ("elapsed_time", "pressure_impulse", "viscous_impulse", "torque_used_impulse")}
             for group in impulse54}
    return dict(coordinate=coordinate, common_interval=interval, statistics=paired_statistics(pairs),
                impulse=dict(grid54=impulse54, grid72=impulse72, difference=delta), samples=pairs)


def pair_histories(rows54, rows72):
    require(len(rows54) == len(rows72) and len(rows54) > 1, "incomplete matched release pair")
    time_pairs = []
    for index, (left, right) in enumerate(zip(rows54, rows72)):
        close(left["time"], right["time"], "paired time")
        require(left["step"] == right["step"], "paired steps differ")
        if index:
            time_pairs.append(paired_sample(left["time"], sample(left, left, 0.), sample(right, right, 0.)))
    time_interval = [max(rows54[0]["time"], rows72[0]["time"]), min(rows54[-1]["time"], rows72[-1]["time"])]

    angle54, angle72 = [[r["rotor_angle"] for r in rows] for rows in (rows54, rows72)]
    for angle in (angle54, angle72):
        require(all(lo < hi for lo, hi in zip(angle, angle[1:])), "azimuth must increase strictly after release")
    angle_interval = [max(angle54[0], angle72[0]), min(angle54[-1], angle72[-1])]
    require(angle_interval[0] < angle_interval[1], "no common azimuth interval after release")
    angles = sorted(angle for angle in set(angle54[1:]) | set(angle72[1:])
                    if angle_interval[0] < angle <= angle_interval[1])
    angle_pairs = [paired_sample(angle, angle_sample(angle, angle54, rows54), angle_sample(angle, angle72, rows72))
                   for angle in angles]
    return dict(time=comparison_report(time_pairs, "time", time_interval, rows54, rows72),
                azimuth=comparison_report(angle_pairs, "rotor_angle", angle_interval, rows54, rows72))


def paired_study(work, backend_label):
    comparisons = []
    for steps in (144, 288):
        dt = 0.36/steps
        paths = [work/f"held-{width}-{steps}.csv" for width in (54,72)]
        post_release = []
        for width, path in zip((54,72), paths):
            rows, _, hold = matched_history(path, steps, width)
            post_release.append(rows[hold:])
        comparisons.append(dict(steps=steps, dt=dt, histories=[str(path) for path in paths],
                                **pair_histories(*post_release)))
    return dict(backend_label=backend_label, moment_units="solver torque units about +x",
                difference="grid 72 minus grid 54", release_time=0.10,
                pairing="Physical time uses accepted rows. Azimuth (radians) uses the union of both grids' "
                        "post-release native angles within the overlap, with piecewise linear interpolation.",
                switch_categories="An accepted row is a switch sample if it reveals or covers cells. "
                                  "An interpolated bracket contains a switch if its upper row reveals or covers cells. "
                                  "A pair with both flags enters the switch-sample group.",
                integration="The shaft uses each interval's old pressure and viscous loads. Its receiving "
                            "row identifies switch steps. For the azimuth overlap, a partial interval is "
                            "converted to elapsed time by linear interpolation of its endpoint azimuths.",
                comparisons=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--exe", type=Path, help="omit to read existing matched-release histories")
    parser.add_argument("--fine", action="store_true", help="also run 288 steps on each grid")
    parser.add_argument("--paired-report", type=Path, help="write time and azimuth comparisons for grids 54 and 72")
    parser.add_argument("--backend-label", help="record the common execution backend and rank count for the input histories")
    args = parser.parse_args()
    if args.paired_report and args.exe and not args.fine:
        parser.error("--paired-report with --exe requires --fine to generate the 288-step histories")
    work = args.work.resolve()
    result = study(work, args.exe.resolve() if args.exe else None, args.fine)
    if args.paired_report:
        pairs = paired_study(work, args.backend_label)
        with args.paired_report.open("x", encoding="utf-8") as stream:
            json.dump(pairs, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(result, indent=2, allow_nan=False))
