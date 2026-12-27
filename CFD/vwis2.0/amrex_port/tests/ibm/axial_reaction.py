"""Check axial IBM interface reactions against momentum balance and the Green solution."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from exact_load import C, END, L, NU, SPAN, V, analytical_checks, peak, prepare
from cylinder_audit import check


def case(root, command, n, speed, uniform_dt=False, wall_extrapolation=False):
    root.mkdir()
    geometry = prepare(root, n)
    arguments = [f"axial.n={n}", f"axial.speed={speed}", "axial.reaction=1"]
    if uniform_dt:
        arguments.append("axial.uniform_dt=1")
    if wall_extrapolation:
        arguments.append("axial.wall_extrapolation=1")
    with (root/"run.log").open("x") as log:
        subprocess.run(command + arguments,
                       cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True,
                       timeout=900 if n == 128 else 240)
    with (root/"history.csv").open() as stream:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]

    steps = 32 if uniform_dt else 2*(n//32)**2
    dt = END/steps
    check(len(rows) == steps+1, "missing reaction trajectory")
    reaction_columns = [key for key in rows[0] if key.startswith("reaction_")]
    for step, row in enumerate(rows):
        check(np.isfinite(list(row.values())).all(), "nonfinite axial diagnostics")
        check(row["n"] == step and row["t"] == step*dt and row["speed"] == speed
              and abs(row["z"]-speed*row["t"]) < 1.e-14, "incorrect axial motion")
        counts = ("regular", "forced", "solid")
        check(all(row[key] == rows[0][key] > 0 for key in counts)
              and sum(row[key] for key in counts) == n*n*(n//8)
              and row["newly_covered"] == row["newly_revealed"] == 0, "tag changes")
        check(0 <= row["div"] <= 1.e-10 and row["transverse"] <= 1.e-9 and row["pmax"] <= 1.e-8
              and peak([row[key] for key in ("wall_flux", "inlet", "outlet")]) <= 1.e-12,
              "axial field invariance")
        check(row["reaction_recorded"] == int(step > 0), "incorrect reaction recording")
        check(peak([row["reaction_force_x"], row["reaction_force_y"]]) <= 1.e-9,
              "transverse reaction")
        if not speed or not step:
            keys = [key for key in reaction_columns if key != "reaction_recorded"]
            check(all(row[key] == 0 for key in keys + ["momentum_delta_z", "external_impulse_z"]),
                  "nonzero startup or static reaction")
        if not speed:
            check(all(row[key] == 0 for key in ("kinetic", "dissipation", "error_max", "pmax",
                                                "transverse")), "zero control developed motion")
    check(rows[0]["error_max"] == 0, "wrong initial profile")
    times = np.array([row["t"] for row in rows])
    displacement = np.array([row["z"] for row in rows])
    positive_steps = rows[1:]
    duration = np.diff(times)
    interface_terms = ("transport", "pressure", "constraint", "geometry")
    impulse = np.array([-sum(row[f"reaction_{term}_z"] for term in interface_terms)
                        for row in positive_steps])
    force = impulse/duration
    reported_force = np.array([row["reaction_force_z"] for row in positive_steps])
    check(peak(force-reported_force) <= 1.e-12, "reported force disagrees with interface impulse")
    independent_impulse = np.array([row["external_impulse_z"]-row["momentum_delta_z"]
                                    for row in positive_steps])
    residual = peak(impulse-independent_impulse)
    # Roundoff from the cellwise momentum increments and independent reductions.
    check(residual <= 1.e-12, f"axial momentum impulse residual {residual:.17g}")

    # Only completed steps contribute force and work. Use the displacement
    # actually reported by the fluid geometry over each step.
    work_steps = -force*np.diff(displacement)
    exact_force = -math.tau*NU*SPAN*speed/C
    exact_work = -exact_force*speed*END
    work = float(sum(work_steps))
    errors = force-exact_force
    late = (times[:-1] >= END/2) & (times[1:] <= END)
    late_duration = float(sum(duration[late]))
    late_work = float(sum(work_steps[late]))
    late_work_exact = -exact_force*speed*late_duration
    late_metrics = dict(start_time=END/2, end_time=END, steps=int(sum(late)),
                        force_rms_error=math.sqrt(float(sum(errors[late]**2*duration[late]))/late_duration),
                        work=late_work, work_exact=late_work_exact,
                        work_error=abs(late_work-late_work_exact))
    first_step = {term+"_impulse_over_dt": [
        positive_steps[0][f"reaction_{term}_{axis}"]/duration[0] for axis in "xyz"]
        for term in ("transport", "constraint")}
    summary = dict(n=n, h=L/n, speed=speed, steps=steps, dt=dt, geometry=geometry,
                   second_half=late_metrics, first_step=first_step,
                   final_displacement=float(displacement[-1]), force_exact=exact_force,
                   force_end=float(force[-1]), force_end_error=abs(float(errors[-1])),
                   force_rms_error=math.sqrt(float(sum(errors**2*duration))/END),
                   work_exact=exact_work, work=work, work_error=abs(work-exact_work),
                   min_step_work=float(min(work_steps)),
                   max_impulse_residual=residual,
                   max_pressure=max(row["pmax"] for row in rows),
                   max_transverse_velocity=max(row["transverse"] for row in rows))
    print(root.name, summary, flush=True)
    return summary, rows


def audit(args, root):
    prefix = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    command = prefix + [str(args.exe.resolve())]
    report = dict(status="FAIL_REGRESSION", regression_passed=False,
                  wall_extrapolation=args.wall_extrapolation,
                  time_step_strategy="uniform_dt" if args.uniform_dt else "dt_proportional_to_h_squared",
                  physical_checks_passed=None, controls={}, series=[], trend={}, problems=[])
    try:
        report["analytical"] = analytical_checks()
        controls = report["controls"]
        controls["zero"], _ = case(root/"zero", command, 32, 0., args.uniform_dt, args.wall_extrapolation)
        controls["reverse"], reverse = case(root/"reverse", command, 32, -V, args.uniform_dt, args.wall_extrapolation)
        for n in ((32,) if args.quick else (32, 64, 128)):
            result, rows = case(root/f"mesh-{n}", command, n, V, args.uniform_dt, args.wall_extrapolation)
            report["series"].append(result)
            if n == 32:
                controls["reverse_force_sum_max"] = max(
                    abs(a["reaction_force_z"]+b["reaction_force_z"]) for a, b in zip(rows, reverse))
                controls["reverse_work_difference"] = abs(result["work"]-controls["reverse"]["work"])
                check(controls["reverse_force_sum_max"] < 1.e-11 and
                      controls["reverse_work_difference"] < 1.e-12, "reversal symmetry")

        report["regression_passed"] = True
        problems = report["problems"]
        for result in [controls["reverse"], *report["series"]]:
            if not result["min_step_work"] > 0:
                problems.append(f"nonpositive drag work at n={result['n']}, speed={result['speed']}")
        for metric in ("force_rms_error", "force_end_error", "work_error"):
            errors = [entry[metric] for entry in report["series"]]
            ratios = [b/a if a else None for a, b in zip(errors, errors[1:])]
            decreasing = None if args.quick else all(a > b for a, b in zip(errors, errors[1:]))
            report["trend"][metric] = dict(errors=errors, ratios=ratios, decreasing=decreasing)
            if decreasing is False and metric in ("force_rms_error", "work_error"):
                for coarse, fine in zip(report["series"], report["series"][1:]):
                    if not coarse[metric] > fine[metric]:
                        problems.append(f"{metric} did not decrease from n={coarse['n']} to n={fine['n']}: "
                                        f"{coarse[metric]:.17g} -> {fine[metric]:.17g}")
        report["physical_checks_passed"] = False if problems else (None if args.quick else True)
        report["status"] = "BLOCKED" if problems else ("PASS_QUICK" if args.quick else "PASS")
    except Exception as error:
        report["problems"].append(str(error))
        raise
    finally:
        destination = root/"summary.json"
        destination.write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
        print(report["status"], destination, flush=True)
    check(not report["problems"], "axial reaction physical checks: "+" | ".join(report["problems"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--work", type=Path)
    target.add_argument("--work-root", type=Path)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--quick", action="store_true", help="32-cell positive, reversed and static cases")
    parser.add_argument("--uniform-dt", action="store_true", help="32 time steps at every resolution")
    parser.add_argument("--wall-extrapolation", action="store_true",
                        help="enable mirror wall extrapolation for the reaction cases")
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("positive process count required")
    if args.work:
        root = args.work.resolve()
        root.mkdir(parents=True)
        audit(args, root)
    else:
        with tempfile.TemporaryDirectory(prefix="axial-reaction-", dir=args.work_root.resolve()) as directory:
            audit(args, Path(directory))
