"""Audit the NREL rotor held for 1/6 turn and released through three nominal periods."""

import argparse
import math
from pathlib import Path

from actuator_audit import check, close, history
from actuator_reference import OMEGA
from actuator_vortex import annulus, read_plot, stats, write_table


INERTIA = 4.e7
DAMPING = 1.7e6
EXTERNAL = -12345.


def analyze(model, root, *, n=48, per_turn=216):
    check(per_turn >= 6 and per_turn % 6 == 0 and n >= 4, "incompatible space/time resolution")
    dt = 60/9.1552/per_turn
    hold = per_turn//6
    steps = 3*per_turn
    rows = history(root / "free.csv")
    check(len(rows) == steps+1, "incomplete release")
    points = {"line": 153, "surface": 765, "disk": 3264}
    impulse_errors, work_errors = [], []
    for step, row in enumerate(rows):
        check(row["step"] == step and 0 <= row["divergence"] <= 1.e-9, "invalid step or projection")
        check(row["n_points"] == points[model], "wrong quadrature")
        close(row["time"], step*dt, "time")
        close(row["tsr"], row["omega"]*63/8, "tip speed ratio")
        check(6 <= row["tsr"] <= 10, "outside the table")
        if step <= hold:
            close(row["omega"], OMEGA, "held speed")
            close(row["angle"], step*dt*OMEGA, "held angle")
            for key in ("generator_power", "applied_power", "torque_used"):
                close(row[key], 0., "held "+key)
            continue
        old = rows[step-1]
        mid = .5*(row["omega"]+old["omega"])
        close(row["angle"]-old["angle"], dt*mid, "angle")
        close(row["generator_power"], DAMPING*mid**2, "dissipation")
        close(row["applied_power"], EXTERNAL*mid, "external power")
        net = row["torque_used"]+EXTERNAL-DAMPING*mid
        impulse = INERTIA*(row["omega"]-old["omega"])
        work = dt*(row["torque_used"]*mid+row["applied_power"]-row["generator_power"])
        energy = .5*INERTIA*(row["omega"]**2-old["omega"]**2)
        # Use absolute residuals because net work can change sign.
        impulse_errors.append(abs(impulse-dt*net))
        work_errors.append(abs(energy-work))
    check(max(impulse_errors) < 1.e-7 and max(work_errors) < 1.e-7, "shaft balance")
    crossing = next((r["step"] for r in rows if r["tsr"] >= 8), None)
    check(crossing is not None and crossing > hold, "did not cross the TSR=8 knot")
    end = rows[-1]
    coords, cells = read_plot(root / (model+"-fields") / f"plt{steps:05d}", n, steps, end["time"])
    wake, _ = stats(model, annulus(coords, cells), None, 0.)
    summary = dict(model=model, n=n, per_turn=per_turn, first_tsr8=int(crossing), max_impulse_error=max(impulse_errors),
                   max_work_error=max(work_errors),
                   max_divergence=max(r["divergence"] for r in rows),
                   turns=end["angle"]/math.tau, rpm=end["omega"]*60/math.tau, tsr=end["tsr"],
                   ct=end["ct"], cp=end["cp"], torque=end["torque"], mean_m3=wake["mean_m3"])
    samples = [dict(model=model, **{k: r[k] for k in ("step", "time", "angle", "omega", "tsr", "ct", "cp")})
               for r in rows[::hold]]
    return summary, samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    models = ("line", "surface", "disk")
    for model in models:
        p.add_argument("--"+model, type=Path)
    p.add_argument("--cells-per-diameter", type=int, default=48)
    p.add_argument("--steps-per-turn", type=int, default=216)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    results, samples = [], []
    for model in models:
        if getattr(args, model) is None:
            continue
        summary, rows = analyze(model, getattr(args, model), n=args.cells_per_diameter, per_turn=args.steps_per_turn)
        results.append(summary)
        samples.extend(rows)
        print(summary)
    if not results:
        p.error("provide at least one model directory")
    args.out.mkdir(exist_ok=False)
    write_table(args.out / "shaft.csv", results)
    write_table(args.out / "speed.csv", samples)


if __name__ == "__main__":
    main()
