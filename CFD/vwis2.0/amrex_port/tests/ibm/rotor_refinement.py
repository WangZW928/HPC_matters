"""Audit matched release at t=0.10 and endpoint t=0.36 on three rotor grids."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from rotor_audit import CASES, DAMPING, INERTIA, audit, require


def evaluate(path, steps, width):
    dt = 0.36/steps
    hold = round(0.1/dt)
    rows = audit(path, steps, dt, 0., True, hold=hold)
    require(rows[hold+1]["rotor_omega"] > 0, "failed to start on release")
    require(all(row["fluid"]+row["forced"]+row["solid"] == width*(8*width//9)**2
                for row in rows), "wrong grid or cell counts")
    # The shaft uses the old torque. Its first load comes from the last held pose.
    impulse = [math.fsum(row[k+"_moment_x"] for row in rows[hold:-1])*dt
               for k in ("pressure", "viscous")]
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--exe", type=Path, help="omit to read existing matched-release histories")
    parser.add_argument("--fine", action="store_true", help="also run 288 steps on each grid")
    args = parser.parse_args()
    print(json.dumps(study(args.work.resolve(), args.exe.resolve() if args.exe else None, args.fine),
                     indent=2, allow_nan=False))
