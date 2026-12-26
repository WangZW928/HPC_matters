"""Run or check a full revolution and matched-time shaft release tests."""

import argparse
import math
from pathlib import Path
import subprocess
import sys

from rotor_audit import CASES, DAMPING, INERTIA, audit, close, require


def study(work, exe=None):
    if exe:
        work.mkdir(parents=True)
        subprocess.run([sys.executable, str(CASES / "make_rotor.py"), "rotor.ucd"],
                       cwd=work, check=True)

    def solve(name, steps, dt, cells, hold=None):
        path = work / (name + ".csv")
        coupled = hold is not None
        if exe:
            cmd = [str(exe), str(CASES / "rotor.in"), f"ibm.output={path.name}",
                   f"ibm.steps={steps}", f"ibm.dt={dt:.17g}", f"ibm.n_cell={cells}"]
            if coupled:
                cmd += ["ibm.rotor_omega=0", f"ibm.rotor_inertia={INERTIA}",
                        f"ibm.generator_damping={DAMPING}", f"ibm.rotor_hold_steps={hold}"]
            subprocess.run(cmd, check=True, cwd=work)
        rows = audit(path, steps, dt, 0 if coupled else 0.5, coupled, hold=hold or 1)
        volume = math.prod(int(x) for x in cells.split())
        for row in rows:
            close(row["fluid"] + row["forced"] + row["solid"], volume, "cell total")
        return rows

    coarse, fine = "36 32 32", "54 48 48"
    turn = solve("turn", 480, 4 * math.pi / 480, coarse)
    close(turn[-1]["rotor_angle"] - turn[0]["rotor_angle"], math.tau, "one revolution")
    covered = sum(row["newly_covered"] for row in turn)
    revealed = sum(row["newly_revealed"] for row in turn)
    require(covered == revealed and covered > 0, "full revolution mask counts")
    for step in (160, 320, 480):
        for key in ("solid", "forced"):
            close(turn[step][key], turn[0][key], "threefold symmetry")
    print(f"turn: covered={covered:g}, revealed={revealed:g}, "
          f"max divergence={max(r['divergence'] for r in turn):.6g}")
    for name, cells in (("coarse", coarse), ("fine", fine)):
        for n in (36, 72):
            dt = 0.36 / n
            for mode, hold in (("start", 1), ("held", round(0.10 / dt))):
                rows = solve(f"{mode}-{name}-{n}", n, dt, cells, hold)
                require(rows[hold + 1]["rotor_omega"] > 0, "start after release")
                print(f"{mode} {name} dt={dt:g} release={hold * dt:g} "
                      f"omega={rows[-1]['rotor_omega']:.9f} torque={rows[-1]['torque_x']:.9f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, help="omit to check existing histories")
    parser.add_argument("--work", type=Path, required=True, help="new directory for a fresh run")
    args = parser.parse_args()
    study(args.work.resolve(), args.exe.resolve() if args.exe else None)
