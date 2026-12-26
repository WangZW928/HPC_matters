"""Check prescribed rotation, signed torque and the weakly coupled shaft."""

import argparse
import csv
import math
from pathlib import Path
import subprocess
import sys
import tempfile

CASES = Path(__file__).resolve().parents[2] / "cases" / "ibm"
INERTIA = 0.2
DAMPING = 0.02


def require(ok, detail):
    if not ok:
        raise AssertionError(detail)


def close(x, y, detail, tol=2e-12):
    require(math.isclose(x, y, rel_tol=tol, abs_tol=tol), f"{detail}: {x} vs {y}")


def audit(path, steps, dt, speed, coupled, initial_angle=0.07, hold=1):
    with path.open(encoding="ascii") as stream:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    require(len(rows) == steps + 1, f"{path}: incomplete history")
    close(rows[0]["rotor_angle"], initial_angle, "initial angle")
    close(rows[0]["rotor_omega"], speed, "initial speed")
    for n, row in enumerate(rows):
        require(all(map(math.isfinite, row.values())), f"{path}: nonfinite step {n}")
        close(row["step"], n, "step")
        close(row["time"], n * dt, "time")
        require(row["solid"] > 0 and row["forced"] > 0, "unresolved blade")
        require(0 <= row["divergence"] <= 1.e-9, "projection")
        close(row["wall_flux_error"], 0, "wall flux")
        close(row["wetted_area"], rows[0]["wetted_area"], "rigid area")
        omega = row["rotor_omega"]
        q = row["pressure_moment_x"] + row["viscous_moment_x"]
        power = q * omega
        close(row["torque_x"], q, "torque")
        close(row["aero_power"], power, "aerodynamic power")
        close(row["Ct"], 2 * (row["pressure_force_x"] + row["viscous_force_x"]) / math.pi, "thrust")
        close(row["Cp"], 2 * power / math.pi, "power coefficient")
        close(row["tsr"], omega, "tip speed ratio")
        if not coupled or n <= hold:
            close(omega, speed, "prescribed or startup speed")
            close(row["torque_used"], 0, "inactive feedback")
            close(row["generator_power"], 0, "inactive damping")
        if n == 0:
            continue
        prev = rows[n - 1]
        close(row["solid"] - prev["solid"], row["newly_covered"] - row["newly_revealed"],
              "cell count balance")
        mid = (prev["rotor_omega"] + omega) / 2
        close(row["rotor_angle"] - prev["rotor_angle"], dt * mid, "angular travel")
        if coupled and n > hold:
            applied = prev["torque_x"]
            close(row["torque_used"], applied, "lagged load")
            close(row["generator_power"], DAMPING * mid**2, "generator dissipation")
            close(INERTIA * (omega - prev["rotor_omega"]), dt * (applied - DAMPING * mid),
                  "angular impulse")
            close(INERTIA * (omega**2 - prev["rotor_omega"]**2) / 2,
                  dt * (applied * mid - row["generator_power"]), "shaft energy")
    return rows


def run(exe, work):
    subprocess.run([sys.executable, str(CASES / "make_rotor.py"), "rotor.ucd"],
                   cwd=work, check=True)
    # Reflect z while keeping the same triangle diagonals and quadrature.
    lines = (work / "rotor.ucd").read_text(encoding="ascii").splitlines()
    for i in range(4, 4 + int(lines[3].split()[0])):
        xyz, z = lines[i].rsplit(" ", 1)
        lines[i] = f"{xyz} {-float(z):.17g}"
    (work / "reverse.ucd").write_text("\n".join(lines) + "\n", encoding="ascii")

    def solve(name, *args, error=None):
        result = subprocess.run([str(exe), str(CASES / "rotor.in"), f"ibm.output={name}.csv",
                                 "ibm.steps=6", *args], cwd=work, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, universal_newlines=True)
        if error:
            require(result.returncode != 0 and error in result.stdout, result.stdout)
            return None
        require(result.returncode == 0, result.stdout)
        return work / f"{name}.csv"

    feedback = (f"ibm.rotor_inertia={INERTIA}", f"ibm.generator_damping={DAMPING}")
    fixed = audit(solve("fixed"), 6, 0.01, 0.5, False)
    require(sum(r["newly_covered"] for r in fixed) > 0, "static mask")
    start = audit(solve("start", *feedback, "ibm.rotor_omega=0"), 6, 0.01, 0, True)
    require(start[-1]["rotor_omega"] > 0, "shaft failed to start")
    held = audit(solve("held", *feedback, "ibm.rotor_omega=0", "ibm.rotor_hold_steps=4"),
                 6, 0.01, 0, True, hold=4)
    require(held[5]["rotor_omega"] > 0, "held shaft failed to start after release")
    reverse = audit(solve("reverse", *feedback, "ibm.rotor_omega=0", "ibm.rotor_angle=-0.07",
                          "ibm.surface=reverse.ucd"), 6, 0.01, 0, True, -0.07)
    for a, b in zip(start, reverse):
        for key in ("solid", "Ct", "Cp"):
            close(a[key], b[key], key, 1e-8)
        for key in ("torque_x", "rotor_omega", "rotor_angle"):
            close(a[key], -b[key], key, 1e-8)
    solve("inertia", "ibm.rotor_inertia=0", error="positive inertia")
    solve("damping", "ibm.rotor_inertia=1", "ibm.generator_damping=-1", error="nonnegative damping")
    solve("hold", *feedback, "ibm.rotor_hold_steps=0", error="at least one")
    solve("tip", "ibm.rotor_omega=11", error="tip travel")
    solve("disk", "ibm.reference_area=1", error="swept disk area")
    solve("translation", "ibm.motion_amplitude=0.01 0 0", "ibm.motion_period=1", error="zero translation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.work_root) as directory:
        run(args.exe.resolve(), Path(directory))
