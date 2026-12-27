"""Check the NREL rotor, velocity ratios, physical spread width and coupled endpoint loads."""

import argparse
import math
from pathlib import Path
import subprocess
import tempfile

from actuator_audit import check, close, history
from actuator_bem import NREL_CASE, run_preprocessor


GRID = (24, 18, 18)
OMEGA = 9.1552 * math.tau / 60
DT = 60 / 9.1552 / 96
SHAFT = dict(inertia=4.e7, generator_damping=1.e6, applied_torque=-12345)
POINTS = {"line": 51, "surface": 255, "disk": 408}


def table(path):
    for line in path.read_text().splitlines():
        data = line.partition("#")[0].split()
        if data:
            yield tuple(map(float, data))


def strip_samples(subdivisions):
    for r, width, chord, twist, index in table(NREL_CASE / "elements.dat"):
        dr = width/subdivisions
        for j in range(subdivisions):
            yield r, r-width/2+(j+0.5)*dr, dr, chord, twist, index


def uniform_load(ratios=None, subdivisions=1, omega=OMEGA):
    foils = {}
    for index, alpha, cl, cd in table(NREL_CASE / "airfoils.dat"):
        foils.setdefault(index, []).append((alpha, cl, cd))
    factors = {r: (a, t) for r, _, _, _, a, t in table(ratios)} if ratios else {}
    thrust = torque = 0.
    for parent, r, width, chord, twist, index in strip_samples(subdivisions):
        axial, tangential = factors[parent] if ratios else (1., 1.)
        u, v = 8 * axial, omega * r * tangential
        phi = math.atan2(u, v)
        alpha = math.degrees(phi) - twist
        curve = foils[index]
        i = next(i for i, row in enumerate(curve) if row[0] >= alpha)
        lo, hi = curve[i-1], curve[i]
        fraction = (alpha-lo[0]) / (hi[0]-lo[0])
        cl, cd = (lo[k] + fraction * (hi[k]-lo[k]) for k in (1, 2))
        q = 1.5 * (u*u + v*v) * chord * width
        thrust += q * (cl*math.cos(phi) + cd*math.sin(phi))
        torque += r*q * (cl*math.sin(phi) - cd*math.cos(phi))
    return thrust, torque


def verify_fields(directory, rows):
    import numpy as np
    from regular_translation_restart import field

    h = 21
    y = ((np.arange(GRID[1])+0.5)*h-189)[None, :, None]
    z = ((np.arange(GRID[2])+0.5)*h-189)[:, None, None]
    for row in (rows[0], rows[-1]):
        level = directory / f"plt{int(row['step']):05d}" / "Level_0"
        data = field(level, "Cell", grid=GRID, cell_components=7)
        a = data[4:]
        for d, key in enumerate(("thrust", "force_y", "force_z")):
            close(a[d].sum()*h**3, -row[key], key, 1.e-9)
        close((y*a[2]-z*a[1]).sum()*h**3, -row["torque"], "grid torque")
        close((data[:3]*a).sum()*h**3, row["fluid_power"], "grid work")


def audit(args, root):
    run_preprocessor("--case", NREL_CASE, "--out", root / "bem")
    ratios = root / "bem" / "tip_ratios.dat"
    cmd = ["mpiexec", "-n", str(args.ranks)] if args.ranks else []
    cmd.extend([str(args.exe.resolve()), str(NREL_CASE / "rotor.in")])
    defaults = dict(elements=NREL_CASE / "elements.dat", airfoils=NREL_CASE / "airfoils.dat",
                    n_cell=" ".join(map(str, GRID)), kernel_width=24, max_grid_size=12)

    def run(model, label, steps, error="", **options):
        output = root / (model+"-"+label+".csv")
        controls = dict(defaults, model=model, output=output, steps=steps, **options)
        proc = subprocess.run([*cmd, *(f"actuator.{k}={v}" for k, v in controls.items())], cwd=root,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if error:
            check(proc.returncode and error.lower() in proc.stdout.lower() and not output.exists(),
                  f"{label}: missed rejection\n{proc.stdout}")
            return
        check(proc.returncode == 0, proc.stdout)
        return history(output)

    raw, corrected = uniform_load(), uniform_load(ratios)
    for model, points in POINTS.items():
        plot = dict(plot_interval=3, plot_dir=model+"-fields") if args.fields else {}
        fixed = run(model, "fixed", 3, tip_ratios=ratios, **plot)
        explicit = run(model, "predict", 1, coupling="explicit", **SHAFT)
        free = run(model, "free", 3, **SHAFT)
        for rows, (thrust, torque) in ((fixed, corrected), (free, raw)):
            check([r["step"] for r in rows] == [0, 1, 2, 3], model+" coverage")
            close(rows[0]["thrust"], thrust, model+" thrust")
            close(rows[0]["torque"], torque, model+" torque")
            close(rows[0]["fluid_power"], -8*thrust, model+" raw flow power")
            for r in rows:
                check(r["n_points"] == points and 0 <= r["divergence"] <= 1.e-9, model+" projection")
                close(r["ct"], r["thrust"]/(32*math.pi*63**2), "Ct")
                close(r["cp"], r["torque"]*r["omega"]/(256*math.pi*63**2), "Cp")
        close(fixed[-1]["omega"], OMEGA, "prescribed speed")
        close(free[1]["torque_used"], 0.5*(raw[1]+explicit[1]["torque"]), "corrected torque")
        check(abs(free[1]["fluid_power"]-explicit[1]["fluid_power"]) > 1.e-4, "missing feedback")
        for old, new in zip(free, free[1:]):
            mid = 0.5*(old["omega"]+new["omega"])
            close(new["angle"]-old["angle"], mid*DT, "angle")
            work = DT*(mid*new["torque_used"]+new["applied_power"]-new["generator_power"])
            close(0.5*SHAFT["inertia"]*(new["omega"]**2-old["omega"]**2), work, "shaft work")
        if args.fields:
            verify_fields(root / plot["plot_dir"], fixed)
        print(model, "corrected Ct, Cp", fixed[-1]["ct"], fixed[-1]["cp"], "free omega", free[-1]["omega"])
        if model == "surface":
            run(model, "start", 1, checkpoint="state", tip_ratios=ratios)
            restart = dict(restart="state", tip_ratios=ratios)
            tail = run(model, "resume", 3, max_grid_size=8, **restart)
            check(len(tail) == 2, "restart coverage")
            for a, b in zip(fixed[2:], tail):
                for key in a.keys()-{"iterations"}:
                    close(a[key], b[key], "restart "+key, 2.e-8)
            run(model, "coupling", 2, error="incompatible", coupling="explicit", **restart)
            run(model, "width", 2, error="incompatible", kernel_width=25, **restart)
            run(model, "missing-tip", 2, error="incompatible", restart="state")
    run("disk", "mixed", 0, error="unexpected input", disk_ct=0.8)
    run("line", "free-tip", 0, error="fixed speed", tip_ratios=ratios, **SHAFT)
    run("surface", "tsr", 0, error="incompatible tip", tip_ratios=ratios, omega=0.9)
    run("line", "narrow", 0, error="grid spacing", kernel_width=20)
    run("disk", "scheme", 0, error="coupling", coupling="unknown")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=0)
    parser.add_argument("--fields", action="store_true", help="Integrate full plotfiles with NumPy")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as temp:
        audit(args, Path(temp))


if __name__ == "__main__":
    main()
