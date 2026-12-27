"""Verify actuator cases, accepted loads, shaft work and restart at the command line."""

import argparse
import csv
import math
from pathlib import Path
import subprocess
import tempfile

CASES = Path(__file__).resolve().parents[2] / "cases" / "actuator"
MODELS = {"line": 24, "surface": 120, "disk": 192}
GRID = (36, 24, 24)


def check(value, message):
    if not value:
        raise AssertionError(message)


def close(a, b, label, tol=3e-11):
    check(math.isclose(a, b, abs_tol=tol, rel_tol=tol), f"{label}: {a} vs {b}")


def initial(model):
    if model == "disk":
        area = math.pi*(1-0.2**2)
        return 0.5*area*0.8, 0.5*area*0.06
    thrust = torque = 0.
    for i in range(8):
        r = 0.2+(i+0.5)*0.1
        phi = math.atan2(1, 3*r)
        alpha = phi-math.radians(10)
        q = 0.5*(1+(3*r)**2)*0.15*0.1
        lift = q*math.pi*math.sin(2*alpha)
        drag = q*(0.01+1.5*math.sin(alpha)**2)
        thrust += lift*math.cos(phi)+drag*math.sin(phi)
        torque += r*(lift*math.sin(phi)-drag*math.cos(phi))
    return 3*thrust, 3*torque


def history(path):
    with path.open() as stream:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    check(rows and all(math.isfinite(v) for row in rows for v in row.values()), path)
    return rows


def verify_flow(model, rows):
    thrust, torque = initial(model)
    first = rows[0]
    close(first["thrust"], thrust, "uniform thrust")
    close(first["torque"], torque, "uniform torque")
    close(first["fluid_power"], -thrust, "uniform power")
    check([r["step"] for r in rows] == list(range(6)), "history coverage")
    check(rows[-1]["thrust"] < first["thrust"]-1.e-4, "missing induction")
    for i, r in enumerate(rows):
        check(r["n_points"] == MODELS[model], "quadrature count")
        close(r["time"], 0.02*i, "time")
        close(r["ct"], 2*r["thrust"]/math.pi, "Ct")
        close(r["cp"], 2*r["power"]/math.pi, "Cp")
        close(r["tsr"], r["omega"], "tip speed ratio")
        close(r["power"], r["torque"]*r["omega"], "rotor power")
        close(r["inlet_flux"], 3.2**2, "inflow")
        close(r["inlet_flux"], r["outlet_flux"], "flow balance", 1.e-8)
        check(0 <= r["divergence"] <= 1.e-9, "projection")
        if i <= 1:
            close(r["omega"], 3, "hold")
            for key in ("torque_used", "generator_power", "applied_power"):
                close(r[key], 0, "held "+key)
        if not i:
            continue
        old = rows[i-1]
        mid = 0.5*(r["omega"]+old["omega"])
        close(r["angle"]-old["angle"], 0.02*mid, "angular travel")
        if i > 1:
            close(r["torque_used"], old["torque"], "explicit load")
            close(r["generator_power"], 0.02*mid**2, "damping")
            close(r["applied_power"], -0.01*mid, "applied power")
            work = 0.02*(old["torque"]*mid+r["applied_power"]-r["generator_power"])
            close(0.5*0.4*(r["omega"]**2-old["omega"]**2), work, "shaft work")


def audit(args, root):
    cmd = ["mpiexec", "-n", str(args.ranks)] if args.ranks else []
    cmd.append(str(args.exe.resolve()))

    def run(model, stem, steps, *, error="", **params):
        output = root / (stem+".csv")
        options = [f"actuator.{k}={v}" for k, v in dict(output=output, steps=steps, **params).items()]
        proc = subprocess.run([*cmd, str(CASES / (model+".in")), *options], cwd=root,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if error:
            check(proc.returncode and error.lower() in proc.stdout.lower() and not output.exists(),
                  f"{stem}: rejection failed\n{proc.stdout}")
            return
        check(proc.returncode == 0, f"{stem}: {proc.stdout}")
        return history(output)

    shaft = dict(inertia=0.4, generator_damping=0.02, hold_steps=1, applied_torque=-0.01)
    for model in MODELS:
        params = dict(plot_interval=5, plot_dir=model+"-fields")
        rows = run(model, model, 5, **shaft, **params)
        verify_flow(model, rows)
        for i in (0, 5):
            check((root / params["plot_dir"] / f"plt{i:05d}" / "Header").is_file(), "missing plot")
        half = run(model, model+"-first", 2, checkpoint=model+"-2", **shaft)
        tail = run(model, model+"-last", 5, restart=model+"-2", max_grid_size=12, **shaft)
        check(len(half) == len(tail) == 3, "split history size")
        for direct, split in zip(rows, half+tail):
            for k, value in direct.items():
                if k != "iterations":
                    close(value, split[k], model+" restart "+k, 2.e-9)
        print(model, "step=5", rows[-1]["ct"], rows[-1]["cp"], rows[-1]["omega"])

    off = run("line", "unloaded", 3, scale=0, plot_interval=3, plot_dir="off")
    for r in off:
        for name in ("thrust", "torque", "power", "fluid_power", "divergence"):
            close(r[name], 0, "unloaded "+name)
        close(r["omega"], 3, "fixed speed")
    custom = dict(sections=CASES / "sections.dat", polar=CASES / "polar.dat")
    tab = run("surface", "tabulated", 1, checkpoint="table-1", **custom)
    check(0 < tab[0]["thrust"] < initial("line")[0], "table ignored")
    line = run("line", "table-line", 0, **custom)
    for key in ("thrust", "torque"):
        close(line[0][key], tab[0][key], "custom section "+key)
    run("line", "too-many", 0, error="reduction limit", radial=2**31-1)
    curve = CASES / "disk_curve.dat"
    controlled = run("disk", "speed-curve", 5, disk_curve=curve, **shaft)
    verify_flow("disk", controlled)
    for r in controlled:
        # Eliminate the local velocity from Ct' = 0.65 + 0.05 omega/Ud
        # and Cq' = 0.12 - 0.02 omega/Ud in this branch of the example table.
        a = 0.5*math.pi*(1-0.2**2)
        speed = math.sqrt((r["thrust"]+2.5*r["torque"])/(0.95*a))
        ratio = r["omega"]/speed
        check(2 <= ratio <= 4, "disk curve branch")
        close(r["torque"], a*(0.12-0.02*ratio)*speed**2, "local disk speed feedback")
    run("disk", "overdetermined", 2, error="Unexpected input", disk_curve=curve, disk_ct=1)
    changed = root / "changed.dat"
    changed.write_text(custom["polar"].read_text().replace("1.20", "1.22"))
    run("surface", "table-change", 3, restart="table-1", error="incompatible",
        sections=custom["sections"], polar=changed, plot_interval=2, plot_dir="rejected")
    check(not (root / "rejected").exists(), "rejected restart created plot output")
    run("line", "wrong-mode", 2, error="Unexpected input", disk_ct=1)
    run("surface", "collapsed", 2, error="chordwise", chordwise=1)
    run("disk", "clips", 2, error="margin", center="0 0.5 0")
    run("surface", "fast", 2, error="travel", omega=10)
    run("line", "shaft", 2, error="shaft", generator_damping=1)
    run("disk", "wrong-restart", 5, error="incompatible", restart="line-2", **shaft)
    run("line", "bad-polar", 1, error="polar", polar=custom["sections"])
    if args.fields:
        verify_fields(root)


def verify_fields(root):
    import numpy as np
    from regular_translation_restart import field

    def load(directory, i):
        path = root / directory / f"plt{i:05d}" / "Level_0"
        return field(path, "Cell", grid=GRID, cell_components=7)

    off = load("off", 3)
    check(np.max(np.abs(off[0]-1)) < 1.e-13 and np.max(np.abs(off[1:])) < 1.e-13, "off fields")
    h = 3.2/24
    y = ((np.arange(24)+0.5)*h-1.6)[None, :, None]
    z = ((np.arange(24)+0.5)*h-1.6)[:, None, None]
    forces = []
    for model in MODELS:
        rows = history(root / (model+".csv"))
        for i in (0, 5):
            data = load(model+"-fields", i)
            a = data[4:]
            for d, key in enumerate(("thrust", "force_y", "force_z")):
                close(a[d].sum()*h**3, -rows[i][key], key)
            close((y*a[2]-z*a[1]).sum()*h**3, -rows[i]["torque"], "grid torque")
            close((data[:3]*a).sum()*h**3, rows[i]["fluid_power"], "grid work")
            if i == 0:
                forces.append(a)
            else:
                check(np.min(data[0]) < 0.99, "missing flow response")
    check(np.max(np.abs(forces[0]-forces[1])) > 1.e-4, "surface collapsed to line")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=0)
    parser.add_argument("--fields", action="store_true", help="Check complete plotfiles with NumPy")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as temp:
        audit(args, Path(temp))


if __name__ == "__main__":
    main()
