"""Exercise the variable-TSR correction, refined quadrature, MC restart and curl output."""

import argparse
import math
from pathlib import Path
import subprocess
import tempfile

from actuator_audit import check, close, history
from actuator_bem import NREL_CASE, run_preprocessor
from actuator_reference import DT, GRID, OMEGA, POINTS, SHAFT, table, uniform_load


def check_plot(directory):
    import numpy as np
    from regular_translation_restart import field

    names = "u v w p ax ay az omega_x omega_y omega_z Q".split()
    for step in (0, 3):
        path = directory / f"plt{step:05d}"
        check((path / "Header").read_text().splitlines()[2:13] == names, "plot component ordering")
        data = field(path / "Level_0", "Cell", grid=GRID, cell_components=len(names))
        # Cell storage is indexed by (component, z, y, x). Only z wraps.
        h = 21.
        u = data[:3]
        dx = np.gradient(u, h, axis=3, edge_order=2)
        dy = np.gradient(u, h, axis=2, edge_order=2)
        dz = (np.roll(u, -1, axis=1)-np.roll(u, 1, axis=1))/(2*h)
        grad = np.stack((dx, dy, dz), axis=1)
        rotation = (grad-grad.swapaxes(0, 1))/2
        strain = (grad+grad.swapaxes(0, 1))/2
        q = np.sum(rotation**2-strain**2, axis=(0, 1))/2
        expected = np.stack((dy[2]-dz[1], dz[0]-dx[2], dx[1]-dy[0], q))
        np.testing.assert_allclose(data[7:], expected, rtol=1.e-11, atol=2.e-15)
        check((np.max(q) > 1.e-10) == bool(step), "missing or premature wake")
        print(directory.name, step, "max curl/Q error", np.max(np.abs(data[7:]-expected)))


def audit(args, root):
    design = OMEGA*63/8
    run_preprocessor("--case", NREL_CASE, "--out", root / "bem", "--tsr-grid", 6, 7, design, 9)
    curve = root / "bem" / "tip_curve.dat"
    ratios = root / "bem" / "tip_ratios.dat"
    samples = list(table(curve))
    cmd = ["mpiexec", "-n", str(args.ranks)] if args.ranks else []
    cmd.extend([str(args.exe.resolve()), str(NREL_CASE / "rotor.in")])

    def run(label, steps, error="", **options):
        output = root / (label+".csv")
        controls = dict(model="line", elements=NREL_CASE / "elements.dat", airfoils=NREL_CASE / "airfoils.dat",
                        n_cell=" ".join(map(str, GRID)), max_grid_size=12, steps=steps, output=output,
                        subdivisions=3, advection="mc", tip_curve=curve)
        controls.update(options)
        proc = subprocess.run([*cmd, *(f"actuator.{k}={v}" for k, v in controls.items() if v is not None)],
                              cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if error:
            check(proc.returncode and error.lower() in proc.stdout.lower() and not output.exists(),
                  f"{label}: missed rejection\n{proc.stdout}")
            return
        check(proc.returncode == 0, proc.stdout)
        return history(output)

    def write(name, rows):
        path = root / (name+".dat")
        path.write_text("".join(" ".join(f"{v:.17g}" for v in row)+"\n" for row in rows))
        return path

    initial = uniform_load(ratios, 3)
    for model, points in POINTS.items():
        plot = dict(plot_dir=model+"-fields", plot_interval=3, plot_vortex=1) if args.fields else {}
        trial = run(model+"-trial", 1, model=model, coupling="explicit", **SHAFT)
        free = run(model, 3, model=model, **plot, **SHAFT)
        check(len(free) == 4 and all(r["n_points"] == 3*points for r in free), "refined quadrature")
        close(free[0]["thrust"], initial[0], "design thrust")
        close(free[0]["torque"], initial[1], "design torque")
        close(free[1]["torque_used"], (initial[1]+trial[1]["torque"])/2, "predicted speed torque")
        for old, new in zip(free, free[1:]):
            mid = (new["omega"]+old["omega"])/2
            work = DT*(mid*new["torque_used"]+new["applied_power"]-new["generator_power"])
            close(0.5*SHAFT["inertia"]*(new["omega"]**2-old["omega"]**2), work, "shaft work")
            close(new["tsr"], new["omega"]*63/8, "TSR")
            check(new["tsr"] > old["tsr"] and 0 <= new["divergence"] <= 1.e-9, "accepted state")
        if args.fields:
            check_plot(root / plot["plot_dir"])

    # Same initial table value, different slope. Explicit step one sees the same
    # fluid and shaft, so the endpoint torque must change only via TSR lookup.
    changed = write("steeper", [(*row[:4], row[4]*(1.1 if row[1] == 9 else 1), row[5]) for row in samples])
    for label, path in (("normal", curve), ("changed", changed)):
        rows = run(label, 1, coupling="explicit", tip_curve=path, **SHAFT)
        if label == "normal":
            base = rows
        else:
            close(rows[1]["omega"], base[1]["omega"], "trial speed")
            check(abs(rows[1]["torque"]-base[1]["torque"]) > 1, "frozen TSR correction")

    half = [(a[0], 6.5, 0, 3, (a[4]+b[4])/2, (a[5]+b[5])/2)
            for a, b in zip(samples, samples[len(list(table(ratios))):]) if a[1] == 6]
    omega = 6.5*8/63
    expected = uniform_load(write("midpoint", half), 3, omega)
    mid = run("middle", 0, omega=omega)[0]
    close(mid["thrust"], expected[0], "interpolated thrust")
    close(mid["torque"], expected[1], "interpolated torque")
    run("edge", 0, omega=math.nextafter(9.*8/63, math.inf))
    run("outside", 0, "outside", omega=9.001*8/63)
    run("below", 0, "outside", omega=5.99*8/63)
    run("incomplete", 0, "incomplete tip", tip_curve=write("short", samples[:-1]))
    run("repeat", 0, "strictly increasing", tip_curve=write("double", samples*2))
    run("mixed", 0, "either", tip_ratios=ratios)
    run("invalid", 0, "radial count", subdivisions=0)
    run("overflow", 0, "radial count", subdivisions=2**30)
    run("plot", 0, "plot_vortex", plot_vortex=1)
    run("unknown", 0, "advection", advection="other")
    run("save", 1, checkpoint="state", **SHAFT)
    for name, opt in (("curve", dict(tip_curve=changed)), ("adv", dict(advection="upwind")),
                      ("sub", dict(subdivisions=1))):
        run("restart-"+name, 2, "incompatible", restart="state", **opt, **SHAFT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=0)
    parser.add_argument("--fields", action="store_true", help="recompute curl and Q with NumPy")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as temp:
        audit(args, Path(temp))


if __name__ == "__main__":
    main()
