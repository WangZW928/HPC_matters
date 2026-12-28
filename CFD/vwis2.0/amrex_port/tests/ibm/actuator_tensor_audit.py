"""Compare CUDA direct projection with CG, including moving actuator loads and restart."""

import argparse
from pathlib import Path
import subprocess
import tempfile

from actuator_audit import check, close, history
from actuator_bem import NREL_CASE, run_preprocessor
from actuator_reference import GRID, POINTS, SHAFT


def compare_fields(root, model, step):
    import numpy as np
    from regular_translation_restart import field

    def read(solver):
        directory = root / (model+"-"+solver)
        check([p.name for p in directory.iterdir()] == [f"plt{step:05d}"], "expected final field only")
        return field(directory / f"plt{step:05d}" / "Level_0", "Cell", grid=GRID, cell_components=11)

    direct, cg = read("tensor"), read("cg")
    peak = np.max(np.abs(direct-cg), axis=(1, 2, 3))
    print(model, "max absolute field differences", peak)
    check(np.all(peak <= 2.e-8*np.maximum(1., np.max(np.abs(cg), axis=(1, 2, 3)))), model)


def audit(args, root):
    run_preprocessor("--case", NREL_CASE, "--out", root / "bem", "--tsr-grid", 6, 7, 8, 9)
    cmd = [str(args.exe.resolve()), str(NREL_CASE / "rotor.in")]

    def run(label, steps=6, error=None, **options):
        output = root / (label+".csv")
        controls = dict(model="line", elements=NREL_CASE / "elements.dat", airfoils=NREL_CASE / "airfoils.dat",
                        n_cell=" ".join(map(str, GRID)), max_grid_size=64, steps=steps, output=output,
                        tip_curve=root / "bem" / "tip_curve.dat", pressure_solver="tensor",
                        projection_tolerance=1.e-13, subdivisions=3, advection="mc", **SHAFT)
        controls.update(options)
        proc = subprocess.run([*cmd, *(f"actuator.{k}={v}" for k, v in controls.items())],
                              cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if error:
            check(proc.returncode and error.lower() in proc.stdout.lower(), label+"\n"+proc.stdout)
            if error == "did not converge":
                check([r["step"] for r in history(output)] == [0] and not (root / "bad").exists(),
                      "unconverged step accepted")
            else:
                check(not output.exists(), "unexpected history for "+label)
            return
        check(proc.returncode == 0, proc.stdout)
        rows = history(output)
        check(all(0 <= row["divergence"] <= controls["projection_tolerance"] for row in rows), label)
        return rows

    for model in POINTS:
        def trajectory(solver):
            label = model+"-"+solver
            plot = dict(plot_dir=label, plot_interval=1, plot_vortex=1, plot_start=6) if args.fields else {}
            rows = run(label, model=model, pressure_solver=solver, **plot)
            check([r["step"] for r in rows] == list(range(7)), label)
            return rows

        tensor, cg = trajectory("tensor"), trajectory("cg")
        check(all(r["iterations"] == 1 for r in tensor[1:]), "expected a direct solve")
        check(all(r["iterations"] > 1 for r in cg[1:]), "missing reference iterations")
        for a, b in zip(tensor, cg):
            for k in ("ct", "cp", "thrust", "torque", "power", "tsr", "omega", "angle", "torque_used",
                      "fluid_power", "inlet_flux", "outlet_flux"):
                close(a[k], b[k], model+" "+k, 1.e-9)
        if args.fields:
            compare_fields(root, model, 6)
        if model == "line":
            split = run("first", 3, checkpoint="state")+run("second", restart="state")
            check(len(split) == len(tensor), "restart coverage")
            for full, resumed in zip(tensor, split):
                for k in full:
                    close(full[k], resumed[k], "restart "+k)
            run("mixed", error="incompatible", pressure_solver="cg", restart="state")

    run("layout", error="one box", max_grid_size=12)
    run("solver", error="pressure_solver", pressure_solver="invalid")
    run("invalid-plot", error="plot_start", plot_start=1)
    run("residual", error="did not converge", projection_tolerance=1.e-30, checkpoint="bad")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--fields", action="store_true", help="compare final cell fields using NumPy")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.work_root, prefix="actuator-tensor-") as tmp:
        audit(args, Path(tmp).resolve())


if __name__ == "__main__":
    main()
