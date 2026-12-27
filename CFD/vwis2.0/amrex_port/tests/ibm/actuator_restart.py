"""Compare a continuous CPU integration with CPU/MPI/CUDA/CPU checkpoint handoffs."""

import argparse
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from actuator_audit import CASES, GRID, MODELS, check, history
from actuator_bem import run_preprocessor
from actuator_reference import GRID as REFERENCE_GRID, NREL_CASE, SHAFT
from regular_translation_restart import field


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "mpi", "cuda", "work"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=2)
    parser.add_argument("--nrel", action="store_true", help="NREL elements, physical kernel and corrected shaft")
    parser.add_argument("--wake", action="store_true", help="add MC transport, refined strips and TSR table to --nrel")
    args = parser.parse_args()
    if args.wake and not args.nrel:
        parser.error("--wake requires --nrel")
    root = args.work.resolve()
    root.mkdir(exist_ok=False)
    limits = {"Velocity": 1.e-9, "Pressure": 1.e-8, "Fx": 1.e-10, "Fy": 1.e-10, "Fz": 1.e-10,
              "loads": 1.e-9, "rotor": 1.e-10, "history": 2.e-9}
    result = {}
    grid = REFERENCE_GRID if args.nrel else GRID
    scales = {}
    if args.wake:
        run_preprocessor("--case", NREL_CASE, "--out", root / "bem", "--tsr-grid", 6, 7, 8, 9)
    if args.nrel:
        # Compare dimensional loads against fixed inlet scales. This also
        # handles the almost-zero transverse resultant on the initial disk.
        force = 0.5 * math.pi * 63**2 * 8**2
        scales = dict(thrust=force, force_y=force, force_z=force,
                      torque=force*63, torque_used=force*63,
                      power=force*8, fluid_power=force*8, generator_power=force*8, applied_power=force*8,
                      inlet_flux=378**2*8, outlet_flux=378**2*8)

    def run(model, backend, label, step, width, previous=None):
        ranks = {"cpu": 1, "mpi": 4, "cuda": args.gpus}[backend]
        prefix = ["mpiexec", "-n", str(ranks)] if ranks > 1 else []
        if args.nrel:
            inputs = NREL_CASE / "rotor.in"
            # The absolute face-flux check below covers faces of 441 m^2.
            # Resolve the pressure solve more tightly than in the wake runs.
            control = dict(model=model, n_cell=" ".join(map(str, grid)), kernel_width=24,
                           projection_tolerance=1.e-14,
                           elements=NREL_CASE / "elements.dat", airfoils=NREL_CASE / "airfoils.dat", **SHAFT)
            if args.wake:
                control.update(advection="mc", subdivisions=3, tip_curve=root / "bem" / "tip_curve.dat")
        else:
            inputs = CASES / (model+".in")
            control = dict(inertia=0.4, generator_damping=0.02, applied_torque=-0.01)
            if model == "disk":
                control.update(disk_curve=CASES/"disk_curve.dat")
            else:
                control.update(polar=CASES/"polar.dat", sections=CASES/"sections.dat")
        name = model+"-"+label
        control.update(dict(steps=step, output=name+".csv", checkpoint=name, max_grid_size=width,
                            hold_steps=2))
        if previous:
            control["restart"] = model+"-"+previous
        cmd = [*prefix, str(getattr(args, backend).resolve()), str(inputs),
               *(f"actuator.{k}={v}" for k, v in control.items())]
        with (root/(name+".log")).open("x") as log:
            subprocess.run(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
        return history(root/(name+".csv"))

    for model in MODELS:
        errors = dict.fromkeys(limits, 0.)
        old = None
        joined = []
        direct = run(model, "cpu", "direct", 12, 16)
        for label, backend, step, width in (("start", "cpu", 2, 12), ("parallel", "mpi", 5, 8),
                                            ("device", "cuda", 9, 16), ("end", "cpu", 12, 12)):
            joined.extend(run(model, backend, label, step, width, old))
            old = label
        check(len(joined) == len(direct) == 13, "incomplete time history")
        for i, (a, b) in enumerate(zip(direct, joined)):
            check(a["step"] == b["step"] == i and a.keys() == b.keys(), "inconsistent columns or steps")
            for k in a:
                if k == "iterations":
                    continue
                group = ("rotor" if k in ("omega", "angle") else
                         "loads" if k in ("thrust", "torque", "power", "fluid_power") else "history")
                errors[group] = max(errors[group], abs(a[k]-b[k])/scales.get(k, 1.))
        for name in ("Velocity", "Pressure", "Fx", "Fy", "Fz"):
            direct_field = field(root/(model+"-direct"), name, grid=grid)
            end_field = field(root/(model+"-end"), name, grid=grid)
            errors[name] = float(np.max(np.abs(end_field-direct_field)))
        print(model, errors, flush=True)
        for key, err in errors.items():
            check(err <= limits[key], f"{model} {key} error {err} exceeds {limits[key]}")
        result[model] = errors
    (root/"restart.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
