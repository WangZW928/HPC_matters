"""Compare a continuous CPU integration with CPU/MPI/CUDA/CPU checkpoint handoffs."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from actuator_audit import CASES, GRID, MODELS, check, history
from regular_translation_restart import field


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "mpi", "cuda", "work"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    root = args.work.resolve()
    root.mkdir(exist_ok=False)
    limits = {"Velocity": 1.e-9, "Pressure": 1.e-8, "Fx": 1.e-10, "Fy": 1.e-10, "Fz": 1.e-10,
              "loads": 1.e-9, "rotor": 1.e-10, "history": 2.e-9}
    result = {}

    def run(model, backend, label, step, width, previous=None):
        ranks = {"cpu": 1, "mpi": 4, "cuda": args.gpus}[backend]
        prefix = ["mpiexec", "-n", str(ranks)] if ranks > 1 else []
        control = ({"disk_curve": CASES/"disk_curve.dat"} if model == "disk" else
                   {"polar": CASES/"polar.dat", "sections": CASES/"sections.dat"})
        name = model+"-"+label
        control.update(dict(steps=step, output=name+".csv", checkpoint=name, max_grid_size=width,
                            inertia=0.4, generator_damping=0.02, hold_steps=2, applied_torque=-0.01))
        if previous:
            control["restart"] = model+"-"+previous
        cmd = [*prefix, str(getattr(args, backend).resolve()), str(CASES/(model+".in")),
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
                errors[group] = max(errors[group], abs(a[k]-b[k]))
        for name in ("Velocity", "Pressure", "Fx", "Fy", "Fz"):
            direct_field = field(root/(model+"-direct"), name, grid=GRID)
            end_field = field(root/(model+"-end"), name, grid=GRID)
            errors[name] = float(np.max(np.abs(end_field-direct_field)))
        print(model, errors, flush=True)
        for key, err in errors.items():
            check(err <= limits[key], f"{model} {key} error {err} exceeds {limits[key]}")
        result[model] = errors
    (root/"restart.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
