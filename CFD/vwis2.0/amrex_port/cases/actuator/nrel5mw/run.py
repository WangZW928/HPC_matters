"""Run an NREL 5-MW reference rotor in uniform inflow and average each complete turn."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

CASE = Path(__file__).resolve().parent
RPM = 9.1552
MODELS = ("line", "surface", "disk")


def turns(path, count, per_turn):
    with path.open() as stream:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(stream)]
    if len(rows) != count*per_turn+1:
        raise ValueError(f"incomplete history in {path}")
    for step, row in enumerate(rows):
        if (not all(math.isfinite(v) for v in row.values()) or row["step"] != step or
                not math.isclose(row["angle"], math.tau*step/per_turn, abs_tol=1.e-10, rel_tol=1.e-10) or
                row["divergence"] > 1.e-9):
            raise ValueError(f"invalid state at step {step} in {path}")
    for turn in range(1, count+1):
        section = rows[(turn-1)*per_turn:turn*per_turn+1]
        summary = {"turn": turn}
        for k in ("ct", "cp"):
            # Integrate over the full turn, including both boundary samples.
            summary[k] = math.fsum(0.5*(a[k]+b[k]) for a, b in zip(section, section[1:])) / per_turn
        summary["max_divergence"] = max(r["divergence"] for r in section)
        yield summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, required=True, help="path to avwis_actuator_flow")
    p.add_argument("--out", type=Path, required=True, help="new run directory")
    p.add_argument("--model", choices=(*MODELS, "all"), default="all")
    p.add_argument("--ranks", type=int, default=1)
    p.add_argument("--turns", type=int, default=1)
    p.add_argument("--steps-per-turn", type=int, default=96)
    p.add_argument("--cells-per-diameter", type=int, default=12)
    p.add_argument("--max-grid-size", type=int, default=24, help="maximum AMReX box width in cells")
    domain = p.add_mutually_exclusive_group()
    domain.add_argument("--wide", action="store_true", help="8D x 6D x 6D instead of 4D x 3D x 3D")
    domain.add_argument("--focus", action="store_true", help="3D x 2D x 2D near-wake sensitivity test")
    p.add_argument("--subdivisions", type=int, default=1, help="radial samples per tabulated strip")
    p.add_argument("--advection", choices=("upwind", "mc"), default="upwind")
    p.add_argument("--pressure-solver", choices=("cg", "tensor"), default="cg",
                   help="tensor requires a CUDA build, one rank and one box")
    p.add_argument("--kernel-width", type=float, default=0., help="physical spline scale in metres (0 = grid)")
    p.add_argument("--coupling", choices=("predict_correct", "explicit"), default="predict_correct")
    p.add_argument("--tip", action="store_true", help="apply the paired BEM velocity ratios")
    p.add_argument("--plot", action="store_true", help="write the initial and final AMReX plotfiles")
    p.add_argument("--vortex", action="store_true", help="write plotfiles including curl and Q")
    p.add_argument("--plot-interval", type=int, help="also output every N steps")
    p.add_argument("--final-only", action="store_true", help="save only the last plotfile")
    args = p.parse_args()
    n = args.cells_per_diameter
    if args.final_only and args.plot_interval is not None:
        p.error("--final-only and --plot-interval cannot be combined")
    if (min(args.ranks, args.turns, args.steps_per_turn, args.subdivisions) < 1 or
            (args.plot_interval is not None and args.plot_interval < 1) or n < 4 or args.max_grid_size < 4 or
            not math.isfinite(args.kernel_width) or args.kernel_width < 0 or
            0 < args.kernel_width < 126/n or args.steps_per_turn < math.ceil(1.001*math.pi*n)):
        p.error("invalid counts, kernel narrower than one cell or excessive tip travel")
    shape = (3, 2, 2) if args.focus else (8, 6, 6) if args.wide else (4, 3, 3)
    if args.pressure_solver == "tensor" and (args.ranks != 1 or args.max_grid_size < max(shape)*n):
        p.error("tensor requires one rank and --max-grid-size at least the length of the longest axis")
    out = args.out.resolve()
    exe = args.exe.resolve(strict=True)
    out.mkdir(parents=True, exist_ok=False)
    prefix = ["mpiexec", "-n", str(args.ranks)] if args.ranks > 1 else []
    options = dict(elements=CASE / "elements.dat", airfoils=CASE / "airfoils.dat",
                   steps=args.turns*args.steps_per_turn, dt=60/RPM/args.steps_per_turn,
                   coupling=args.coupling, kernel_width=args.kernel_width, max_grid_size=args.max_grid_size,
                   advection=args.advection, subdivisions=args.subdivisions)
    if args.tip:
        subprocess.run([sys.executable, "-B", str(CASE / "bem.py"), "--case", str(CASE),
                        "--out", str(out / "bem")], check=True)
        options["tip_ratios"] = out / "bem" / "tip_ratios.dat"
    if args.pressure_solver == "tensor":
        options["pressure_solver"] = "tensor"
    # Preserve content identities even if a later run uses different table paths.
    inputs = [CASE / "rotor.in", options["elements"], options["airfoils"]]
    if args.tip:
        inputs.append(options["tip_ratios"])
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    (out / "inputs.json").write_text(json.dumps(hashes, indent=2, sort_keys=True)+"\n")
    options["n_cell"] = " ".join(str(i*n) for i in shape)
    if args.wide:
        options.update(prob_lo="-378 -378 -378", prob_hi="630 378 378")
    if args.focus:
        options.update(prob_lo="-126 -126 -126", prob_hi="252 126 126", projection_max_iterations=2400)
    if args.plot or args.vortex or args.plot_interval or args.final_only:
        options.update(plot_interval=args.plot_interval or options["steps"], plot_vortex=int(args.vortex))
        if args.final_only:
            options["plot_start"] = options["steps"]
    results = []
    for model in MODELS if args.model == "all" else (args.model,):
        options.update(model=model, output=model+".csv")
        if model == "disk":
            options["azimuthal"] = 64
        if "plot_interval" in options:
            options["plot_dir"] = model+"-fields"
        cmd = [*prefix, str(exe), str(CASE/"rotor.in"), *(f"actuator.{k}={v}" for k, v in options.items())]
        with (out / (model+".log")).open("x") as stream:
            stream.write("\n".join(cmd)+"\n")
            stream.flush()
            proc = subprocess.run(cmd, cwd=out, stdout=stream, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f"{model} returned {proc.returncode}, see {out / (model+'.log')}")
        for row in turns(out / (model+".csv"), args.turns, args.steps_per_turn):
            result = dict(model=model, tip=int(args.tip), cells_per_diameter=n,
                          width_m=args.kernel_width or 126/n, wide=int(args.wide),
                          steps_per_turn=args.steps_per_turn, coupling=args.coupling, **row,
                          focus=int(args.focus), advection=args.advection, subdivisions=args.subdivisions)
            result["pressure_solver"] = args.pressure_solver
            results.append(result)
            print(model, "turn", row["turn"], "Ct", row["ct"], "Cp", row["cp"], flush=True)
    with (out / "turns.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
