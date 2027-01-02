"""Fixed FP64 work on mapped grids. Run inside the allocation, one GPU per rank."""
import argparse
import json
from pathlib import Path
import re
import statistics
import struct
import sys

import numpy as np

from channel import inputs, run_checked

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tests/performance"))
from analyze import records
from traffic import instrument


def line(path):
    # The physical y coordinate is periodic up to translation. The example
    # source varies along the strong direction and the sheared z lines.
    path.mkdir()
    k, j, i = np.indices((65,)*3)
    y = j/64 + .02*np.sin(2*np.pi*(k % 64)/64)
    grid = path/"grid"
    with grid.open("wb") as f:
        f.write(struct.pack("=4i", 1, 65, 65, 65))
        np.stack((i/4, y, k/4)).tofile(f)
    cfg = path/"inputs"
    cfg.write_text(f"""avwis.n_cell = 64 64 64
avwis.max_grid_size = 16
avwis.periodic = 1 1 1
avwis.grid_format = binary
avwis.grid_file = {grid}
avwis.run.source = user
avwis.run.rate = 0 0 1
avwis.run.nu = 0.01
""")
    return cfg


def validate(text, ranks, count, method, case):
    run, = records(text, "AVWiS run ")
    if ((run["app"], run["backend"], run["precision"], run["integrator"])
            != ("avwis", "cuda", "fp64", method)):
        raise ValueError(run)
    dt = .00125
    for key, value in dict(ranks=ranks, steps=count, time=count*dt, dt=dt,
                           nu=.01, rtol=1e-12, div_tol=5e-11, max_iter=200).items():
        if float(run[key]) != value:
            raise ValueError((key, run))
    rows = list(records(text, "AVWiS step "))
    if len(rows) != count:
        raise ValueError("missing steps")
    for step, row in enumerate(rows, 1):
        if not (int(row["step"]) == step and int(row["ranks"]) == ranks
                and float(row["time"]) == step*dt and float(row["dt"]) == dt
                and float(row["pressure_time"]) == (step-.5)*dt
                and int(row["iterations"]) > 0
                and 0 <= float(row["relative_residual"]) <= 1e-12
                and 0 <= float(row["diffusion_residual"]) <= 1e-12
                and 0 <= float(row["divergence"]) <= 5e-11
                and abs(float(row["mass"])) <= 5e-11
                and (case != "line" or abs(float(row["mean_w"])-.5*(step*dt)**2) < 5e-12)
                and (int(row["diffusion_iterations"]) > 0) == (method == "imex")):
            raise ValueError(row)
    return rows


def difference(one, two, ranks):
    delta = {k: int(two[k])-int(one[k]) for k in ("allreduce", "isend", "isend_bytes")}
    # AMReX skips its collective calls on a one-rank communicator.
    if min(delta.values()) < 0 or (ranks > 1 and not delta["allreduce"]):
        raise ValueError(("invalid PMPI increments", one, two))
    return delta


def study(args, name):
    root = args.output/name
    size, box = (96, 32) if args.large else (48, 24)
    cfg = line(root) if name == "line" else inputs(root, size, box)[0]
    method = "imex" if name == "imex" else "midpoint"

    def sample(app, label, count):
        cmd = [*args.launcher, str(app), "--run", str(cfg), "avwis.run.dt=.00125",
               f"avwis.run.integrator={method}", f"avwis.run.steps={count}"]
        result = run_checked(cmd, timeout=300)
        (root/label).write_text(result.stdout)
        result.check_returncode()
        return result.stdout, validate(result.stdout, args.ranks, count, method, name)

    traffic = []
    first = None
    for count in (1, 2):
        text, rows = sample(args.output/"pmpi", f"traffic-{count}", count)
        work = tuple(rows[0][k] for k in ("iterations", "diffusion_iterations", "pressure_reuses"))
        if first is not None and work != first:
            raise ValueError(("different first step", work, first))
        first = work
        data = sorted(records(text, "traffic "), key=lambda r: int(r["rank"]))
        if [int(r["rank"]) for r in data] != list(range(args.ranks)):
            raise ValueError("incomplete PMPI report")
        traffic.append(data)
    print(name, "step 2", rows[-1]["iterations"], "cycles", rows[-1]["diffusion_iterations"],
          "diffusion iterations", flush=True)
    for one, two in zip(*traffic):
        print("rank", two["rank"], difference(one, two, args.ranks))

    samples = []
    for repeat in range(3):
        text, rows = sample(args.build/"avwis", f"time-{repeat}", 8)
        elapsed = [1000*float(r["seconds"]) for r in rows[2:]]
        if not all(0 < t < float("inf") for t in elapsed):
            raise ValueError(elapsed)
        samples.append(statistics.mean(elapsed))
        for row in text.splitlines():
            if re.search(r"\[The +Arena\] max space .* used ", row):
                print(row)
    print(name, "ms", samples, "median", statistics.median(samples), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--large", action="store_true", help="96 cubed midpoint, Box 32")
    cli.add_argument("build", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("ranks", type=int)
    cli.add_argument("launcher", nargs=argparse.REMAINDER)
    options = cli.parse_args()
    options.output = options.output.resolve()
    options.build = options.build.resolve()
    options.output.mkdir(parents=True)
    manifest = instrument(options.build, options.output/"pmpi", "mpi")
    (options.output/"instrument.json").write_text(json.dumps(manifest, indent=2)+"\n")
    for case in (("midpoint",) if options.large else ("midpoint", "imex", "line")):
        study(options, case)
