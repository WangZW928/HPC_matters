"""Audit optional surface observations of a stationary Cartesian IBM flow."""

import argparse
import csv
import math
from pathlib import Path
import tempfile

from cylinder_audit import CASES, check, close, rows, run
from surface_output_audit import FIELDS


def read_frame(path, step, forced):
    with path.open(newline="", encoding="ascii") as stream:
        records = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    check(len(records) == 12, "one CSV row required per box triangle")
    for i, row in enumerate(records):
        check(all(math.isfinite(v) for v in row.values()), "nonfinite surface output")
        check(row["face"] == i+1 and row["step"] == step and row["time"] == step*0.004,
              "triangle number, step or time")
        check(row["count"] > 0 and row["history_steps"] == max(0, step-1), "wrong history")
        if step < 2:
            check(all(row[name] == 0 for name in ("UV", "VW", "WU", "mean_shear_stress")),
                  "warm-up snapshot counted as history")
        if step == 0:
            close(row["u_"], 0.8, 2.e-14, "initial donor velocity")
    close(sum(row["area"] for row in records), 7.3728, 1.e-13, "box surface area")
    check(sum(row["count"] for row in records) == forced, "missing or duplicated forcing point")
    if step == 0:
        check(any(row["shear_stress"] == 0 and abs(row["p"]) > 1.e-4 for row in records),
              "zero-shear pressure missing")
    if step >= 2:
        check(any(row["mean_shear_stress"] > 1.e-6 for row in records), "mean shear missing")
    return records


def compare_tecplot(path, step, records):
    lines = path.read_text(encoding="ascii").splitlines()
    check("N=8, E=12" in lines[1] and f'T="step {step}"' in lines[1], "wrong zone")
    close(float(lines[1].split("SOLUTIONTIME=")[1]), step*0.004, 0, "Tecplot time")
    values = [float(x) for line in lines[2:] for x in line.split()]
    check(len(values) == 48+144+36, "incorrect Tecplot block lengths")
    for i, row in enumerate(records):
        for k, field in enumerate(FIELDS):
            close(values[48+12*k+i], row[field], 3.e-8 if field == "p" else 3.e-10, field)
        check(tuple(values[192+3*i:195+3*i]) == tuple(row[k] for k in ("v1", "v2", "v3")),
              "wrong triangle connectivity")


def audit(command, work, full):
    def simulate(label, *options, expected=None):
        run(command + ["ibm.output="+label+".csv", *options], work, label, expected)
        if expected is None:
            return rows(work / (label+".csv"))
        check(not (work / (label+".csv")).exists(), "invalid inputs wrote a flow output")

    baseline = simulate("plain")
    observed = simulate("observed", "ibm.surface_dir=stats", "ibm.surface_interval=1")
    check(len(baseline) == len(observed) == 4, "missing accepted flow step")
    check({p.name for p in (work / "stats").iterdir()} ==
          {f"surface{n:06d}_0.csv" for n in range(4)}, "wrong CSV output interval")
    frames = []
    for n, row in enumerate(observed):
        for name, value in row.items():
            close(value, baseline[n][name], 3.e-9, "statistics changed "+name)
        frames.append(read_frame(work / "stats" / f"surface{n:06d}_0.csv", n, row["forced"]))
    simulate("tec", "ibm.surface_dir=blocks", "ibm.surface_interval=2",
             "ibm.surface_format=tecplot", "ibm.max_grid_size=8")
    check({p.name for p in (work / "blocks").iterdir()} ==
          {f"surface{n:06d}_0.dat" for n in (0, 2, 3)}, "interval and final output")
    for n in (0, 2, 3):
        compare_tecplot(work / "blocks" / f"surface{n:06d}_0.dat", n, frames[n])
    rough = simulate("rough", "ibm.surface_dir=wall", "ibm.surface_interval=1",
                     "ibm.wallfunction=1", "ibm.roughness_size=0.001")
    wall = [read_frame(work / "wall" / f"surface{n:06d}_0.csv", n, row["forced"])
            for n, row in enumerate(rough)]
    for a, b in zip(wall[0], frames[0]):
        close(a["shear_stress"], b["shear_stress"], 1.e-14, "startup wall condition")
    check(any(abs(a["shear_stress"]-b["shear_stress"]) > 1.e-4
              for a, b in zip(wall[1], frames[1])), "wall function not sampled at positive time")
    if full:
        options = ["ibm.surface_dir=bad", "ibm.surface_interval=1"]
        for label, extra, message in [
                ("resume", ["ibm.restart=missing"], "do not support checkpoint/restart"),
                ("save", ["ibm.checkpoint=save"], "do not support checkpoint/restart"),
                ("stretch", ["ibm.y_stretch=0.3"], "one stationary closed body"),
                ("regular", ["ibm.projection_scheme=legacy_regular", "ibm.load_scheme=legacy_faces"],
                 "one stationary closed body"),
                ("mirror", ["ibm.mirror_remap=1"], "one stationary closed body"),
                ("moving", ["ibm.motion_amplitude=0 0.01 0", "ibm.motion_period=1"],
                 "one stationary closed body"),
                ("thin", ["ibm.thin=1"], "one stationary closed body"),
                ("format", ["ibm.surface_format=unknown"], "csv or tecplot")]:
            simulate(label, *options, *extra, expected=message)
        check(not (work / "bad").exists(), "incompatible input created surface directory")
        simulate("existing", "ibm.surface_dir=stats", "ibm.surface_interval=1",
                 expected="Cannot create new IBM surface directory")
        simulate("missing", "ibm.surface_dir=bad", expected="ibm.surface_interval")
        simulate("invalid", "ibm.surface_dir=bad", "ibm.surface_interval=0", expected="positive interval")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("provide positive --ranks")
    command = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    command.extend([str(args.exe.resolve()), str(CASES / "stretched_box.in"),
                    "ibm.surface="+str(CASES / "stretched_box.ucd"), "ibm.y_stretch=0", "ibm.steps=3"])
    with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as directory:
        audit(command, Path(directory), args.full)
    print("Stationary surface observer, time levels, layout invariance and CSV/Tecplot passed")
