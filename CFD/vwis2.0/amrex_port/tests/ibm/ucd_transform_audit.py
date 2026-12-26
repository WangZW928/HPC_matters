"""Compare runtime VWiS UCD coordinate conversion with preprocessed geometry."""

import argparse
import csv
import math
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, check, close, rows, run


def mesh(source, target, scale, offset=(0., 0., 0.)):
    """Create raw or preprocessed coordinates, including the VWiS preamble."""
    lines = [line for line in source.read_text(encoding="ascii").splitlines()
             if line and not line.startswith("#")]
    n = int(lines[0].split()[0])
    with target.open("x", encoding="ascii") as out:
        out.write("VWiS surface\nUCD coordinates\nTriangle mesh\n"+lines[0]+"\n")
        for line in lines[1:n+1]:
            key, *values = line.split()
            out.write(key+" "+" ".join(f"{scale*float(x)+y:.17g}" for x, y in zip(values, offset))+"\n")
        for line in lines[n+1:]:
            out.write(line+"\n")


def compare(a, b):
    check(len(a) == len(b) and a, "different time intervals")
    for expected, actual in zip(a, b):
        check(set(expected) == set(actual), "different output columns")
        for name, value in expected.items():
            if name == "projection_iterations":
                continue
            tol = 2.e-8 if "force" in name or "moment" in name or name in ("Cd", "Cl") else 2.e-10
            close(actual[name], value, tol, name, 1.e-10)


def audit(command, work, full):
    box = CASES / "stretched_box.ucd"
    mesh(box, work / "raw.ucd", 4)
    mesh(box, work / "placed.ucd", 1, (0.125, -0.125, 0.25))
    raw = ["ibm.surface=raw.ucd", "ibm.char_length_ibm=4", "ibm.offset=0.125 -0.125 0.25"]
    placed = ["ibm.surface=placed.ucd", "ibm.moment_center=0.125 -0.125 1.25"]

    def solve(label, geometry, *extra, error=None):
        output = work / (label+".csv")
        args = [str(CASES / "stretched_box.in"), "ibm.y_stretch=0", f"ibm.output={output}"]
        run(command+args+geometry+list(extra), work, label, error)
        if error:
            check(not output.exists(), "incompatible geometry wrote output")
            return
        data = rows(output)
        for row in data:
            for axis, center in zip("xyz", (0.125, -0.125, 1.25)):
                close(row["position_"+axis], center, 0, "grid-unit center offset")
            close(row["wetted_area"], 7.3728, 2.e-12, "scaled area")
        return data

    expected = solve("placed", placed)
    prefix = solve("raw", raw, "ibm.steps=1", "ibm.checkpoint=one.chk")
    suffix = solve("resumed", placed, "ibm.restart=one.chk", "ibm.max_grid_size=8")
    check(len(expected) == 3 and len(prefix) == 2 and len(suffix) == 1, "wrong restart lengths")
    compare(expected, prefix+suffix)
    solve("changed", raw, "ibm.restart=one.chk", "ibm.char_length_ibm=3.9",
          error="incompatible format, geometry, surface or configuration")

    # Each body may use its own file units. Keep the existing body offsets
    # and FSI parameters expressed in grid units.
    cylinder = work / "cylinder.ucd"
    run([sys.executable, "-B", str(CASES / "make_cylinder.py"), str(cylinder)], work, "cylinder")
    scales = {"front": 2., "rear": 0.5}
    converted = []
    for name, scale in scales.items():
        mesh(cylinder, work / (name+".ucd"), scale)
        converted += [f"ibm.{name}.surface={name}.ucd", f"ibm.{name}.char_length_ibm={scale}"]

    def tandem(label, options):
        outputs = {name: work / (name+"_"+label+".csv") for name in scales}
        args = [str(CASES / "tandem.in"), "ibm.steps=1"]
        args.extend(f"ibm.{name}.output={path}" for name, path in outputs.items())
        run(command+args+options, work, label)
        result = {}
        for name, path in outputs.items():
            with path.open(encoding="ascii", newline="") as stream:
                data = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
                check(len(data) == 2 and all(math.isfinite(x) for row in data for x in row.values()),
                      "missing or nonfinite tandem data")
                result[name] = data
        return result

    original, scaled = tandem("original", []), tandem("scaled", converted)
    for name in scales:
        compare(original[name], scaled[name])
    if full:
        solve("zero", raw, "ibm.char_length_ibm=0", error="positive char_length_ibm")
        solve("negative", raw, "ibm.char_length_ibm=-4", error="positive char_length_ibm")
        solve("collapsed", raw, "ibm.char_length_ibm=1e20", error="duplicate nodes")
        solve("outside", raw, "ibm.char_length_ibm=1", error="reaches a nonperiodic boundary")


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
    with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as directory:
        audit(command+[str(args.exe.resolve())], Path(directory), args.full)
    print("UCD physical geometry, scaled restart, offsets and per-body conversions passed")
