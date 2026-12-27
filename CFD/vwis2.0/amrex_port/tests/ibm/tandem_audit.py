"""Check two named bodies in one fluid solve, including order and restart."""

import argparse
import csv
import math
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, COLUMNS, DT, check, close, run
from fsi_audit import DAMP, MU, R, V0, read, verify_defect


def check_paths(command, work):
    """Validate all destinations before creating the first body's CSV."""
    run(command+["--help"], work, "help")
    usage = (work/"help.log").read_text()
    check("Usage: avwis_ibm_flow" in usage and "ibm.<name>.output" in usage, "missing driver help")
    marker = work/"reserved"
    marker.mkdir()
    (marker/"data").write_bytes(b"existing data")
    (work/"alias").symlink_to(marker, target_is_directory=True)
    common = command+[str(CASES/"tandem.in"), "ibm.front.output=reserved/new.csv"]
    conflict = "Overlapping IBM input/output paths"
    for label, extra, error in (
        ("csv_alias", ["ibm.rear.output=alias/new.csv"], conflict),
        ("csv_existing", ["ibm.rear.output=reserved/data"], "Cannot create IBM CSV"),
        ("csv_surface", ["ibm.rear.output=./cylinder.ucd"], conflict),
        ("csv_restart", ["ibm.restart=alias"], conflict),
        ("csv_checkpoint", ["ibm.checkpoint=./rear.csv"], conflict),
        ("csv_plot", ["ibm.plot_dir=rear.csv", "ibm.plot_interval=1"], conflict),
        ("existing_checkpoint", ["ibm.checkpoint=alias"], conflict),
        ("new_parent", ["ibm.checkpoint=missing/chk"], "Cannot create new IBM checkpoint"),
        ("bad_body", ["ibm.rear.dgf=1 0"], "ibm.rear.dgf"),
    ):
        run(common+extra, work, label, error)
        check(not (marker/"new.csv").exists() and not (work/"rear.csv").exists(),
              f"{label} left partial output")
        check((marker/"data").read_bytes() == b"existing data", f"{label} changed input data")


def audit(command, work):
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "mesh")

    check_paths(command, work)
    reference_areas = (0.5, 0.75)

    def solve(label, first=0, last=3, *extra, error=None):
        outputs = [work/f"{label}_{name}.csv" for name in ("front", "rear")]
        inputs = [str(CASES/"tandem.in"), f"ibm.steps={last}", f"ibm.front.output={outputs[0]}",
                  f"ibm.rear.output={outputs[1]}", f"ibm.rear.reference_area={reference_areas[1]}"]
        run(command+inputs+list(extra), work, label, error)
        if error:
            return
        with outputs[0].open(newline="", encoding="ascii") as stream:
            records = csv.DictReader(stream)
            fields = records.fieldnames or []
            check(len(fields) == len(COLUMNS) and set(fields) == COLUMNS, "unexpected passive fields")
            front = [{k: float(v) for k, v in row.items()} for row in records]
        optional = ["fsi_iterations", "fsi_residual", "fsi_angle", "fsi_omega"]
        optional += [f"fsi_area_{axis}" for axis in "xyz"]
        optional += [f"fsi_{state}_residual_{axis}" for state in "qv" for axis in "xyz"]
        with outputs[1].open(newline="", encoding="ascii") as stream:
            check(next(csv.reader(stream)) == fields + optional, "unexpected active column order")
        rear = read(outputs[1], first, last)
        check(len(front) == len(rear), "tandem history length")
        for a, b in zip(front, rear):
            close(a["position_x"], -1.25, 0, "fixed offset")
            close(a["position_y"], 0, 0, "fixed y")
            close(b["position_x"], 1.25, 0, "active offset")
            for key in ("step", "time", "solid", "forced", "divergence"):
                close(a[key], b[key], 0, f"shared flow {key}")
            check(all(math.isfinite(v) for v in a.values()), "nonfinite passive record")
            close(b["fsi_area_y"], 0.625, 0, "per-body projected area")
            for row, area in zip((a, b), reference_areas):
                for coefficient, axis in (("Cd", "x"), ("Cl", "y")):
                    force = row[f"pressure_force_{axis}"] + row[f"viscous_force_{axis}"]
                    close(row[coefficient], force/(0.5*area), 0, f"per-body {coefficient}")
            check(abs(a["pressure_force_x"] - b["pressure_force_x"]) > 1.e-6,
                  "duplicated body forces")
        return front, rear

    fixed, active = solve("continuous")
    q0, v0 = 0.01-DT*V0, V0
    for old, new in zip(active, active[1:]):
        y, v = new["position_y"], new["velocity_y"]
        fy = (new["pressure_force_y"]+new["viscous_force_y"])*2/new["fsi_area_y"]
        a = 1.5/DT
        b = (4*old["position_y"]-q0)/(2*DT)
        c = (4*old["velocity_y"]-v0)/(2*DT) + MU*fy
        exact = (a*c-R*R*b)/(a*(a+2*DAMP*R)+R*R)
        verify_defect(new, max(abs(y-(b+exact)/a), abs(v-exact)), True)
        q0, v0 = old["position_y"], old["velocity_y"]
    check(any(row["fsi_iterations"] > 1 for row in active), "no tandem strong correction")

    before = solve("prefix", 0, 1, "ibm.checkpoint=one.chk")
    after = solve("suffix", 2, 3, "ibm.restart=one.chk", "ibm.max_grid_size=8")
    reverse = solve("reverse", 0, 3, "ibm.bodies=rear front")
    for i, reference in enumerate((fixed, active)):
        for other in (before[i]+after[i], reverse[i]):
            for expected, actual in zip(reference, other):
                for k, value in expected.items():
                    if k == "projection_iterations":
                        continue
                    tol = 1.e-8 if "force" in k or "moment" in k or k in ("Cd", "Cl") else 1.e-10
                    close(actual[k], value, tol, f"body {i} {k}", 1.e-10)
    solve("duplicate", 0, 1, "ibm.bodies=front front", error="distinct identifiers")
    solve("foreign", 0, 3, "ibm.restart=one.chk", "ibm.rear.offset=1 0 0",
          error="incompatible format, geometry, surface or configuration")
    print("Tandem FSI passed", active[-1]["position_y"], active[-1]["fsi_iterations"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("provide positive --ranks")
    launch = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as directory:
        audit(launch+[str(args.exe.resolve())], Path(directory))
