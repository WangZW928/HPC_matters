"""Check optional legacy-face loads in the single- and multi-body drivers."""

import argparse
import csv
import math
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, COLUMNS, DT, check, close, run
from fsi_audit import ANGLE, DAMP, EXTERNAL, MU, R, V0, rotation, verify_defect


RAW = {f"native_raw_moment_{axis}" for axis in "xyz"}


def read(path, first, last, faces):
    with path.open(newline="", encoding="ascii") as stream:
        data = csv.DictReader(stream)
        columns = set(data.fieldnames or [])
        check(COLUMNS <= columns and columns & RAW == (RAW if faces else set()), "bad load columns")
        rows = [{k: float(v) for k, v in row.items()} for row in data]
    check(len(rows) == last-first+1, "incomplete accepted history")
    for n, row in enumerate(rows, first):
        check(all(math.isfinite(v) for v in row.values()), "nonfinite load or flow value")
        close(row["step"], n, 0, "step")
        if faces:
            for axis in "xyz":
                physical = row["pressure_moment_"+axis]+row["viscous_moment_"+axis]
                close(row["native_raw_moment_"+axis], -physical, 0, "native moment sign")
    return rows


def compare(reference, other):
    check(len(reference) == len(other), "restart or reorder changed step count")
    for a, b in zip(reference, other):
        for k, v in a.items():
            if k == "projection_iterations":
                continue
            eps = 1.e-8 if "force" in k or "moment" in k or k in ("Cd", "Cl") else 1.e-10
            close(b[k], v, eps, k, 1.e-10)


def audit(command, work):
    for shape in ("cylinder", "rotor"):
        run([sys.executable, "-B", str(CASES/f"make_{shape}.py"), f"{shape}.ucd"], work, shape)

    def solve(label, case, steps, *extra, first=0, scheme="legacy_faces", tandem=False, error=None):
        names = ("front.", "rear.") if tandem else ("",)
        files = [work/f"{label}_{name}csv" for name in names]
        inputs = [str(case), f"ibm.steps={steps}"]
        if scheme:
            inputs.append(f"ibm.load_scheme={scheme}")
        inputs += [f"ibm.{name}output={path.name}" for path, name in zip(files, names)]
        run(command+inputs+list(extra), work, label, error)
        if not error:
            return [read(path, first, steps, scheme == "legacy_faces") for path in files]

    fixed = CASES/"static_cylinder.in"
    triangle, = solve("default", fixed, 1, scheme=None)
    explicit, = solve("triangles", fixed, 1, scheme="triangles")
    compare(triangle, explicit)
    check(set(triangle[0]) == COLUMNS, "default triangle columns changed")
    grid, = solve("faces", fixed, 1)
    for a, b in zip(triangle, grid):
        close(b["wetted_area"], 2.5, 0, "160 Cartesian faces")
        check(abs(b["wetted_area"]-a["wetted_area"]) > .5, "load scheme had no effect")
        for k in ("inlet_flux", "outlet_flux", "divergence"):
            close(a[k], b[k], 1.e-11, "fixed load observation changed the fluid")
    solve("invalid", fixed, 1, scheme="unknown", error="ibm.load_scheme requires")
    solve("mixed", fixed, 1, "ibm.shear_scheme=quadratic", error="ibm.shear_scheme is only valid")

    moving = CASES/"oscillating_cylinder.in"
    reference, = solve("oscillating", moving, 4)
    check(any(r["newly_revealed"] > 0 for r in reference), "motion did not move the mask")
    before, = solve("prefix", moving, 1, "ibm.checkpoint=single")
    after, = solve("restart", moving, 4, "ibm.restart=single", "ibm.max_grid_size=8", first=2)
    compare(reference, before+after)
    solve("incompatible", moving, 4, "ibm.restart=single", scheme="triangles",
          error="incompatible format, geometry, surface or configuration")

    pair = CASES/"tandem.in"
    front, rear = solve("pair", pair, 3, tandem=True)
    init = solve("pair0", pair, 1, "ibm.checkpoint=pair", tandem=True)
    rest = solve("pair1", pair, 3, "ibm.restart=pair", "ibm.max_grid_size=8", first=2, tandem=True)
    reversed_pair = solve("reversed", pair, 3, "ibm.bodies=rear front", tandem=True)
    for i, rows in enumerate((front, rear)):
        compare(rows, init[i]+rest[i])
        compare(rows, reversed_pair[i])
        for row in rows:
            close(row["wetted_area"], 2.5, 0, "per-body face count")
    check(abs(front[0]["pressure_force_x"]-rear[0]["pressure_force_x"]) > 1.e-6,
          "owner selection returned duplicate force")
    # The coefficient conversion belongs to the structure trial only.
    q, v = .01-DT*V0, V0
    for old, new in zip(rear, rear[1:]):
        close(new["fsi_area_y"], .625, 0, "rear projected area")
        fy = new["pressure_force_y"]+new["viscous_force_y"]
        close(new["Cl"], 4*fy, 1.e-13, "CSV force was scaled twice")
        a = 1.5/DT
        b = (4*old["position_y"]-q)/(2*DT)
        c = (4*old["velocity_y"]-v)/(2*DT)+MU*2*fy/.625
        speed = (a*c-R*R*b)/(a*(a+2*DAMP*R)+R*R)
        verify_defect(new, max(abs(new["position_y"]-(b+speed)/a),
                               abs(new["velocity_y"]-speed)), True)
        q, v = old["position_y"], old["velocity_y"]

    # An independently integrated angular response checks the sign used by
    # the motion equation rather than only the paired CSV signs.
    rotor = (CASES/"rotor.in").read_text(encoding="ascii")
    angular = work/"rfsi.in"
    angular.write_text("".join(line for line in rotor.splitlines(True)
                               if not line.startswith("ibm.rotor_")), encoding="ascii")
    spin, = solve("spin", angular, 3, "ibm.rfsi=1", "ibm.rotdir=0", f"ibm.initial_angle={ANGLE}",
                  f"ibm.initial_omega={V0}", f"ibm.applied_moment={EXTERNAL} 0 0",
                  f"ibm.mu_s={MU}", f"ibm.damp={DAMP}", "ibm.str=1")
    rotation(spin)
    print("Legacy-face CLI passed. Rear y and rotor speed", rear[-1]["position_y"], spin[-1]["fsi_omega"])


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
