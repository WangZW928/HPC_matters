"""Audit optional per-axis VWiS force scaling across motion and restart."""

import argparse
import math
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, DT, H, NX, NY, NZ, RADIUS, SIDES, check, close, run
from fsi_audit import DAMP, MU, R, TOL, read, verify_defect


def footprint(row):
    # A convex cylinder has one interval per occupied row/column. Count
    # the two projected widths including the one-cell IBM shell on each side.
    apothem = RADIUS * math.cos(math.pi / SIDES)
    normals = [(math.cos((2*i+1)*math.pi/SIDES), math.sin((2*i+1)*math.pi/SIDES))
               for i in range(SIDES)]
    occupied_x, occupied_y = set(), set()
    for j in range(NY):
        y = -2 + (j+.5)*H - row["position_y"]
        for i in range(NX):
            x = -2 + (i+.5)*H - row["position_x"]
            if all(nx*x + ny*y <= apothem for nx, ny in normals):
                occupied_x.add(i)
                occupied_y.add(j)
    return ((len(occupied_y)+2)*H**2*NZ, (len(occupied_x)+2)*H**2*NZ, 0.)


def check_response(rows, strong):
    for row in rows:
        for axis, area in zip("xyz", footprint(row)):
            close(row["fsi_area_"+axis], area, 0, "projected area "+axis)
        force = row["pressure_force_x"] + row["viscous_force_x"]
        close(row["Cd"], 4*force, 1e-13, "unscaled integrated force", 1e-14)
    check(len({r["fsi_area_x"] for r in rows}) > 1, "expected a moving footprint")
    # Independent closed-form BDF2 solve. A weak step uses the last accepted
    # load and area. The strong residual uses the current iterate for both.
    for n, row in enumerate(rows[1:], 1):
        prev = rows[n-1]
        load = row if strong else prev
        defect = 0.
        for axis in "xy":
            q, v = "position_"+axis, "velocity_"+axis
            q0 = rows[n-2][q] if n > 1 else prev[q]-DT*prev[v]
            v0 = rows[n-2][v] if n > 1 else prev[v]
            f = load["pressure_force_"+axis] + load["viscous_force_"+axis]
            a = 1.5/DT
            b = (4*prev[q]-q0)/(2*DT)
            c = (4*prev[v]-v0)/(2*DT) + MU*2*f/load["fsi_area_"+axis]
            speed = (a*c-R*R*b)/(a*(a+2*DAMP*R)+R*R)
            defect = max(defect, abs(row[q]-(b+speed)/a), abs(row[v]-speed))
        verify_defect(row, defect, strong)


def audit(command, work):
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "mesh")
    base = dict(fsi=1, dgf="1 1 0", red_vel=R, damp=DAMP, mu_s=MU,
                initial_displacement="0 0.056 0", initial_velocity="0 0.8 0",
                legacy_force_scaling=1)

    def solve(name, steps=4, first=0, error=None, **overrides):
        options = dict(base, **overrides)
        path = work/f"{name}.csv"
        options.update(output=path.name, steps=steps)
        args = [str(CASES/"static_cylinder.in")] + [f"ibm.{k}={v}" for k, v in options.items()]
        run(command+args, work, name, error)
        if not error:
            return read(path, first, steps)

    weak = solve("weak")
    check_response(weak, False)
    before = solve("before", steps=1, checkpoint="scaled")
    after = solve("after", first=2, restart="scaled", max_grid_size=8)
    check_response(before+after, False)
    for a, b in zip(weak, before+after):
        for key in ("position_x", "position_y", "velocity_x", "velocity_y", "fsi_area_x", "fsi_area_y"):
            close(a[key], b[key], 2e-11, "cross-layout restart "+key)
    strong = solve("strong", str=24, str_tol=TOL, relaxation=.7, aitken=1)
    check_response(strong, True)
    check(any(r["fsi_iterations"] > 1 for r in strong[1:]), "missing coupling iterations")
    disabled = solve("disabled", steps=1, legacy_force_scaling=0, checkpoint="unscaled")
    check("fsi_area_x" not in disabled[0], "unscaled CSV format changed")
    for name, version in (("scaled", "history-v2 "), ("unscaled", "history-v1 ")):
        check(version in (work/name/"Header").read_text(), "unexpected restart history version")
    mismatch = "incompatible format, geometry, surface or configuration"
    solve("wrong_mode", restart="scaled", legacy_force_scaling=0, error=mismatch)
    solve("wrong_history", restart="unscaled", error=mismatch)
    solve("no_translation", fsi=0, error="ibm.legacy_force_scaling requires")
    solve("rotation", fsi=0, rfsi=1, error="ibm.legacy_force_scaling requires")
    solve("invalid", legacy_force_scaling=2, error="ibm.legacy_force_scaling requires")
    print("Legacy force scaling passed. Weak x areas", [r["fsi_area_x"] for r in weak])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--mpi-exec", default="mpiexec")
    parser.add_argument("--mpi-numproc-flag", default="-n")
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("provide positive --ranks")
    launch = [] if args.ranks == 1 else [args.mpi_exec, args.mpi_numproc_flag, str(args.ranks)]
    with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as directory:
        audit(launch+[str(args.exe.resolve())], Path(directory))
