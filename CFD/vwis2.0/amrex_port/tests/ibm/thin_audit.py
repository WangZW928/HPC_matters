"""Check a closed sub-cell plate and a planar sheet through application restart."""

import argparse
import csv
import math
from pathlib import Path
import tempfile

from cylinder_audit import check, close, run


def write_plate(path, sheet):
    points = [(x, y, z) for z in (0.45, 1.55)
              for x, y in ((-0.02, -0.55), (0.02, -0.55), (0.02, 0.55), (-0.02, 0.55))]
    faces = [(1, 3, 2), (1, 4, 3), (5, 6, 7), (5, 7, 8), (1, 2, 6), (1, 6, 5),
             (2, 3, 7), (2, 7, 6), (3, 4, 8), (3, 8, 7), (4, 1, 5), (4, 5, 8)]
    if sheet:
        points = [(0, -0.55, 0.45), (0, 0.55, 0.45), (0, 0.55, 1.55), (0, -0.55, 1.55)]
        faces = [(1, 2, 3), (1, 3, 4)]
    with path.open("x", encoding="ascii") as mesh:
        mesh.write(f"{len(points)} {len(faces)} 0 0 0\n")
        for i, (x, y, z) in enumerate(points, 1):
            mesh.write(f"{i} {x} {y} {z}\n")
        for i, (a, b, c) in enumerate(faces, 1):
            mesh.write(f"{i} 1 tri {a} {b} {c}\n")


def audit(command, work, sheet):
    write_plate(work/"plate.ucd", sheet)
    area = 2*1.21 if sheet else 2*(1.21+2*0.04*1.1)
    case = work/"thin.in"
    case.write_text("""ibm.surface = plate.ucd
ibm.prob_lo = -2 -2 0
ibm.prob_hi = 2 2 2
ibm.n_cell = 16 16 8
ibm.max_grid_size = 4
ibm.moment_center = 0 0 1
ibm.reference_area = 1.21
ibm.dt = 0.005
ibm.thin = 1
ibm.fsi = 1
ibm.dgf = 1 0 0
ibm.red_vel = 1
ibm.damp = 0.1
ibm.mu_s = 0.001
ibm.str = 20
ibm.str_tol = 1.e-8
ibm.aitken = 1
ibm.persistent_increment = 1
""", encoding="ascii")

    def solve(name, first, last, *args, error=None):
        output = work/f"{name}.csv"
        run(command+[str(case), f"ibm.output={output}", f"ibm.steps={last}", *args], work, name, error)
        if error:
            return
        with output.open(newline="", encoding="ascii") as stream:
            rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
        check(len(rows) == last-first+1, "thin run lost time levels")
        for step, row in enumerate(rows, first):
            check(all(math.isfinite(x) for x in row.values()), "nonfinite thin-body data")
            check(row["step"] == step and row["solid"] == 0, "unexpected resolved solid")
            check(row["thin_faces"] == 16 and row["thin_forced"] == row["forced"] == 72,
                  "wrong number of supplemental faces or cells")
            check(row["divergence"] <= 1.e-10 and row["wall_flux_error"] == 0, "plate leaked")
            close(row["wetted_area"], area, 1.e-12, "two-sided wetted area")
        return rows

    reference = solve("plate", 0, 3)
    check(abs(reference[0]["pressure_force_x"]) > 1.e-6, "thin plate has no pressure response")
    check(any(row["fsi_iterations"] > 1 for row in reference), "strong iteration not exercised")
    prefix = solve("prefix", 0, 1, "ibm.checkpoint=one.chk")
    suffix = solve("suffix", 2, 3, "ibm.restart=one.chk", "ibm.max_grid_size=6")
    for actual, expected in zip(prefix+suffix, reference):
        for key, value in expected.items():
            if key != "projection_iterations":
                close(actual[key], value, 1.e-8, key, 1.e-10)
    solve("invalid", 0, 1, "ibm.thin=2", error="IBM thin must be 0 or 1")
    solve("wrong_load", 0, 1, "ibm.load_scheme=legacy_faces",
          error="legacy_faces cannot differentiate across a thin IBM body")
    wall = ("ibm.wallfunction=1", "ibm.viscosity=0.00001", "ibm.roughness_size=0.001",
            "ibm.legacy_force_scaling=1")
    profile = solve("wall", 0, 2, *wall, "ibm.checkpoint=wall.chk")
    resumed = solve("wall_after", 3, 3, *wall, "ibm.restart=wall.chk", "ibm.max_grid_size=6")
    whole = solve("wall_full", 0, 3, *wall)
    for sample, ref in zip(profile+resumed, whole):
        for key in ("position_x", "velocity_x", "pressure_force_x", "viscous_force_x", "fsi_area_x"):
            close(sample[key], ref[key], 1.e-8, key, 1.e-10)
    if sheet:
        solve("disabled", 0, 1, "ibm.thin=0", error="IBM body surface must be closed")
    else:
        solve("incompatible", 2, 3, "ibm.restart=one.chk", "ibm.thin=0",
              error="incompatible format, geometry, surface or configuration")
    print("Open" if sheet else "Closed", "thin FSI passed",
          reference[-1]["position_x"], reference[-1]["thin_faces"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("provide positive --ranks")
    command = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    for sheet in (False, True):
        with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as directory:
            audit(command+[str(args.exe.resolve())], Path(directory), sheet)
