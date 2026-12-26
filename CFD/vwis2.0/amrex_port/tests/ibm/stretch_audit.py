"""Audit the fixed y-stretched single-body IBM example and its input boundary."""

import argparse
import csv
import math
from pathlib import Path
import tempfile

from cylinder_audit import CASES, check, close, run


def audit(command, work, full):
    case = CASES / "stretched_box.in"
    surface = CASES / "stretched_box.ucd"

    def solve(name, *extra, error=None, source=case):
        output = work / f"{name}.csv"
        run(command + [str(source), f"ibm.surface={surface}", f"ibm.output={output}", *extra],
            work, name, error)
        if error:
            check(not output.exists(), f"invalid input created {output}")
            return
        with output.open(newline="", encoding="ascii") as stream:
            rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
        check(len(rows) == 3, "stretched run lost time levels")
        for step, row in enumerate(rows):
            check(all(math.isfinite(x) for x in row.values()), "nonfinite stretched result")
            check(row["step"] == step and row["forced"] > 0, "incorrect IBM forcing")
            check(row["divergence"] <= 1.e-10 and row["wall_flux_error"] == 0, "wall leakage")
            close(row["wetted_area"], 7.3728, 1.e-12, "physical area")
            close(row["inlet_flux"], 6.4, 1.e-12, "inlet flux")
            close(row["outlet_flux"], 6.4, 1.e-9, "outlet flux")
            close(row["Cd"], (row["pressure_force_x"] + row["viscous_force_x"]) /
                  (0.5 * 1.3824 * 0.8**2), 1.e-12, "drag normalization", 1.e-12)
        check(abs(rows[-1]["pressure_force_x"]) > 1.e-7, "unresponsive mapped loads")
        return rows

    stretched = solve("positive")
    other = solve("repartition", "ibm.max_grid_size=8")
    for actual, expected in zip(other, stretched):
        check(expected["solid"] == 128, "wrong center classification")
        for key, value in expected.items():
            if key != "projection_iterations":
                close(actual[key], value, 2.e-8, key, 1.e-10)
    negative = solve("negative", "ibm.y_stretch=-0.35", "ibm.shear_scheme=quadratic")
    check(negative[0]["solid"] == 64, "wrong negative stretch classification")
    zero = solve("zero", "ibm.y_stretch=0")
    check(zero[0]["solid"] == 96, "uniform case changed")
    baseline = work / "baseline.in"
    baseline.write_text("".join(line for line in case.read_text(encoding="ascii").splitlines(True)
                                if not line.startswith("ibm.y_stretch")), encoding="ascii")
    plain = solve("plain", source=baseline)
    for actual, expected in zip(zero, plain):
        for key, value in expected.items():
            if key != "projection_iterations":
                close(actual[key], value, 2.e-8, key, 1.e-10)
    solve("bad_stretch", "ibm.y_stretch=1", error="ibm.y_stretch must be finite")
    solve("regular", "ibm.projection_scheme=legacy_regular", "ibm.load_scheme=legacy_faces",
          error="ibm.y_stretch cannot be combined with legacy_regular")
    solve("unsupported", "ibm.thin=1", error="ibm.y_stretch requires one stationary")
    if full:
        solve("regular_seed", "ibm.projection_scheme=legacy_regular", "ibm.regular_start=projected",
              error="ibm.y_stretch cannot be combined with legacy_regular")
        solve("seed", "ibm.regular_start=projected",
              error="ibm.regular_start requires ibm.projection_scheme=legacy_regular")
        for name, options in (
                ("motion", ["ibm.motion_amplitude=0.2 0 0", "ibm.motion_period=2"]),
                ("rotor", ["ibm.rotor_omega=1"]),
                ("fsi", ["ibm.fsi=1", "ibm.dgf=1 0 0", "ibm.red_vel=1",
                         "ibm.damp=0.1", "ibm.mu_s=0.001"])):
            solve(name, *options, error="ibm.y_stretch requires one stationary")
        for name, option in (("wall", "wallfunction=1"), ("remap", "mirror_remap=1"),
                             ("legacy", "load_scheme=legacy_faces")):
            solve(name, f"ibm.{option}", error="ibm.y_stretch requires triangle loads")
        for name, options in (("checkpoint", ["ibm.checkpoint=one"]),
                              ("restart", ["ibm.restart=one"]),
                              ("plots", ["ibm.plot_dir=plots", "ibm.plot_interval=1"])):
            solve(name, *options, error="ibm.y_stretch supports CSV output only")
    print("Fixed y-stretch IBM passed", stretched[-1]["divergence"], stretched[-1]["Cd"])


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
        audit(command + [str(args.exe.resolve())], Path(directory), args.full)
