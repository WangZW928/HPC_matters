"""Audit the Cartesian IBM cylinder examples using the application CSV files."""

import argparse
import csv
import math
from pathlib import Path
import subprocess
import sys
import tempfile

CASES = Path(__file__).resolve().parents[2] / "cases" / "ibm"
DT = 0.005
PERIOD = 0.32
AMPLITUDE = 0.18
NZ = 4
NX = 48
NY = 32
H = 0.125
RADIUS = 0.5
SIDES = 64
SPAN = 0.5
CENTER_Z = 0.25
EPS_DIVERGENCE = 1e-10

INTEGER_COLUMNS = {
    "step", "fluid", "forced", "solid", "newly_revealed", "newly_covered",
    "fallback_stencils", "projection_iterations",
}
VECTOR_COLUMNS = (
    "position", "velocity", "pressure_force", "viscous_force", "pressure_moment", "viscous_moment",
)
COLUMNS = INTEGER_COLUMNS | {
    "time", "initial_divergence", "divergence", "wall_flux_error", "inlet_flux", "outlet_flux",
    "wetted_area", "Cd", "Cl",
} | {f"{name}_{axis}" for name in VECTOR_COLUMNS for axis in "xyz"}


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def close(actual, expected, atol, context, rtol=0.0):
    check(math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol),
          f"{context}: got {actual}, expected {expected} (absolute tolerance {atol})")


def run(command, directory, label, expected_error=None):
    proc = subprocess.run(command, cwd=directory, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=240, check=False)
    (directory / f"{label}.log").write_text(proc.stdout, encoding="utf-8")
    if expected_error is None:
        check(proc.returncode == 0, f"{label} failed ({proc.returncode})\n{proc.stdout}")
    else:
        check(proc.returncode != 0 and expected_error in proc.stdout,
              f"{label} did not report the expected failure\n{proc.stdout}")


REACTION_FIELDS = ("force", "transport", "pressure", "constraint", "geometry", "boundary")
REACTION_FLAG = "reaction_recorded"
REACTION_COLUMNS = {REACTION_FLAG} | {f"reaction_{name}_{d}" for name in REACTION_FIELDS for d in "xyz"}


def rows(path, require_reaction=False):
    with path.open(newline="", encoding="ascii") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or ()
        accepted = (COLUMNS | REACTION_COLUMNS,) if require_reaction else (COLUMNS, COLUMNS | REACTION_COLUMNS)
        check(len(fields) == len(set(fields)) and set(fields) in accepted, f"{path}: unexpected CSV columns")
        result = []
        for values in reader:
            check(set(values) == set(fields) and all(value is not None for value in values.values()),
                  f"{path}: malformed CSV row")
            row = {key: (int(value) if key in INTEGER_COLUMNS or key == REACTION_FLAG else float(value))
                   for key, value in values.items()}
            check(all(math.isfinite(value) for value in row.values()), f"{path}: nonfinite CSV value")
            if REACTION_FLAG in row:
                recorded = row[REACTION_FLAG]
                expected = int(row["step"] > 0)
                check(recorded == expected,
                      f"{path}: invalid reaction flag at step {row['step']}")
                check(recorded or all(row[key] == 0 for key in REACTION_COLUMNS),
                      f"{path}: unrecorded reaction contains nonzero data")
            result.append(row)
    return result


def polygon_mask(position_y):
    # Every cell center in the periodic span sees the same regular polygon.
    # Each edge's perpendicular bisector gives one independent half-plane.
    apothem = RADIUS * math.cos(math.pi / SIDES)
    normal_angles = [math.tau * (side + 0.5) / SIDES for side in range(SIDES)]
    normals = [(math.cos(angle), math.sin(angle)) for angle in normal_angles]
    solid = set()
    for j in range(NY):
        y = -2 + H * (j + 0.5) - position_y
        for i in range(NX):
            x = -2 + H * (i + 0.5)
            if all(nx * x + ny * y <= apothem for nx, ny in normals):
                solid.add((i, j))
    forced = {(i + dx, j + dy) for i, j in solid for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    return solid, forced - solid


def vector(row, name):
    return tuple(row[f"{name}_{axis}"] for axis in "xyz")


def check_sequence(sequence, steps, moving):
    check(len(sequence) == steps + 1, f"expected {steps + 1} accepted rows, got {len(sequence)}")
    area = SIDES * 2 * RADIUS * math.sin(math.pi / SIDES) * SPAN
    inlet_velocity = 1.0
    force_scale = 0.5 * inlet_velocity**2 * (2 * RADIUS * SPAN)
    symmetry_tolerance = EPS_DIVERGENCE * (2 * RADIUS) / inlet_velocity
    last_solid = None
    covered = revealed = 0
    for step, row in enumerate(sequence):
        context = f"{'oscillating' if moving else 'static'} step {step}"
        phase = math.tau * step * DT / PERIOD
        shift = AMPLITUDE * math.sin(phase) if moving else 0
        speed = AMPLITUDE * (math.tau / PERIOD) * math.cos(phase) if moving else 0
        check(row["step"] == step, f"{context}: sequence is not contiguous")
        close(row["time"], step * DT, 2e-15, f"{context}: time")
        for component, expected in zip(vector(row, "position"), (0, shift, CENTER_Z)):
            close(component, expected, 2e-14, f"{context}: position")
        for component, expected in zip(vector(row, "velocity"), (0, speed, 0)):
            close(component, expected, 2e-14, f"{context}: wall velocity")

        solid, forced = polygon_mask(shift)
        expected = {
            "solid": len(solid) * NZ,
            "forced": len(forced) * NZ,
            "fluid": (NX * NY - len(solid) - len(forced)) * NZ,
            "newly_revealed": 0 if last_solid is None else len(last_solid - solid) * NZ,
            "newly_covered": 0 if last_solid is None else len(solid - last_solid) * NZ,
        }
        for field, count in expected.items():
            check(row[field] == count, f"{context}: {field} is {row[field]}, expected {count}")
        last_solid = solid
        covered += row["newly_covered"]
        revealed += row["newly_revealed"]
        check(row["fallback_stencils"] == 0, f"{context}: regular cylinder grid required an interpolation fallback")

        check(0 <= row["projection_iterations"] <= 1000, f"{context}: invalid iteration count")
        check(0 <= row["divergence"] <= EPS_DIVERGENCE, f"{context}: fluid divergence exceeds tolerance")
        check(row["initial_divergence"] >= row["divergence"], f"{context}: divergence increased")
        close(row["wall_flux_error"], 0, 1e-14, f"{context}: wall flux")
        close(row["inlet_flux"], 2, 1e-13, f"{context}: inlet flux")
        close(row["outlet_flux"], row["inlet_flux"], NX * NY * NZ * H**3 * EPS_DIVERGENCE + 1e-13,
              f"{context}: global mass balance")
        close(row["wetted_area"], area, 2e-12, f"{context}: clipped polygon area")

        for coefficient, axis in (("Cd", "x"), ("Cl", "y")):
            force = row[f"pressure_force_{axis}"] + row[f"viscous_force_{axis}"]
            close(row[coefficient], force / force_scale, 1e-13, f"{context}: {coefficient}", 2e-15)
        if not moving:
            # Reflection symmetry makes lift zero. Scale by the resolved drag
            # so the initially impulsive pressure has the same relative allowance.
            close(row["Cl"], 0, symmetry_tolerance * max(1.0, abs(row["Cd"])), f"{context}: symmetric lift")

    check(sequence[0]["projection_iterations"] > 0, "initial condition did not require projection")
    for kind in ("pressure", "viscous"):
        check(any(math.fsum(value**2 for value in vector(row, f"{kind}_force")) > (1e-8)**2
                  for row in sequence), f"{kind} force was never resolved")
    check((covered > 0 and revealed > 0) if moving else covered == revealed == 0,
          "unexpected total classification changes")
    if moving:
        # At the turning points the pressure load opposes the acceleration
        # of the body. The first turning point is also reached in the short test.
        for step in (16, 48):
            if step <= steps:
                row = sequence[step]
                check(row["pressure_force_y"] * row["position_y"] > 0,
                      f"oscillating step {step}: pressure load has the wrong phase")
    if moving and steps == 64:
        viscous_work = DT * math.fsum(row["viscous_force_y"] * row["velocity_y"] for row in sequence[1:])
        check(viscous_work < 0, "oscillating cylinder viscous load did not oppose motion over a cycle")
        for field in ("position_x", "position_y", "position_z", "velocity_x", "velocity_y", "velocity_z"):
            close(sequence[-1][field], sequence[0][field], 2e-14, f"full-period endpoint {field}")
        for field in ("fluid", "forced", "solid"):
            check(sequence[-1][field] == sequence[0][field], f"full-period endpoint {field}")
    if steps:
        check(abs(sequence[0]["Cd"] - sequence[-1]["Cd"]) > 1e-8, "loads did not evolve after initialization")


def check_moment_shift(original, shifted):
    offset = (0.2, -0.15, 0.1)
    close(shifted["wetted_area"], original["wetted_area"], 2e-12, "shifted moment reference area")
    for kind in ("pressure", "viscous"):
        fx, fy, fz = vector(original, f"{kind}_force")
        for value, expected in zip(vector(shifted, f"{kind}_force"), (fx, fy, fz)):
            close(value, expected, 2e-11, f"shifted moment reference {kind} force")
        x, y, z = offset
        cross = (y * fz - z * fy, z * fx - x * fz, x * fy - y * fx)
        for actual, old, delta in zip(vector(shifted, f"{kind}_moment"),
                                      vector(original, f"{kind}_moment"), cross):
            close(actual, old - delta, 2e-11, f"moment translation for {kind} load")


def check_plot(directory):
    expected_steps = (0, 2, 3)
    fields = ["u", "v", "w", "p", "ib_tag", "div"]
    check(sorted(path.name for path in directory.iterdir()) ==
          [f"plt{step:05d}" for step in expected_steps], "unexpected IBM plot frame sequence")
    for step in expected_steps:
        frame = directory / f"plt{step:05d}"
        header = (frame / "Header").read_text(encoding="ascii").splitlines()
        check(header[0] == "HyperCLaw-V1.1" and int(header[1]) == len(fields) and
              header[2:2 + len(fields)] == fields, f"{frame}: invalid plot fields")
        metadata = header[2 + len(fields):]
        check(int(metadata[0]) == 3 and int(metadata[2]) == 0 and int(metadata[7]) == step,
              f"{frame}: wrong dimension, level count or step")
        close(float(metadata[1]), step * DT, 2e-15, f"{frame}: plot time")
        check((frame / "Level_0" / "Cell_H").is_file(), f"{frame}: missing cell data header")


def compare(left, right, name):
    check(len(left) == len(right), f"{name}: backend sequence lengths differ")
    for row, reference in zip(left, right):
        for key in COLUMNS - {"projection_iterations"}:
            context = f"{name} backend step {row['step']} {key}"
            if key in INTEGER_COLUMNS:
                check(row[key] == reference[key], f"{context}: counts differ")
            elif key in {"position_x", "position_y", "position_z", "velocity_x", "velocity_y",
                         "velocity_z", "time", "wetted_area", "inlet_flux"}:
                close(row[key], reference[key], 2e-12, context)
            elif key in {"divergence", "wall_flux_error", "outlet_flux"}:
                close(row[key], reference[key], 2e-10, context)
            else:
                close(row[key], reference[key], 3e-8, context, 2e-8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    executable = parser.add_mutually_exclusive_group()
    executable.add_argument("--exe", type=Path, help="IBM application executable")
    executable.add_argument("--eb-reference", type=Path, help="run the EB reference with a generated UCD")
    location = parser.add_mutually_exclusive_group(required=True)
    location.add_argument("--work", type=Path, help="new directory, or existing results with --compare and no --exe")
    location.add_argument("--work-root", type=Path, help="parent of a unique new results directory")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--mpi-exec", default="mpirun")
    parser.add_argument("--mpi-numproc-flag", default="-n")
    parser.add_argument("--compare", type=Path, help="existing results directory from another backend")
    parser.add_argument("--quick", action="store_true", help="advance 3 static and 16 oscillating steps")
    args = parser.parse_args()
    binary = args.eb_reference if args.eb_reference is not None else args.exe
    if args.ranks <= 0 or (binary is None and (args.compare is None or args.work is None)):
        parser.error("provide an executable and positive --ranks, or compare existing results")
    if args.eb_reference is not None and (args.compare is not None or args.quick):
        parser.error("--eb-reference runs independently of the CSV comparison and --quick")

    if args.work_root is not None:
        directory = Path(tempfile.mkdtemp(prefix="ibm-cylinder-", dir=args.work_root)).resolve()
    else:
        directory = args.work.resolve()
        if binary is not None:
            directory.mkdir()

    if binary is not None:
        launcher = [] if args.ranks == 1 else [args.mpi_exec, args.mpi_numproc_flag, str(args.ranks)]
        application = launcher + [str(binary.resolve())]
        surface = directory / "cylinder.ucd"
        run([sys.executable, "-B", str(CASES / "make_cylinder.py"), str(surface)], directory, "surface")
        if args.eb_reference is not None:
            run(application + [str(surface)], directory, "eb_reference")
            print(f"IBM EB reference passed in {directory}")
            return

    cases = {"static_cylinder": 3 if args.quick else 12, "oscillating_cylinder": 16 if args.quick else 64}
    for name, steps in cases.items():
        if args.exe is not None:
            run(application + [str(CASES / f"{name}.in"), f"ibm.steps={steps}"], directory, name)
        sequence = rows(directory / f"{name}.csv")
        check_sequence(sequence, steps, moving=name == "oscillating_cylinder")
        if args.compare is not None:
            other = rows(args.compare / f"{name}.csv")
            check_sequence(other, steps, moving=name == "oscillating_cylinder")
            compare(sequence, other, name)

    table = directory / "static_cylinder.csv"
    if args.exe is not None:
        static = application + [str(CASES / "static_cylinder.in")]
        run(static + ["ibm.steps=3", "ibm.output=shifted.csv", "ibm.moment_center=0.2 -0.15 0.35",
                      "ibm.plot_interval=2", "ibm.plot_dir=frames"], directory, "shifted")
        check_plot(directory / "frames")
        run(static + ["ibm.steps=0", "ibm.output=occupied_plot.csv", "ibm.plot_interval=1", "ibm.plot_dir=frames"],
            directory, "occupied_plot", "Cannot create new IBM plot directory")
        check_plot(directory / "frames")
        run(static + ["ibm.steps=3", "ibm.output=quadratic.csv", "ibm.shear_scheme=quadratic"],
            directory, "quadratic")
        quadratic = rows(directory / "quadratic.csv")
        check_sequence(quadratic, 3, moving=False)
        linear = rows(table)[:4]
        for a, b in zip(linear, quadratic):
            for key in a:
                if not key.startswith("viscous_") and key not in ("Cd", "Cl"):
                    close(a[key], b[key], 1e-11, f"shear scheme affected {key}", 1e-12)
        check(any(abs(a["viscous_force_x"]-b["viscous_force_x"]) > 1e-8
                  for a, b in zip(linear, quadratic)), "shear scheme did not affect wall traction")
        run(static + ["ibm.shear_scheme=invalid", "ibm.output=invalid_shear.csv"],
            directory, "invalid_shear", "ibm.shear_scheme requires")
        check(not (directory / "invalid_shear.csv").exists(), "invalid shear produced output")
        run(static + ["ibm.steps=3", "ibm.output=increment.csv", "ibm.stationary_increment=1"],
            directory, "increment")
        increment = rows(directory / "increment.csv")
        check_sequence(increment, 3, moving=False)
        compare(increment[:1], linear[:1], "common initialization")
        check(abs(increment[-1]["Cd"]-linear[-1]["Cd"]) > 1e-8, "missing forcing-face update")
        run(application + [str(CASES / "oscillating_cylinder.in"), "ibm.stationary_increment=1",
                           "ibm.output=invalid_motion.csv"], directory, "invalid_motion",
            "stationary_increment requires a fixed body")
        check(not (directory / "invalid_motion.csv").exists(), "unsupported motion produced output")
        run(static + ["ibm.stationary_increment=1", "ibm.persistent_increment=1",
                      "ibm.output=conflict.csv"], directory, "conflict", "mutually exclusive")
        check(not (directory / "conflict.csv").exists(), "conflicting modes produced output")
        run(application + [str(CASES / "oscillating_cylinder.in"), "ibm.persistent_increment=1",
                           "ibm.steps=16", "ibm.output=persistent.csv"], directory, "persistent")
        persistent = rows(directory / "persistent.csv")
        check_sequence(persistent, 16, moving=True)
        baseline_motion = rows(directory / "oscillating_cylinder.csv")
        compare(persistent[:1], baseline_motion[:1], "moving initialization")
        check(abs(persistent[1]["Cl"]-baseline_motion[1]["Cl"]) > 1e-8, "missing persistent update")
        if args.compare is not None:
            for filename in ("quadratic.csv", "increment.csv", "persistent.csv"):
                compare(rows(directory / filename), rows(args.compare / filename), filename)
        baseline = table.read_bytes()
        run(static + ["ibm.steps=0"], directory, "overwrite", "Cannot create IBM CSV")
        check(table.read_bytes() == baseline, "existing output was overwritten")
        run(static + ["ibm.dt=0", "ibm.output=invalid.csv"], directory, "invalid_config", "Invalid IBM input")
        check(not (directory / "invalid.csv").exists(), "invalid input produced CSV output")
        run(static + ["ibm.projection_max_iterations=1", "ibm.output=unconverged.csv"],
            directory, "iteration_limit", "IBM projection did not converge")
        check(not rows(directory / "unconverged.csv"), "failed projection was reported as an accepted step")
        shifted = rows(directory / "shifted.csv")
        check(len(shifted) == 4, "shifted moment-reference check did not complete four frame samples")
        check_moment_shift(rows(table)[0], shifted[0])
    print(f"IBM cylinder audit passed in {directory}")


if __name__ == "__main__":
    main()
