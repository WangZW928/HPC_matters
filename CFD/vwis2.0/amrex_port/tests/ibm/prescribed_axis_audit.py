"""Check rigid prescribed rotation about x, y and z with changed-layout restart."""

import argparse
import math
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, COLUMNS, check, close, run
from face_cli_audit import RAW, read

ANGLE = .07
DT = .01
TURBINE = {"aero_power", "torque_used", "generator_power", "tsr", "Ct", "Cp"}
PIVOT = (.035, -.023, .017)
OFFSET = (.046, -.012, .037)


def rotated_surface(work, axis):
    # Independently rotate the UCD points about a nonzero reference center.
    # The driver's body offset is applied to both points and center later.
    lines = (work/"rotor.ucd").read_text().splitlines()
    c, s = math.cos(ANGLE), math.sin(ANGLE)
    for i in range(4, 4+int(lines[3].split()[0])):
        node, *point = lines[i].split()
        x, y, z = (float(q)-p for q, p in zip(point, PIVOT))
        if axis == 1:
            result = (c*x+s*z, y, -s*x+c*z)
        else:
            result = (c*x-s*y, s*x+c*y, z)
        lines[i] = node+" "+" ".join(format(p+q, ".17g") for p, q in zip(PIVOT, result))
    name = f"turned{axis}.ucd"
    (work/name).write_text("\n".join(lines)+"\n")
    return name


def equivalent(expected, actual, rotated=False):
    check(len(actual) == len(expected), "trajectory length")
    for row, other in zip(expected, actual):
        check(set(other) == set(row), "changed columns")
        for key, value in row.items():
            if key == "projection_iterations" or (rotated and key == "rotor_angle"):
                continue
            load = any(t in key for t in ("force", "moment", "torque")) or key in ("Cd", "Cl", "Cp", "Ct")
            close(other[key], value, 1.e-8 if load else 1.e-10, key, 1.e-10)


def verify(rows, axis, speed, faces, area, center):
    letter = "xyz"[axis]
    expected = COLUMNS | {"rotor_angle", "rotor_omega", "torque_"+letter}
    if faces:
        expected |= RAW
    if axis == 0:
        expected |= TURBINE
    check(set(rows[0]) == expected, f"wrong {letter} rotation columns")
    for n, row in enumerate(rows):
        close(row["time"], DT*n, 1.e-14, "physical time")
        close(row["rotor_angle"], ANGLE+speed*DT*n, 2.e-14, "angle")
        close(row["rotor_omega"], speed, 0, "prescribed speed")
        for d, c in zip("xyz", center):
            close(row["position_"+d], c, 1.e-14, "world pivot")
            close(row["velocity_"+d], 0, 0, "fixed pivot")
        check(row["solid"] > 0 and row["forced"] > 0, "underresolved rotor")
        check(row["divergence"] <= 1.e-9, "rotating-body divergence")
        close(row["wall_flux_error"], 0, 1.e-12, "rotating wall")
        torque = row["pressure_moment_"+letter]+row["viscous_moment_"+letter]
        close(row["torque_"+letter], torque, 0, "signed shaft torque")
        for direction, name in (("x", "Cd"), ("y", "Cl")):
            f = row["pressure_force_"+direction]+row["viscous_force_"+direction]
            close(row[name], 2*f/area, 1.e-12, "Cartesian force normalization")
    check(any(abs(r["torque_"+letter]) > 1.e-6 for r in rows), "missing torque")
    print(letter, speed, rows[-1]["torque_"+letter], rows[-1]["divergence"])


def audit(command, work, old):
    run([sys.executable, "-B", str(CASES/"make_rotor.py"), "rotor.ucd"], work, "mesh")

    # The same mesh and initial state can also start a torque-driven
    # shaft. Remove the prescribed inputs to avoid mixing the two models.
    case = CASES/"rotor.in"
    driven = work/"driven.in"
    driven.write_text("".join(line for line in case.read_text().splitlines(True)
                              if not line.startswith("ibm.rotor_")))

    def solve(label, steps=3, first=0, error=None, launch=command, source=case, **options):
        path = work/(label+".csv")
        opts = dict(options, steps=steps, output=path.name)
        args = [str(source)]+[f"ibm.{k}={v}" for k, v in opts.items()]
        run(launch+args, work, label, error)
        if not error:
            return read(path, first, steps, options.get("load_scheme") == "legacy_faces")

    # x retains its original checkpoint contract and turbine columns.
    x = solve("x", rotdir=0)
    verify(x, 0, .5, False, math.pi, (0., 0., 0.))
    prefix = solve("prior_x", steps=1, launch=old or command, checkpoint="old_x")
    suffix = solve("resume_x", first=2, restart="old_x", rotdir=0, max_grid_size=8)
    equivalent(x, prefix+suffix)
    check("prescribed-axis" not in (work/"old_x/Header").read_text(), "modified x signature")
    if old:
        prefix = solve("new_x", steps=1, rotdir=0, checkpoint="explicit_x")
        suffix = solve("previous_reader", launch=old, first=2, restart="explicit_x")
        equivalent(x, prefix+suffix)
        print("Bidirectional x checkpoint compatibility passed")

    for axis, speed in ((1, .5), (2, -.5)):
        key = "xyz"[axis]
        options = dict(rotdir=axis, rotor_omega=speed, reference_area=1.7,
                       moment_center=" ".join(map(str, PIVOT)), offset=" ".join(map(str, OFFSET)))
        if axis == 2:
            options["load_scheme"] = "legacy_faces"
        full = solve(key, **options)
        verify(full, axis, speed, axis == 2, 1.7, [p+q for p, q in zip(PIVOT, OFFSET)])
        load_driven = dict(options)
        del load_driven["rotor_omega"]
        external = "0 1 0" if axis == 1 else "0 0 1"
        original, moved = solve(key+"_rfsi", source=driven, steps=1, rfsi=1, str=1,
                                mu_s=.05, damp=.1, applied_moment=external,
                                initial_angle=ANGLE, initial_omega=speed, **load_driven)
        common = COLUMNS | (RAW if axis == 2 else set())
        equivalent([{k: full[0][k] for k in common}], [{k: original[k] for k in common}])
        # On y/z the original angular equation omits damping. The first
        # weak step has zero moment history and uses the initial load.
        omega = speed+DT*.05*(1.+.5*full[0]["torque_"+key])
        close(moved["fsi_omega"], omega, 1.e-12, "torque-driven speed")
        close(moved["fsi_angle"], ANGLE+.5*DT*(speed+omega), 1.e-12, "torque-driven angle")
        check(abs(moved["fsi_omega"]-full[1]["rotor_omega"]) > 1.e-8,
              "prescribed and torque-driven speeds unexpectedly agree")
        turned = rotated_surface(work, axis)
        direct = solve(key+"_direct", steps=0, surface=turned, rotor_angle=0, **options)
        equivalent(full[:1], direct, rotated=True)
        prefix = solve(key+"_prefix", steps=1, checkpoint=key, **options)
        suffix = solve(key+"_suffix", first=2, restart=key, max_grid_size=8, **options)
        equivalent(full, prefix+suffix)
        check(f"prescribed-axis-v1 {axis}" in (work/key/"Header").read_text(), "missing shaft axis")
        for option in ("rotor_inertia", "generator_damping", "rotor_hold_steps"):
            solve(key+"_"+option, steps=0, error="require the x-axis rotor", **options, **{option: 1})
        solve(key+"_axis", restart=key, error="incompatible format", **dict(options, rotdir=3-axis))
        solve(key+"_pivot", restart=key, error="incompatible format",
              **dict(options, moment_center="0 0 0"))
        solve(key+"_tip", steps=1, error="tip travel", **dict(options, rotor_omega=32))
        solve(key+"_area", steps=0, error="force normalization", **dict(options, reference_area=0))
    solve("bad_axis", steps=0, rotdir=3, error="Invalid IBM rotor state")
    solve("bad_x_area", steps=0, rotdir=0, reference_area=1.7, error="swept disk area")
    solve("combined", steps=0, rotdir=1, rfsi=1, error="without prescribed motion")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--legacy-x-exe", type=Path, help="optional pre-axis x-only build")
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("require positive --ranks")
    prefix = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    previous = prefix+[str(args.legacy_x_exe.resolve())] if args.legacy_x_exe else None
    with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as temp:
        audit(prefix+[str(args.exe.resolve())], Path(temp), previous)
