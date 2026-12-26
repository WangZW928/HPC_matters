"""Audit small streamwise translation on a fixed native IBM mask."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, DT, check, close, run
from face_cli_audit import compare, read
from fsi_audit import DAMP, MU, R, TOL, verify_defect
from legacy_force_audit import footprint
from native_fsi_compare import native_records, response_defect, scaled_force


# F_z at the start of each -str 1 step. Bounds are half the last
# digit of the original %.6e values in Force_Coeff_SI00_0.dat.
NATIVE_WEAK_FORCE = ((.3749838, 5.e-8), (163.4163, 5.e-5),
                     (.7204057, 5.e-8), (.5760452, 5.e-8))


def verify(rows, strong=False, replay=False):
    seed = rows[0]
    check(seed["position_x"] == seed["velocity_x"] == seed["pressure_force_x"] == 0,
          "expected a motionless uniform seed")
    close(scaled_force(seed), *NATIVE_WEAK_FORCE[0], "native FSI seed force")
    if replay:
        check(len(rows) == len(NATIVE_WEAK_FORCE)+1, "incomplete weak replay")
        for step, (force, limit) in enumerate(NATIVE_WEAK_FORCE, 1):
            close(scaled_force(rows[step-1]), force, limit, f"native FSI force at advance {step}")
    for n, row in enumerate(rows):
        close(row["time"], n*DT, 1.e-14, "time")
        check((row["fluid"], row["forced"], row["solid"]) == (5792, 144, 208), "fixed mask")
        for key in ("newly_covered", "newly_revealed", "fallback_stencils", "position_y",
                    "velocity_y", "velocity_z", "fsi_angle", "fsi_omega"):
            close(row[key], 0, 0, key)
        close(row["position_z"], .25, 0, "axis")
        close(row["regular_native_replay"], int(replay), 0, "diagnostic flag")
        close(row["regular_projected"], int(n > 0), 0, "startup")
        for axis, area in zip("xyz", footprint(row)):
            close(row["fsi_area_"+axis], area, 0, "projected area "+axis)
        if not n:
            check(row["fsi_iterations"] == row["projection_iterations"] ==
                  row["momentum_iterations"] == 0 and row["divergence"] > .01,
                  "unexpected seed solve")
            continue
        check(1 <= row["momentum_iterations"] <= 40 and 0 <= row["momentum_residual"] <= 1.e-12,
              "unconverged momentum")
        check(row["projection_iterations"] > 0 and 0 <= row["divergence"] <= 1.e-10,
              "unconverged projection")
        close(row["regular_net"], 0, 1.e-12, "net flux")
        # Weak coupling takes the preceding load. Both modes report the
        # unrelaxed defect for the load actually measured on this candidate.
        actual = response_defect(rows, n, scaled_force(row))
        close(row["fsi_residual"], actual, 2.e-12, "current load defect")
        verify_defect(row, actual if strong else response_defect(rows, n, scaled_force(rows[n-1])), strong)
    check(max(abs(r["velocity_x"]) for r in rows) > 1.e-4, "no streamwise response")
    if strong:
        check(any(r["fsi_iterations"] > 1 for r in rows), "missing coupling iterations")
    else:
        close(rows[1]["position_x"], 4.160754e-8, 5.e-15, "native first displacement")
        close(rows[1]["velocity_x"], 1.248226e-5, 5.e-12, "native first speed")


def record(work, name, rows, archive):
    for row in rows:
        row["translation"] = name
        if name == "native_replay":
            force, limit = NATIVE_WEAK_FORCE[row["advance"]-1]
            close(row["native_force"], force, 0, "wrong native weak trajectory")
            row["force_half_digit"] = limit
            close(row["amrex_force"], row["native_force"], limit, "diagnostic force")
        for key in ("force", "x", "speed"):
            row["delta_"+key] = row["amrex_"+key]-row["native_"+key]
    (work/archive).write_text(json.dumps(rows, allow_nan=False, indent=2)+"\n")
    print(name, [(r["mode"], r["advance"], r["delta_force"], r["delta_speed"]) for r in rows])


def audit(command, work, args):
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "mesh")
    base = dict(fsi=1, dgf="1 0 0", red_vel=R, mu_s=MU, damp=DAMP, str=1, str_tol=TOL,
                relaxation=.7, aitken=1, legacy_force_scaling=1, load_scheme="legacy_faces",
                projection_scheme="legacy_regular", momentum_scheme="legacy_cn",
                regular_translation="moving_wall")

    def solve(label, steps=4, first=0, error=None, **changes):
        path = work/(label+".csv")
        inputs = dict(base, output=path.name, steps=steps)
        inputs.update(changes)
        options = [f"ibm.{k}={v}" for k, v in inputs.items() if v is not None]
        run(command+[str(CASES/"static_cylinder.in")]+options, work, label, error)
        if not error:
            return read(path, first, steps, True)

    weak = solve("weak")
    strong = solve("strong", str=24)
    replay = solve("replay", regular_translation="native_replay")
    verify(weak)
    verify(strong, strong=True)
    verify(replay, replay=True)
    check("WARNING: native_replay is diagnostic only" in (work/"replay.log").read_text(),
          "missing diagnostic warning")
    close(scaled_force(weak[0]), scaled_force(replay[0]), 1.e-12, "different seed")
    # The initial load is identical, so a larger mu_s must move the wall
    # faster. Its pressure and viscous feedback must reach the flow solve.
    faster = solve("faster", steps=1, mu_s=2*MU)
    close(faster[1]["velocity_x"], 2*weak[1]["velocity_x"], 1.e-13, "wall speed")
    check(abs(scaled_force(faster[1])-scaled_force(weak[1])) > 1.e-8, "missing wall feedback")
    check(abs(scaled_force(weak[1])-scaled_force(replay[1])) > 1.e-8, "frozen moving wall")
    print("Moving wall", [(r["fsi_iterations"], r["fsi_residual"]) for r in strong[1:]],
          "change in force", scaled_force(faster[1])-scaled_force(weak[1]))

    if args.weak:
        record(work, "moving_wall", native_records(args.weak, weak, False) +
               native_records(args.strong, strong, True), "comparison.json")
        record(work, "native_replay", native_records(args.weak, replay, False), "replay.json")

    # The seed has a distinct CN startup state. Step 2 also exercises
    # both structural history levels and reflected inlet reconstruction.
    for name, n, count, full, mode in (("seed", 0, 1, weak, "moving_wall"),
                                       ("weak", 2, 1, weak, "moving_wall"),
                                       ("strong", 2, 24, strong, "moving_wall"),
                                       ("frozen", 2, 1, replay, "native_replay")):
        opts = dict(str=count, regular_translation=mode)
        prefix = solve(name+"_prefix", steps=n, checkpoint=name, **opts)
        suffix = solve(name+"_suffix", first=n+1, restart=name, max_grid_size=8, **opts)
        compare(full, prefix+suffix)
    solve("cross_mode", restart="weak", regular_translation="native_replay", error="incompatible format")
    solve("cross_fsi", restart="weak", str=24, error="incompatible format")
    solve("cross_scale", restart="weak", legacy_force_scaling=0, error="incompatible format")
    for label, message, changes in (
        ("unconverged", "FSI coupling did not converge", dict(str=2, str_tol=1.e-18)),
        ("crossing", "fixed cell tags", dict(mu_s=1.e4)),
        ("momentum", "legacy_cn momentum did not converge", dict(momentum_max_iterations=1)),
    ):
        solve(label, steps=1, error=message, checkpoint=label, **changes)
        compare(weak[:1], read(work/(label+".csv"), 0, 0, True))
        check(not (work/label).exists(), label+" published a checkpoint")
    solve("implicit_mode", steps=0, regular_translation=None, error="choose ibm.regular_translation")
    solve("unknown", steps=0, regular_translation="other", error="choose ibm.regular_translation")
    solve("no_fsi", steps=0, fsi=0, legacy_force_scaling=0, error="ibm.regular_translation requires")
    solve("rotation", steps=0, fsi=0, rfsi=1, rotdir=0, legacy_force_scaling=0,
          error="one fixed body or a single translating")
    solve("replay_strong", steps=0, str=24, regular_translation="native_replay",
          error="diagnostic only and requires ibm.str=1")
    solve("projected", steps=0, regular_start="projected", error="legacy_cn and uniform")
    solve("explicit", steps=0, momentum_scheme="explicit", error="legacy_cn and uniform")
    solve("other_loads", steps=0, load_scheme="triangles", error="requires explicit ibm.load_scheme")
    for option in ("initial_displacement", "initial_velocity"):
        solve(option, steps=0, error="zero initial displacement and velocity", **{option: ".01 0 0"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--work-root", type=Path, help="temporary scratch parent")
    target.add_argument("--work", type=Path, help="new directory for CSV, checkpoints and reports")
    parser.add_argument("--weak", type=Path, help="verified original weak fsi.json")
    parser.add_argument("--strong", type=Path, help="verified original strong fsi.json")
    args = parser.parse_args()
    if args.ranks < 1 or bool(args.weak) != bool(args.strong) or (args.weak and not args.work):
        parser.error("require positive ranks and use --weak and --strong together with --work")
    prefix = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    command = prefix+[str(args.exe.resolve())]
    if args.work:
        work = args.work.resolve()
        work.mkdir(parents=True)
        audit(command, work, args)
    else:
        with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as tmp:
            audit(command, Path(tmp), args)


if __name__ == "__main__":
    main()
