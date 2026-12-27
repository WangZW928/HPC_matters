"""Verify the rotor reaction budget, explicit shaft feedback and restart."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

CASES = Path(__file__).resolve().parents[2] / "cases" / "ibm"
PREFIX = "rotor_reaction_"
INTERFACE = ("geometry", "advection", "diffusion", "pressure", "constraint")
EXTERNAL = ("capacity", "outer", "interior", "seam", "boundary")
FIELDS = ("recorded", "torque", "angular_before", "angular_after", *INTERFACE, *EXTERNAL)
DT = 0.01
INERTIA = 0.2
DAMPING = 0.02
STEPS = 6
HOLD = 1


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def close(actual, expected, detail, tol=2.e-10):
    require(math.isclose(actual, expected, abs_tol=tol, rel_tol=tol),
            f"{detail}: {actual:.17g} vs {expected:.17g}")


def reaction(row, name):
    return row[PREFIX + name]


def audit(rows, source, first_step=0, *, dt=DT, hold=HOLD):
    stats = dict(angular_budget_residual=0., interface_residual=0., shaft_work_residual=0.,
                 reaction_work=0., applied_work=0., switch_steps=0, quiet_steps=0)
    for step, row in enumerate(rows, first_step):
        require(all(map(math.isfinite, row.values())), f"nonfinite output at step {step}")
        require(row["step"] == step, f"incorrect output step {step}")
        close(row["time"], step * dt, "step time")
        omega = row["rotor_omega"]
        torque = row["pressure_moment_x"] + row["viscous_moment_x"]
        close(row["torque_x"], torque, "surface torque")
        close(row["aero_power"], torque * omega, "surface power")
        close(row["Cp"], 2 * torque * omega / math.pi, "surface power coefficient")
        if step <= hold:
            close(row["torque_used"], 0., "held torque")
            close(row["generator_power"], 0., "held generator")
            close(omega, rows[0]["rotor_omega"], "held speed")
        if PREFIX + "recorded" in row:
            require(reaction(row, "recorded") == (step > 0), "reaction accepted flag")
            if step == 0:
                require(all(reaction(row, key) == 0 for key in FIELDS), "reaction startup values")
            else:
                body_impulse = dt * reaction(row, "torque")
                interface = -sum(reaction(row, key) for key in INTERFACE)
                external = sum(reaction(row, key) for key in EXTERNAL)
                delta = reaction(row, "angular_after") - reaction(row, "angular_before")
                close(body_impulse, interface, "interface torque impulse")
                close(delta, external - body_impulse, "fluid angular impulse")
                stats["interface_residual"] = max(stats["interface_residual"], abs(body_impulse - interface))
                stats["angular_budget_residual"] = max(stats["angular_budget_residual"],
                                                       abs(delta - (external - body_impulse)))
        if step == first_step:
            continue
        previous = rows[step - first_step - 1]
        delta_angle = row["rotor_angle"] - previous["rotor_angle"]
        mid = 0.5 * (omega + previous["rotor_omega"])
        close(delta_angle, dt * mid, "shaft angular travel")
        switched = row["newly_revealed"] + row["newly_covered"] > 0
        stats["switch_steps" if switched else "quiet_steps"] += 1
        if PREFIX + "recorded" in row:
            stats["reaction_work"] += reaction(row, "torque") * delta_angle
        if source and step > hold:
            applied = previous[source]
            close(row["torque_used"], applied, "previous accepted torque")
            close(row["generator_power"], DAMPING * mid**2, "generator power")
            close(INERTIA * (omega - previous["rotor_omega"]), dt * (applied - DAMPING * mid),
                  "shaft impulse")
            work = applied * delta_angle
            delta_energy = 0.5 * INERTIA * (omega**2 - previous["rotor_omega"]**2)
            net_work = work - dt * row["generator_power"]
            close(delta_energy, net_work, "shaft work over actual angular displacement")
            stats["applied_work"] += work
            stats["shaft_work_residual"] = max(stats["shaft_work_residual"], abs(delta_energy - net_work))
    return stats


def same_trajectory(reference, candidate, *, common=False, tol=2.e-8):
    require(len(reference) == len(candidate), "restart or observation row count")
    for expected, actual in zip(reference, candidate):
        if common:
            require(all(k in actual for k in expected), "existing CSV columns missing")
        else:
            require(expected.keys() == actual.keys(), "CSV columns changed")
        for key, value in expected.items():
            # Solver iteration counts can vary with the reduction order across boxes.
            if key not in ("projection_iterations", "fallback_stencils"):
                close(actual[key], value, f"step {expected['step']:g} {key}", tol)


def run(args, root, summary):
    subprocess.run([sys.executable, str(CASES / "make_rotor.py"), str(root / "rotor.ucd")],
                   check=True)
    lines = (root / "rotor.ucd").read_text().splitlines()
    nodes = int(lines[3].split()[0])
    for i in range(4, 4 + nodes):
        xyz, z = lines[i].rsplit(" ", 1)
        lines[i] = f"{xyz} {-float(z):.17g}"
    (root / "reverse.ucd").write_text("\n".join(lines) + "\n")
    mpi = ["mpiexec", "-n", str(args.ranks)] if args.ranks > 1 else []
    shaft = (f"ibm.rotor_inertia={INERTIA}", f"ibm.generator_damping={DAMPING}")
    feedback = (*shaft, "ibm.shaft_torque=reaction")

    def solve(name, *options, steps=STEPS, error=None):
        result = root / f"{name}.csv"
        command = [*mpi, str(args.exe.resolve()), str(CASES / "rotor.in"),
                   f"ibm.output={result.name}", f"ibm.steps={steps}", *options]
        log_path = root / f"{name}.log"
        with log_path.open("x") as log:
            process = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, timeout=240)
        if error:
            require(process.returncode != 0 and error in log_path.read_text(errors="replace"),
                    f"{name}: expected {error!r}, see {log_path}")
            require(not result.exists(), f"{name}: rejected input created output")
            return
        require(process.returncode == 0, f"{name} failed, see {log_path}")
        with result.open() as stream:
            return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]

    surface = solve("surface", *shaft, "ibm.checkpoint=surface-final")
    observed = solve("observed", *shaft, "ibm.rotor_reaction=1", "ibm.checkpoint=observed-final")
    require(len(surface) == STEPS + 1, "missing output rows")
    require(all(not key.startswith(PREFIX) for key in surface[0]), "unexpected default CSV columns")
    require(set(observed[0]) - set(surface[0]) == {PREFIX + key for key in FIELDS},
            "observation CSV column difference")
    same_trajectory(surface, observed, common=True, tol=2.e-10)
    summary["observed"] = audit(observed, "torque_x")

    driven = solve("feedback", *feedback)
    summary["feedback"] = audit(driven, PREFIX + "torque")
    require(len(driven) == len(surface), "incomplete feedback trajectory")
    require(abs(summary["feedback"]["reaction_work"]) > 1.e-12 and
            abs(summary["feedback"]["applied_work"]) > 1.e-12, "degenerate work trajectory")
    require(summary["feedback"]["switch_steps"] > 0 or summary["observed"]["switch_steps"] > 0,
            "rotor trajectories never changed tags")
    require(any(abs(row["torque_used"] - old["torque_used"]) > 1.e-8
                for row, old in zip(driven, surface)), "reaction feedback did not change shaft torque")
    same_trajectory(observed[:HOLD + 1], driven[:HOLD + 1], tol=2.e-10)

    quiet = solve("stationary", "ibm.rotor_omega=0", "ibm.rotor_reaction=1", steps=2)
    summary["stationary"] = audit(quiet, None)
    require(summary["stationary"]["quiet_steps"] == 2, "stationary rotor changed tags")

    reverse = solve("reverse", *feedback, "ibm.surface=reverse.ucd",
                    "ibm.rotor_angle=-0.07", "ibm.rotor_omega=-0.5")
    summary["reverse"] = audit(reverse, PREFIX + "torque")
    for forward, reflected in zip(driven, reverse):
        for key in ("rotor_angle", "rotor_omega", "torque_x", "torque_used", PREFIX + "torque"):
            close(forward[key], -reflected[key], f"reflection {key}", 2.e-8)
    close(summary["feedback"]["reaction_work"], summary["reverse"]["reaction_work"],
          "reflection reaction work", 2.e-8)

    for split in (0, 3):
        checkpoint = f"feedback-at-{split}"
        prefix = solve(f"prefix-{split}", *feedback, f"ibm.checkpoint={checkpoint}", steps=split)
        same_trajectory(driven[:split + 1], prefix)
        suffix = solve(f"resume-{split}", *feedback, f"ibm.restart={checkpoint}", "ibm.max_grid_size=12")
        same_trajectory(driven[split + 1:], suffix)
        summary[f"restart_{split}"] = audit(prefix + suffix, PREFIX + "torque")

    # The manifest covers the final shaft sample. Truncating or changing
    # the header must fail before a new history or output file is created.
    for split, payload in ((0, ' 1"'), (3, '"')):
        header = root / f"feedback-at-{split}" / "Header"
        original = header.read_text()
        try:
            header.write_text(original.rstrip().rsplit(" ", 1)[0] + payload + "\n")
            solve(f"reject-history-{split}", *feedback, f"ibm.restart=feedback-at-{split}",
                  error="integrity mismatch")
        finally:
            header.write_text(original)

    solve("reject-enable-feedback", *feedback, "ibm.restart=surface-final", steps=STEPS + 1,
          error="incompatible format, geometry, surface or configuration")
    solve("reject-disable-feedback", *shaft, "ibm.restart=feedback-at-3",
          error="incompatible format, geometry, surface or configuration")
    added = solve("resume-add-observation", *shaft, "ibm.rotor_reaction=1",
                  "ibm.restart=surface-final", steps=STEPS + 1)
    removed = solve("resume-remove-observation", *shaft, "ibm.restart=observed-final", steps=STEPS + 1)
    require(len(added) == len(removed) == 1 and reaction(added[0], "recorded") == 1,
            "observation did not resume as configured")
    same_trajectory(removed, added, common=True)

    solve("reject-conflict", *feedback, "ibm.rotor_reaction=0", error="conflicts with ibm.rotor_reaction=0")
    solve("reject-inertia", "ibm.shaft_torque=reaction", error="positive ibm.rotor_inertia")
    solve("reject-name", "ibm.shaft_torque=unknown", error="requires surface or reaction")
    solve("reject-multiple", "ibm.rotor_reaction=1", "ibm.bodies=left right", error="requires one body")
    for name, option in (("thin", "thin=1"), ("axis", "rotdir=2"), ("stretch", "y_stretch=0.15"),
                         ("wall", "wallfunction=1"), ("remap", "mirror_remap=1"),
                         ("increment", "persistent_increment=1"), ("faces", "load_scheme=legacy_faces")):
        solve(f"reject-{name}", "ibm.rotor_reaction=1", "ibm." + option,
              error="ibm.rotor_reaction requires")
    solve("reject-fsi", "ibm.rotor_reaction=1", "ibm.fsi=1",
          error="FSI requires a moving wall without prescribed motion")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4), default=1)
    paths = parser.add_mutually_exclusive_group(required=True)
    paths.add_argument("--work", type=Path)
    paths.add_argument("--work-root", type=Path)
    args = parser.parse_args()

    def verify(root):
        summary = dict(status="FAIL", ranks=args.ranks)
        try:
            run(args, root, summary)
            summary["status"] = "PASS"
        except Exception as error:
            summary["error"] = str(error)
            raise
        finally:
            (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            print(json.dumps(summary, allow_nan=False), flush=True)

    if args.work is not None:
        args.work.mkdir(parents=True)
        verify(args.work.resolve())
    else:
        with tempfile.TemporaryDirectory(dir=args.work_root) as temporary:
            verify(Path(temporary))


if __name__ == "__main__":
    main()
