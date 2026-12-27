"""Exercise discrete reaction feedback without replacing measured surface tractions."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, DT, REACTION_COLUMNS, REACTION_FLAG, check, close, run
from fsi_audit import DAMP, MU, R, V0, compare_restart, read, translation


def verify_outputs(rows):
    for row in rows:
        check(REACTION_COLUMNS <= row.keys(), "missing reaction columns")
        check(row[REACTION_FLAG] == int(row["step"] > 0), "incorrect reaction time level")
        if not row["step"]:
            check(all(row[name] == 0 for name in REACTION_COLUMNS), "spurious initial reaction")
        # The reported pressure, viscous force and coefficients remain surface quantities.
        for axis, coefficient in (("x", "Cd"), ("y", "Cl")):
            traction = row["pressure_force_"+axis]+row["viscous_force_"+axis]
            close(row[coefficient], traction/0.25, 1.e-13, "surface coefficient")
        for axis in "xyz":
            impulse = sum(row[f"reaction_{part}_{axis}"]
                          for part in ("transport", "pressure", "constraint", "geometry"))
            close(DT*row["reaction_force_"+axis], -impulse, 1.e-13, "force from local impulse")


def oscillator_work(rows, initial, strong):
    """BDF2 quadratic energy identity, including the two signed equation defects."""
    q, v = "position_y", "velocity_y"
    older = {q: initial-DT*V0, v: V0}
    applied = physical = damping = numerical = residual = change = 0.

    def energy(a, b):
        return sum(k*(a[x]**2+(2*a[x]-b[x])**2) for x, k in ((q, R*R), (v, 1.)))/(4*MU)

    for old, current in zip(rows, rows[1:]):
        load = current if strong else old
        force = (load["reaction_force_y"] if load["step"] else
                 load["pressure_force_y"]+load["viscous_force_y"])
        work = DT*force*current[v]
        drag = DT*2*DAMP*R*current[v]**2/MU
        increment = energy(current, old)-energy(old, older)
        loss = sum(k*(current[x]-2*old[x]+older[x])**2
                   for x, k in ((q, R*R), (v, 1.)))/(4*MU)
        defect = 1.5*(R*R*current[q]*current["fsi_q_residual_y"]+
                      current[v]*current["fsi_v_residual_y"])/MU
        close(increment+drag+loss, work+defect, 5.e-14, "BDF2 work identity")
        applied += work
        physical += current["reaction_force_y"]*(current[q]-old[q])
        damping += drag
        numerical += loss
        residual += defect
        change += increment
        older = old
    return dict(applied_end_velocity_work=applied, reaction_displacement_work=physical,
                damping=damping, bdf2_dissipation=numerical, residual_work=residual,
                bdf2_energy_change=change)


def audit(command, work):
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "surface")
    initial = 0.0245
    base = command+[str(CASES/"fsi_cylinder.in"), "ibm.mirror_remap=1", "ibm.open_sweep=1",
                    f"ibm.initial_displacement=0 {initial} 0"]

    def solve(name, last, *options, first=0, error=None):
        path = work/f"{name}.csv"
        run(base+[f"ibm.steps={last}", f"ibm.output={path}", *options], work, name, error)
        if error:
            check(not path.exists(), f"{name} created output")
            return
        return read(path, first, last)

    observe = "ibm.interface_reaction=1"
    feedback = "ibm.fsi_force=reaction"
    reference = solve("surface", 5)
    check(not REACTION_COLUMNS.intersection(reference[0]), "default schema changed")
    recorded = solve("observed", 5, observe, "ibm.fsi_force=surface")
    verify_outputs(recorded)
    compare_restart(reference, recorded)
    translation(recorded, initial, True)
    summary = {}
    strong_trace = weak_trace = None
    for strong, name in ((True, "strong"), (False, "weak")):
        settings = [feedback, "ibm.str=24" if strong else "ibm.str=1"]
        through = solve(name, 5, *settings)
        verify_outputs(through)
        translation(through, initial, strong, reaction=True)
        check(through[3]["newly_revealed"] == 8, "expected switch on step three")
        check(any(abs(r["reaction_force_y"]-r["pressure_force_y"]-r["viscous_force_y"]) > 1.e-5
                  for r in through[1:]), "reaction test has no discriminating load")
        if strong:
            strong_trace = through
            check(abs(through[-1]["velocity_y"]-reference[-1]["velocity_y"]) > 1.e-8,
                  "strong feedback had no effect on motion")
        else:
            weak_trace = through
        prefix = solve(name+"_prefix", 2, *settings, f"ibm.checkpoint={name}.chk")
        tail = solve(name+"_tail", 5, *settings, f"ibm.restart={name}.chk", "ibm.max_grid_size=8", first=3)
        restarted = prefix+tail
        verify_outputs(restarted)
        translation(restarted, initial, strong, reaction=True)
        compare_restart(through, restarted)
        for a, b in zip(restarted, through):
            for key in REACTION_COLUMNS:
                close(a[key], b[key], 1.e-8 if "force" in key else 2.e-10, "restarted "+key)
        summary[name] = oscillator_work(through, initial, strong)
        summary[name].update(velocity_y=through[-1]["velocity_y"],
                             force_y=through[-1]["reaction_force_y"])
    # Compare the two viscous stencils at the same coupling settings.
    wall = "ibm.wall_extrapolation=1"
    refined = solve("extrapolated", 5, feedback, wall, "ibm.checkpoint=wall.chk")
    verify_outputs(refined)
    translation(refined, initial, True, reaction=True)
    check(abs(refined[-1]["reaction_transport_y"]-strong_trace[-1]["reaction_transport_y"]) > 1.e-9,
          "extrapolation did not change the viscous impulse")
    summary["extrapolated"] = oscillator_work(refined, initial, True)
    # A step-zero restart must retain the surface seed for the first weak step.
    zero = solve("zero", 0, feedback, "ibm.str=1", "ibm.checkpoint=zero.chk")
    next_step = solve("seed", 1, feedback, "ibm.str=1", "ibm.restart=zero.chk", first=1)
    compare_restart(weak_trace[:2], zero+next_step)
    translation(zero+next_step, initial, False, reaction=True)
    for name, flags, expected in (
        ("change_wall", ["ibm.restart=strong.chk", feedback, wall], "incompatible format"),
        ("drop_wall", ["ibm.restart=wall.chk", feedback], "incompatible format"),
        ("wall_only", [wall, "ibm.open_sweep=0", "ibm.mirror_remap=0"], "requires mirror_remap"),
        ("change_force", ["ibm.restart=strong.chk", observe], "incompatible format"),
        ("disabled", [feedback, "ibm.interface_reaction=0"], "conflicts with ibm.interface_reaction"),
        ("no_mirror", [feedback, "ibm.open_sweep=0", "ibm.mirror_remap=0"], "requires mirror_remap"),
        ("bad_force", ["ibm.fsi_force=other"], "requires surface or reaction"),
        ("scaled", [feedback, "ibm.legacy_force_scaling=1"], "requires projected startup"),
        ("viscous", [feedback, "ibm.str=1", "ibm.fsi_startup=viscous_only"], "requires projected startup"),
        ("legacy", [feedback, "ibm.load_scheme=legacy_faces"], "requires projected startup"),
    ):
        solve(name, 5, *flags, error=expected)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--work", type=Path)
    target.add_argument("--work-root", type=Path)
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("positive process count required")
    launcher = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    command = launcher+[str(args.exe.resolve())]
    if args.work:
        args.work.mkdir(parents=True)
        result = audit(command, args.work.resolve())
        (args.work/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    else:
        with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as directory:
            result = audit(command, Path(directory))
    print(json.dumps(result, allow_nan=False, indent=2))
