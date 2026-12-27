"""Verify external shaft torque, work, restart and rotor shear diagnostics."""

import argparse
import json
import math
from pathlib import Path
import tempfile

from rotor_feedback import HOLD, audit, close, require, same_checkpoint, same_trajectory
from rotor_implicit import AITKEN, CONTROLS, REACTION, SHAFT, check_roots, check_shaft, make_solver

SHEAR_COLUMNS = tuple("rotor_shear_" + stage
                      for stage in ("predicted", "mirrored", "provisional", "projected"))
DRIVE = 0.125
APPLIED = "ibm.shaft_applied_torque"
SHEAR = "ibm.rotor_shear_stages=1"
RESTART_ERROR = "incompatible format, geometry, surface or configuration"


def check_shear(rows, *, enabled, axis="x"):
    for row in rows:
        columns = tuple(key for key in row if key.startswith("rotor_shear_"))
        require(columns == (SHEAR_COLUMNS if enabled else ()), "rotor shear CSV schema")
        if enabled:
            require(all(math.isfinite(row[key]) for key in columns), "nonfinite shear stage")
            close(row[columns[-1]], row["viscous_moment_" + axis], "projected viscous torque", 2.e-10)


def verify(args, root):
    solve = make_solver(args, root)
    released = HOLD + 1
    trajectories, summary = {}, {}
    for name, source in (("surface", "torque_x"), ("reaction", REACTION)):
        reaction = name == "reaction"
        mode = ("ibm.shaft_torque=reaction", "ibm.persistent_increment=1") if reaction else ()
        rows = solve(name, *SHAFT, *mode, *CONTROLS, AITKEN,
                     f"{APPLIED}={-DRIVE}", steps=released)
        require(len(rows) == released + 1, f"{name}: incomplete coupled trajectory")
        require(all("shaft_weight" in row for row in rows), f"{name}: missing Aitken diagnostics")
        summary[name] = check_shaft(rows, source, applied_torque=-DRIVE,
                                    require_decomposition=reaction)
        require(summary[name]["external_work"] < 0., f"{name}: expected negative external work")
        trajectories[name] = rows
    if args.reference:
        summary["independent"] = check_roots(args.reference, root, trajectories,
                                             applied_torque=-DRIVE)

    steps = released + 1
    original = solve("default", *SHAFT, "ibm.checkpoint=default-final", steps=steps)
    zero = solve("zero", *SHAFT, f"{APPLIED}=0", "ibm.checkpoint=zero-final", steps=steps)
    same_trajectory(original, zero, tol=2.e-10)
    same_checkpoint(root / "default-final", root / "zero-final")
    audit(zero, "torque_x")

    drive = (*SHAFT, f"{APPLIED}={DRIVE}")
    explicit = solve("explicit", *drive, steps=steps)
    require(len(explicit) == steps + 1, "incomplete explicit trajectory")
    summary["explicit"] = audit(explicit, "torque_x", applied_torque=DRIVE)
    require(summary["explicit"]["external_work"] > 0., "expected positive external work")
    check_shear(explicit, enabled=False)
    observed = solve("observed", *drive, SHEAR, "ibm.checkpoint=observed-final", steps=released)
    check_shear(observed, enabled=True)
    require(any(abs(row[SHEAR_COLUMNS[0]] - row[SHEAR_COLUMNS[-1]]) > 1.e-10 for row in observed),
            "rotor shear stages did not distinguish the predicted and projected fields")
    same_trajectory(explicit[:released + 1], observed, common=True, tol=2.e-10)
    resumed = solve("resumed", *drive, "ibm.restart=observed-final", steps=steps)
    check_shear(resumed, enabled=False)
    same_trajectory(explicit[released + 1:], resumed, tol=2.e-10)
    summary["restart"] = audit(observed + resumed, "torque_x", applied_torque=DRIVE)

    for name, option in (("omitted", ()), ("changed", (f"{APPLIED}={-DRIVE}",))):
        solve("reject-" + name, *SHAFT, *option, "ibm.restart=observed-final",
              steps=steps, error=RESTART_ERROR)
    solve("reject-inertia", f"{APPLIED}={DRIVE}", steps=released, error="positive ibm.rotor_inertia")
    solve("reject-shear-faces", SHEAR, "ibm.load_scheme=legacy_faces", steps=1,
          error="ibm.rotor_shear_stages requires")
    for index, axis in enumerate(("y", "z"), 1):
        rows = solve("shear-" + axis, f"ibm.rotdir={index}", SHEAR, "ibm.shear_scheme=quadratic",
                     "ibm.moment_center=0.035 -0.023 0.017", steps=1)
        require(len(rows) == 2, f"incomplete {axis}-axis shear history")
        check_shear(rows, enabled=True, axis=axis)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="serial CPU bisection executable")
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4), default=1)
    paths = parser.add_mutually_exclusive_group(required=True)
    paths.add_argument("--work", type=Path)
    paths.add_argument("--work-root", type=Path)
    args = parser.parse_args()
    if args.work is not None:
        args.work.mkdir(parents=True)
        summary = verify(args, args.work.resolve())
        (args.work / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    else:
        with tempfile.TemporaryDirectory(dir=args.work_root) as work:
            summary = verify(args, Path(work))
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
