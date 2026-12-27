"""Verify trapezoidal shaft torque, independent roots, rejection and restart."""

import argparse
import json
from pathlib import Path
import tempfile

from rotor_feedback import HOLD, require, same_trajectory
from rotor_implicit import (AITKEN, CONTROLS, REACTION, SHAFT, STEPS, check_roots, check_shaft,
                            make_solver)

QUADRATURE = "ibm.shaft_quadrature"
TRAPEZOIDAL = QUADRATURE + "=trapezoidal"
ENDPOINT = QUADRATURE + "=endpoint"
APPLIED_TORQUE = -0.125
DRIVE = f"ibm.shaft_applied_torque={APPLIED_TORQUE}"
RESTART_ERROR = "incompatible format, geometry, surface or configuration"


def run(args, root):
    solve = make_solver(args, root)
    summary, trajectories = {}, {}
    for name, source in (("surface", "torque_x"), ("reaction", REACTION)):
        reaction = name == "reaction"
        feedback = ("ibm.shaft_torque=reaction", "ibm.persistent_increment=1") if reaction else ()
        controls = (*SHAFT, *feedback, *CONTROLS, AITKEN, DRIVE)
        mode = (*controls, TRAPEZOIDAL)
        checks = dict(applied_torque=APPLIED_TORQUE, require_decomposition=reaction,
                      trapezoidal=True)
        rows = solve(name, *mode)
        require(len(rows) == STEPS + 1, f"{name}: incomplete trajectory")
        trajectories[name] = rows
        summary[name] = check_shaft(rows, source, **checks)
        require(summary[name]["external_work"] < 0., f"{name}: expected negative external work")

        # Resume from the held endpoint and again after a free shaft step.
        for split in (HOLD, HOLD + 1):
            checkpoint = f"{name}-at-{split}"
            prefix = solve(f"{checkpoint}-prefix", *mode, f"ibm.checkpoint={checkpoint}", steps=split)
            suffix = solve(f"{checkpoint}-suffix", *mode, f"ibm.restart={checkpoint}",
                           "ibm.max_grid_size=12")
            require(len(prefix) == split + 1, f"{name}: incorrect checkpoint step")
            same_trajectory(rows, prefix + suffix, tol=2.e-9)
            check_shaft(prefix + suffix, source, **checks)

        solve(f"{name}-restart-endpoint", *controls, ENDPOINT, f"ibm.restart={name}-at-{HOLD}",
              error=RESTART_ERROR)

    if args.reference:
        summary["independent"] = check_roots(args.reference, root, trajectories,
                                             applied_torque=APPLIED_TORQUE, trapezoidal=True)

    endpoint = solve("default", *SHAFT, *CONTROLS, "ibm.checkpoint=endpoint", steps=HOLD + 1)
    explicit = solve("endpoint", *SHAFT, *CONTROLS, ENDPOINT, steps=HOLD + 1)
    same_trajectory(endpoint, explicit)
    check_shaft(explicit, "torque_x", require_decomposition=False)
    solve("restart-default-as-endpoint", *SHAFT, *CONTROLS, ENDPOINT, "ibm.restart=endpoint")
    solve("restart-default-as-trapezoidal", *SHAFT, *CONTROLS, TRAPEZOIDAL,
          "ibm.restart=endpoint", error=RESTART_ERROR)

    failed = solve("exhausted", *SHAFT, TRAPEZOIDAL, DRIVE, "ibm.shaft_iterations=2",
                   "ibm.shaft_relaxation=1.e-12", "ibm.checkpoint=failed",
                   error="IBM shaft coupling did not converge in 2 iterations", exhausted=True)
    same_trajectory(failed, trajectories["surface"][:HOLD + 1], common=True)
    require(not (root / "failed").exists(), "unconverged trapezoidal trial saved a checkpoint")

    for name, options in (
        ("name", (*SHAFT, *CONTROLS, QUADRATURE + "=midpoint")),
        ("iterations", (*SHAFT, TRAPEZOIDAL)),
        ("inertia", (*CONTROLS, TRAPEZOIDAL)),
    ):
        solve("reject-" + name, *options, error=QUADRATURE)
    solve("reject-axis", *SHAFT, *CONTROLS, TRAPEZOIDAL, "ibm.rotdir=2",
          error="IBM generator and inertia options require the x-axis rotor")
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
        summary = run(args, args.work.resolve())
        (args.work / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    else:
        with tempfile.TemporaryDirectory(dir=args.work_root) as work:
            summary = run(args, Path(work))
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
