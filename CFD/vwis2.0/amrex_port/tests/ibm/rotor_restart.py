"""Verify reaction-driven shaft and field restart across CPU, MPI and single-GPU CUDA."""

import argparse
import csv
import json
import math
from pathlib import Path
import shlex
import sys

import numpy as np

from cylinder_audit import INTEGER_COLUMNS, run
from regular_translation_restart import LIMITS, field
from rotor_feedback import CASES, DAMPING, HOLD, INERTIA, PREFIX, audit, close, require
from rotor_implicit import AITKEN, CONTROLS, check_shaft
from rotor_surface_split import DEFAULT_OFFSET
from shaft_applied import SHEAR_COLUMNS, check_shear

TORQUE = PREFIX + "torque"
FIELDS = ("Velocity", "Pressure", "Fx", "Fy", "Fz")
LAST_STEP = 10
MPI_LAST = 4
INITIAL_SPEED = 0.5


def read_field(path, name, max_width):
    grid = (36, 32, 32)
    bounds = [tuple(map(int, line.split()[:2])) for line in (path / "Header").read_text().splitlines()[2:5]]
    require(bounds == [(0, n-1) for n in grid], f"{path}: unexpected grid")
    return field(path, name, grid=grid, max_width=max_width)


def check_checkpoint(path, row, persistent):
    header = (path / "Header").read_text().splitlines()
    require(header[5].split()[4:6] == ["0", str(int(persistent))],
            f"{path}: checkpoint increment mode differs from requested mode")
    motion = list(map(float, header[-2].split()))
    require(motion[9:11] == [1, 0], f"{path}: accepted x-axis rotor missing")
    close(motion[11], row["rotor_angle"], f"{path}: accepted angle", 0.)
    close(motion[12], row["rotor_omega"], f"{path}: accepted speed", 0.)
    history = shlex.split(header[-1])
    require(len(history) == 1, f"{path}: malformed singleton history")
    version, step, *payload = history[0].split()
    require(version == "history-v3" and int(step) == row["step"], f"{path}: incorrect feedback history")
    close(float(payload[-1]), row[TORQUE], f"{path}: serialized reaction torque", 0.)
    close(float(payload[-4]), row["torque_x"], f"{path}: serialized surface torque", 0.)


def compare_rows(reference, actual):
    differences = {}
    require(len(reference) == len(actual), "accepted step count changed across backends")
    for expected, row in zip(reference, actual):
        require(row.keys() == expected.keys(), "CSV schema changed across backends")
        for key, value in expected.items():
            if key in ("projection_iterations", "fallback_stencils"):
                continue
            if key == "shaft_weight":
                # A ratio of two small residuals. check_shaft bounds each weight
                # separately. Only the accepted solution carries across steps.
                differences[key] = max(differences.get(key, 0.), abs(row[key] - value))
                continue
            if key in INTEGER_COLUMNS or key in (PREFIX + "recorded", "shaft_iterations"):
                limit = 0.
            elif "force" in key or "moment" in key or key in (
                    "Cd", "Cl", "Ct", "Cp", "torque_x", "aero_power", TORQUE, "torque_used"):
                limit = LIMITS["loads"]
            else:
                limit = LIMITS["budget"]
            error = abs(row[key] - value)
            differences[key] = max(differences.get(key, 0.), error)
            require(error <= limit, f"step {row['step']:g} {key}: absolute error {error:.17g} > {limit:g}")
    return differences


def verify(args, work, summary):
    run([sys.executable, "-B", str(CASES / "make_rotor.py"), "rotor.ucd"], work, "surface")
    cpu = [str(args.cpu.resolve())]
    mpi = ["mpiexec", "-n", str(args.ranks), str(args.mpi.resolve())]
    cuda = [str(args.cuda.resolve())]
    controls = ["ibm.persistent_increment=1"] if args.persistent else []
    if args.implicit:
        controls.extend(CONTROLS)
    if args.trapezoidal:
        controls.append("ibm.shaft_quadrature=trapezoidal")
    if args.aitken:
        controls.append(AITKEN)
    if args.load_offset != DEFAULT_OFFSET:
        controls.append(f"ibm.load_offset={args.load_offset}")

    if args.applied_torque is not None:
        controls.append(f"ibm.shaft_applied_torque={args.applied_torque}")
    external_torque = args.applied_torque or 0.

    def solve(name, command, first, last, width, restart=None, *, observe=False):
        options = [] if restart is None else [f"ibm.restart={restart}.chk"]
        if observe:
            options.append("ibm.rotor_shear_stages=1")
        run(command + [str(CASES / "rotor.in"), f"ibm.output={name}.csv", f"ibm.steps={last}",
                       f"ibm.max_grid_size={width}", f"ibm.checkpoint={name}.chk",
                       f"ibm.rotor_omega={INITIAL_SPEED}", f"ibm.rotor_inertia={INERTIA}",
                       f"ibm.generator_damping={DAMPING}", f"ibm.rotor_hold_steps={HOLD}",
                       "ibm.shaft_torque=reaction", *controls, *options], work, name)
        with (work / f"{name}.csv").open(newline="", encoding="ascii") as stream:
            rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
        require([row["step"] for row in rows] == list(range(first, last + 1)), f"{name}: output steps")
        require(("shaft_weight" in rows[0]) == args.aitken, f"{name}: Aitken diagnostics")
        check_shear(rows, enabled=observe)
        check_checkpoint(work / f"{name}.chk", rows[-1], args.persistent)
        return rows

    reference = solve("continuous", cpu, 0, LAST_STEP, 16)
    prefix = solve("cpu", cpu, 0, HOLD, 16)
    middle = solve("mpi", mpi, HOLD + 1, MPI_LAST, 8, "cpu", observe=args.shear_stages)
    suffix = solve("cuda", cuda, MPI_LAST + 1, LAST_STEP, 12, "mpi")
    chain = prefix + middle + suffix
    for name, history in (("reference", reference), ("restart", chain)):
        summary[name] = (check_shaft(history, TORQUE, applied_torque=external_torque,
                                    trapezoidal=args.trapezoidal)
                         if args.implicit else
                         audit(history, TORQUE, require_decomposition=True,
                               applied_torque=external_torque))
    summary["restart_interface"] = []
    for before, after in ((prefix[-1], middle[0]), (middle[-1], suffix[0])):
        require(abs(before[TORQUE]) > 1.e-8, f"step {before['step']:g}: zero feedback across restart")
        # The trapezoidal rule also uses the restored endpoint in its target.
        if not args.implicit:
            close(after["torque_used"], before[TORQUE], "restored torque", 0.)
        if args.trapezoidal:
            close(after["shaft_previous_torque"], before[TORQUE], "restored endpoint", 0.)
        summary["restart_interface"].append(dict(step=int(after["step"]), torque=after["torque_used"]))
    require(chain[HOLD]["rotor_omega"] == INITIAL_SPEED and
            abs(chain[HOLD + 1]["rotor_omega"] - INITIAL_SPEED) > 1.e-8,
            "shaft must hold its startup speed and respond to torque after release")
    summary["max_csv_difference"] = compare_rows(
        reference, [{key: value for key, value in row.items() if key not in SHEAR_COLUMNS}
                    for row in chain])
    summary["switch_steps"] = [int(row["step"]) for row in chain
                               if row["newly_covered"] or row["newly_revealed"]]
    require(summary["switch_steps"], "restart chain never changed mask tags")
    # Verify layout actually changed on the intermediate checkpoint as well.
    read_field(work / "mpi.chk", "Velocity", 8)
    max_fields = {}
    for name in FIELDS:
        expected = read_field(work / "continuous.chk", name, 16)
        actual = read_field(work / "cuda.chk", name, 12)
        error = float(np.max(np.abs(actual - expected)))
        require(error <= LIMITS[name], f"{name}: absolute error {error:.17g} > {LIMITS[name]:g}")
        max_fields[name] = error
    summary["max_field_difference"] = max_fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "mpi", "cuda", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=4, choices=(4,))
    parser.add_argument("--persistent", action="store_true", help="restart with persistent_increment enabled")
    parser.add_argument("--implicit", action="store_true", help="iterate shaft torque on the current step")
    parser.add_argument("--trapezoidal", action="store_true", help="average accepted and trial fluid torque")
    parser.add_argument("--aitken", action="store_true", help="accelerate implicit shaft iteration")
    parser.add_argument("--load-offset", type=float, default=DEFAULT_OFFSET, help="surface sampling offset in [1, 2]")
    parser.add_argument("--applied-torque", type=float, help="signed external shaft torque")
    parser.add_argument("--shear-stages", action="store_true", help="sample rotor shear in the MPI segment")
    args = parser.parse_args()
    if args.applied_torque is not None and not math.isfinite(args.applied_torque):
        parser.error("--applied-torque must be finite")
    if args.aitken and not args.implicit:
        parser.error("--aitken requires --implicit")
    if args.trapezoidal and not args.implicit:
        parser.error("--trapezoidal requires --implicit")
    if not 1. <= args.load_offset <= 2.:
        parser.error("--load-offset must be in [1, 2]")
    work = args.work.resolve()
    work.mkdir(parents=True)
    summary = dict(status="FAIL", ranks=args.ranks, persistent=args.persistent, implicit=args.implicit,
                   aitken=args.aitken, load_offset=args.load_offset, applied_torque=args.applied_torque,
                   shear_stages=args.shear_stages, trapezoidal=args.trapezoidal)
    try:
        verify(args, work, summary)
        summary["status"] = "PASS"
    except Exception as error:
        summary["error"] = str(error)
        raise
    finally:
        (work / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
