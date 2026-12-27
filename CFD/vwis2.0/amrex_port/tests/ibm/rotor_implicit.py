"""Check same-step shaft torque, independent root, rejection and restart."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from rotor_feedback import (CASES, DAMPING, DT, HOLD, INERTIA, PREFIX, audit, close,
                            require, same_trajectory)

LIMIT = 64
TOL = 1.e-9
STEPS = 5
SHAFT = (f"ibm.rotor_inertia={INERTIA}", f"ibm.generator_damping={DAMPING}")
CONTROLS = (f"ibm.shaft_iterations={LIMIT}", f"ibm.shaft_tolerance={TOL}",
            "ibm.shaft_relaxation=0.65")
REACTION = PREFIX + "torque"
AITKEN = "ibm.shaft_aitken=1"


def check_shaft(rows, source, *, hold=HOLD, dt=DT, tolerance=TOL, applied_torque=0.,
                require_decomposition=True, trapezoidal=False):
    """The fluid impulse and the work use the same accepted angular displacement."""
    stats = audit(rows, None, hold=hold, dt=dt, require_decomposition=require_decomposition,
                  applied_torque=applied_torque)
    require(len(rows) > hold + 1, "missing a free shaft step")
    if "shaft_weight" in rows[0]:
        for row in rows:
            weight = row["shaft_weight"]
            if row["shaft_iterations"] <= 1:
                require(weight == 0., "weight without a relaxation update")
            else:
                require(0.1 <= weight <= 1.2, f"invalid Aitken weight {weight}")
    quadrature_columns = ("shaft_previous_torque", "shaft_torque_target")
    for row in rows:
        require(all((key in row) == trapezoidal for key in quadrature_columns),
                "unexpected shaft quadrature columns")
    for row in rows[:hold + 1]:
        if trapezoidal:
            require(all(row[key] == 0. for key in quadrature_columns), "quadrature on locked shaft")
        require(row["shaft_iterations"] == row["shaft_residual"] == 0, "iteration on locked shaft")
    work_defect = max_residual = max_energy = max_lag = 0.
    iterations = []
    for old, row in zip(rows[hold:], rows[hold+1:]):
        count = row["shaft_iterations"]
        require(count.is_integer() and 1 <= count <= LIMIT, "invalid trial count")
        iterations.append(int(count))
        target = row[source]
        if trapezoidal:
            close(row["shaft_previous_torque"], old[source], "previous accepted torque endpoint", 2.e-13)
            target = (old[source] + row[source]) / 2
            close(row["shaft_torque_target"], target, "trapezoidal torque target", 2.e-13)
        residual = abs(target - row["torque_used"])
        close(row["shaft_residual"], residual, "unrelaxed torque defect", 2.e-14)
        require(residual <= tolerance, f"accepted excessive torque defect {residual}")
        omega, previous = row["rotor_omega"], old["rotor_omega"]
        midpoint = (omega + previous) / 2
        travel = row["rotor_angle"] - old["rotor_angle"]
        close(travel, dt * midpoint, "accepted travel", 2.e-13)
        close(INERTIA * (omega - previous), dt * (row["torque_used"] + applied_torque - DAMPING * midpoint),
              "shaft impulse", 2.e-13)
        close(row["generator_power"], DAMPING * midpoint**2, "damping power", 2.e-13)
        energy = .5 * INERTIA * (omega**2 - previous**2) + dt * row["generator_power"]
        error = abs(energy - (row["torque_used"] + applied_torque) * travel)
        require(error <= 2.e-13, "shaft energy balance")
        stats["applied_work"] += row["torque_used"] * travel
        work_defect += (target - row["torque_used"]) * travel
        max_residual = max(max_residual, residual)
        max_energy = max(max_energy, error)
        max_lag = max(max_lag, abs(row[source] - old[source]))
    require(max(iterations) > 1 and max_lag > 1.e-6, "no actual coupling correction")
    stats.update(iterations=iterations, max_torque_defect=max_residual,
                 shaft_work_residual=max_energy, fluid_work_difference=work_defect,
                 omega=rows[-1]["rotor_omega"])
    return stats


def check_roots(exe, root, trajectories, accelerated=None, *, applied_torque=0., trapezoidal=False):
    """The test driver varies speed directly and rejects every fluid trial."""
    log = root / "reference.log"
    command = [str(exe.resolve()), "surface=rotor.ucd"]
    if applied_torque:
        command.append(f"applied_torque={applied_torque}")
    if trapezoidal:
        command.append("trapezoidal=1")
    with log.open("x") as stream:
        subprocess.run(command, cwd=root, stdout=stream,
                       stderr=subprocess.STDOUT, timeout=300, check=True)
    results = {}
    for line in log.read_text().splitlines():
        if not line.startswith("SHAFT_REFERENCE "):
            continue
        _, name, omega, theta, torque, defect = line.split()
        row = trajectories[name][HOLD + 1]
        require(name not in results and abs(float(defect)) <= 1.e-10, f"{name}: bisection residual")
        comparisons = [(row, name)]
        if accelerated is not None:
            comparisons.append((accelerated[name][HOLD + 1], name + " Aitken"))
        source = "torque_x" if name == "surface" else REACTION
        for trial, label in comparisons:
            close(trial["rotor_omega"], float(omega), label + " independent speed", 1.e-10)
            close(trial["rotor_angle"], float(theta), label + " independent angle", 1.e-12)
            close(trial[source], float(torque), label + " independent torque", 2.e-9)
        results[name] = dict(omega=float(omega), torque=float(torque), defect=float(defect),
                             speed_error=abs(row["rotor_omega"] - float(omega)))
        if accelerated is not None:
            results[name]["aitken_speed_error"] = abs(accelerated[name][HOLD + 1]["rotor_omega"] - float(omega))
    require(results.keys() == trajectories.keys(), "missing reference root")
    return results


def make_solver(args, root):
    subprocess.run([sys.executable, "-B", str(CASES / "make_rotor.py"), "rotor.ucd"],
                   cwd=root, check=True)
    mpi = ["mpiexec", "-n", str(args.ranks)] if args.ranks > 1 else []
    command = [*mpi, str(args.exe.resolve()), str(CASES / "rotor.in")]

    def solve(name, *options, steps=STEPS, error=None, exhausted=False):
        output = root / (name + ".csv")
        log = root / (name + ".log")
        with log.open("x") as stream:
            status = subprocess.run([*command, f"ibm.output={output.name}", f"ibm.steps={steps}",
                                     *options], cwd=root, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=240).returncode
        if error:
            require(status != 0 and error in log.read_text(errors="replace"),
                    f"{name}: expected {error!r}, see {log}")
            if not exhausted:
                require(not output.exists(), f"{name}: rejected configuration created output")
                return
        else:
            require(status == 0, f"{name} failed, see {log}")
        with output.open(newline="") as stream:
            return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]

    return solve


def run(args, root):
    solve = make_solver(args, root)
    summary, histories, accelerated = {}, {}, {}
    for name, source in (("surface", "torque_x"), ("reaction", REACTION)):
        mode = (*SHAFT, f"ibm.shaft_torque={name}", "ibm.rotor_reaction=1",
                f"ibm.persistent_increment={int(name == 'reaction')}")
        rows = solve(name, *mode, *CONTROLS)
        require(len(rows) == STEPS + 1, f"{name}: incomplete trajectory")
        histories[name] = rows
        summary[name] = check_shaft(rows, source)
        require(all("shaft_weight" not in row for row in rows), f"{name}: unexpected Aitken column")

        aitken_rows = solve(name + "-aitken", *mode, *CONTROLS, AITKEN)
        require(len(aitken_rows) == STEPS + 1, f"{name}: incomplete Aitken trajectory")
        aitken_stats = check_shaft(aitken_rows, source)
        for row in aitken_rows:
            require("shaft_weight" in row, f"{name}: missing Aitken weight")
            if row["shaft_iterations"] == 2:
                close(row["shaft_weight"], 0.65, f"{name}: initial Aitken weight", 1.e-14)
        fixed_count = sum(summary[name]["iterations"])
        aitken_count = sum(aitken_stats["iterations"])
        require(aitken_count < fixed_count,
                f"{name}: Aitken used {aitken_count} trials, fixed used {fixed_count}")
        summary[name + "_aitken"] = aitken_stats
        accelerated[name] = aitken_rows

        split = HOLD if name == "surface" else HOLD + 1
        prefix = solve(name + "-prefix", *mode, *CONTROLS, f"ibm.checkpoint={name}", steps=split)
        suffix = solve(name + "-suffix", *mode, *CONTROLS, f"ibm.restart={name}", "ibm.max_grid_size=12")
        require(len(prefix) == split + 1, f"{name}: wrong checkpoint step")
        same_trajectory(rows, prefix + suffix, tol=2.e-9)
        check_shaft(prefix + suffix, source)

    if args.reference:
        summary["independent"] = check_roots(args.reference, root, histories, accelerated)

    # A tiny relaxation must not be able to hide a large raw torque defect.
    failed = solve("exhausted", *SHAFT, "ibm.shaft_iterations=2", "ibm.shaft_relaxation=1.e-12",
                   "ibm.shaft_tolerance=1.e-9", "ibm.checkpoint=failed", "ibm.plot_interval=1",
                   "ibm.plot_dir=plots", error="IBM shaft coupling did not converge in 2 iterations",
                   exhausted=True)
    require("torque residual" in (root / "exhausted.log").read_text(errors="replace"),
            "missing convergence diagnostic")
    same_trajectory(failed, histories["surface"][:HOLD+1], common=True)
    require(not (root / "failed").exists(), "unconverged step saved a checkpoint")
    require(sorted(p.name for p in (root / "plots").iterdir()) == ["plt00000", "plt00001"],
            "unconverged trial produced a plot")
    for name, options in (("explicit", []), ("limit", ["ibm.shaft_iterations=63", *CONTROLS[1:]]),
                          ("tolerance", [CONTROLS[0], "ibm.shaft_tolerance=1.e-8", CONTROLS[2]]),
                          ("relaxation", [*CONTROLS[:2], "ibm.shaft_relaxation=0.4"]),
                          ("aitken", [*CONTROLS, AITKEN])):
        solve("mismatch-" + name, *SHAFT, "ibm.restart=surface", *options,
              error="incompatible format, geometry, surface or configuration")
    for name, options in (("zero", (*SHAFT, "ibm.shaft_iterations=0")),
                          ("prescribed", ("ibm.shaft_iterations=2",)),
                          ("unused", (*SHAFT, "ibm.shaft_tolerance=1.e-9")),
                          ("relax", (*SHAFT, "ibm.shaft_iterations=2", "ibm.shaft_relaxation=1.2")),
                          ("tol", (*SHAFT, "ibm.shaft_iterations=2", "ibm.shaft_tolerance=0"))):
        solve("reject-" + name, *options, error="ibm.shaft_")
    for name, options in (("option", (*CONTROLS, "ibm.shaft_aitken=2")),
                          ("iterations", (AITKEN,)),
                          ("weight", (*CONTROLS[:2], AITKEN, "ibm.shaft_relaxation=0.09"))):
        solve("reject-aitken-" + name, *SHAFT, *options, error="ibm.shaft_aitken")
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
    if args.work:
        args.work.mkdir(parents=True)
        summary = run(args, args.work.resolve())
        (args.work / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    else:
        with tempfile.TemporaryDirectory(dir=args.work_root) as temporary:
            summary = run(args, Path(temporary))
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
