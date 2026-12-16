"""Split an official NASA 3-D formatted Plot3D grid and run the AMReX audit."""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np


def partition(path, destination):
    with path.open() as grid:
        if int(grid.readline()) != 1:
            raise ValueError("expected one unmodified official 3-D block")
        shape = tuple(map(int, grid.readline().split()))
        if len(shape) != 3:
            raise ValueError("run NASA make3d_bump on the supplied 2-D grid first")
        values = np.fromstring(grid.read().replace("D", "E").replace("d", "e"), sep=" ")
    nodes = values.reshape(3, *shape[::-1]).transpose(3, 2, 1, 0)
    if not np.all(np.isfinite(nodes)):
        raise ValueError("nonfinite NASA grid")
    if not np.allclose(nodes[-1] - nodes[0], [0, -1, 0], rtol=0, atol=2e-13):
        raise ValueError("unexpected NASA spanwise periodic translation")

    cuts = [(shape[0] - 1)*part//3 for part in range(4)]
    axes = [(1, 2, 3), (2, -3, 1), (-1, 2, 3)]
    blocks = []
    for low, high, orientation in zip(cuts, cuts[1:], axes):
        original = nodes[low:high+1, :, :, :]
        local = original.transpose(*(abs(axis)-1 for axis in orientation), 3)
        for local_axis, axis in enumerate(orientation):
            if axis < 0:
                local = np.flip(local, axis=local_axis)
        blocks.append(local)

    destination.mkdir(parents=True, exist_ok=True)
    grid_path = destination / "nasa_bump_three_blocks.p3dfmt"
    topology = destination / "nasa_bump_three_blocks.topology"
    with grid_path.open("w") as grid, topology.open("w") as topo:
        print(len(blocks), file=grid)
        print(len(blocks), file=topo)
        for low, local, orientation in zip(cuts, blocks, axes):
            print(*local.shape[:3], file=grid)
            print(low, 0, 0, *orientation, file=topo)
        for local in blocks:
            np.savetxt(grid, local.transpose(3, 2, 1, 0).reshape(-1), fmt="%.17e")
    single_topology = destination / "nasa_bump_single_block.topology"
    single_topology.write_text("1\n0 0 0 1 2 3\n")
    return grid_path, topology, single_topology, shape


def report(stdout, prefix):
    lines = [line.removeprefix(prefix + " ") for line in stdout.splitlines()
             if line.startswith(prefix + " {")]
    if len(lines) != 1:
        raise AssertionError(f"missing unique {prefix} result")
    return json.loads(lines[0])


def verify_power_history(history, dt, constrained):
    """Check the published power split against the independent endpoint energies."""
    for old, new in zip(history, history[1:]):
        work = dt * math.fsum(new[key] for key in (
            "convective_power", "viscous_power", "pressure_power", "constraint_power"))
        change = new["energy"] - old["energy"]
        tolerance = 256 * np.finfo(float).eps * max(old["energy"], new["energy"])
        if abs(change - work) > tolerance:
            raise AssertionError(f"step {new['step']}: component work differs from energy change")
        if constrained and abs(change + dt * new["viscous_dissipation"]) > tolerance:
            raise AssertionError(f"step {new['step']}: viscous energy balance failed")
        if not constrained and (new["constraint_power"] != 0 or new["energy_multiplier"] != 0):
            raise AssertionError(f"step {new['step']}: unexpected energy constraint")


def audit(exe, source, work, launcher, pressure_recovery=None, compare_diagonal=False,
          unsteady=False, unsteady_steps=None, unsteady_dt=1e-4, rebuild_preconditioner=False,
          energy_constraint=True, viscosity=1e-9):
    multi, topology, single_topology, shape = partition(source, work)
    command = [*launcher, str(exe), f"single={source}", f"multi={multi}",
               f"topology={topology}", f"single_topology={single_topology}"]
    if pressure_recovery:
        command.append(f"pressure_recovery={pressure_recovery}")
    if compare_diagonal:
        command.append("compare_diagonal=1")
    steps = unsteady_steps if unsteady_steps is not None else (3 if unsteady else 0)
    history_path = work / "unsteady_history.jsonl"
    if steps:
        command.extend((f"unsteady_steps={steps}", f"unsteady_dt={unsteady_dt}",
                        f"unsteady_history={history_path}",
                        f"unsteady_viscosity={viscosity}",
                        f"unsteady_energy_constraint={int(energy_constraint)}",
                        f"unsteady_preconditioner_rebuild={int(rebuild_preconditioner)}"))
    run = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(run.stdout, end="")
    if run.returncode:
        raise SystemExit(run.returncode)
    data = report(run.stdout, "NASA")
    if data["nodes"] != list(shape) or data["blocks"] != 3:
        raise AssertionError(data)
    if pressure_recovery:
        recovery = report(run.stdout, "NASA_PRESSURE")
        if recovery["method"] != pressure_recovery:
            raise AssertionError("NASA report disagrees with the requested pressure recovery method")
        data["pressure_recovery"] = recovery
    if compare_diagonal:
        data["pressure_baseline"] = report(run.stdout, "NASA_PRESSURE_BASELINE")
    if steps:
        history = [json.loads(line) for line in history_path.read_text().splitlines()]
        summary = report(run.stdout, "NASA_UNSTEADY")
        if summary["steps"] != steps or [row["step"] for row in history] != list(range(steps+1)):
            raise AssertionError("NASA unsteady history does not cover every committed step")
        if not all(math.isfinite(value) for row in history for value in row.values()):
            raise AssertionError("NASA unsteady history contains nonfinite diagnostics")
        if (summary["initial_energy"] != history[0]["energy"] or
                summary["final_energy"] != history[-1]["energy"] or
                summary["min_energy"] != min(row["energy"] for row in history) or
                summary["max_energy"] != max(row["energy"] for row in history)):
            raise AssertionError("NASA unsteady energy summary differs from its history")
        if summary["energy_constraint"] != energy_constraint or summary["viscosity"] != viscosity:
            raise AssertionError("NASA unsteady energy controls differ from the request")
        verify_power_history(history, unsteady_dt, energy_constraint)
        summary["history_file"] = history_path.name
        data["unsteady"] = summary
    (work / "report.json").write_text(json.dumps(data) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--pressure-recovery", choices=("normal-ldlt", "boomer-amg", "geometric-mg", "diagonal"))
    parser.add_argument("--compare-diagonal", action="store_true")
    parser.add_argument("--unsteady", action="store_true", help="Run the default three-step audit")
    parser.add_argument("--unsteady-steps", type=int, help="Number of time steps in the unsteady audit")
    parser.add_argument("--unsteady-dt", type=float, default=1e-4)
    parser.add_argument("--unsteady-preconditioner-rebuild", action="store_true")
    parser.add_argument("--unsteady-energy-constraint", choices=("on", "off"), default="on",
                        help="Use the energy-constrained scheme or audit the original CN scheme")
    parser.add_argument("--unsteady-viscosity", type=float, default=1e-9)
    parser.add_argument("--launcher", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    if args.compare_diagonal and args.pressure_recovery not in ("normal-ldlt", "boomer-amg", "geometric-mg"):
        parser.error("--compare-diagonal requires an accelerated --pressure-recovery method")
    if (args.unsteady or args.unsteady_steps is not None) and not args.pressure_recovery:
        parser.error("the unsteady audit requires a --pressure-recovery method")
    if args.unsteady_steps is not None and args.unsteady_steps <= 0:
        parser.error("--unsteady-steps must be positive")
    if not math.isfinite(args.unsteady_dt) or args.unsteady_dt <= 0:
        parser.error("--unsteady-dt must be positive and finite")
    if not math.isfinite(args.unsteady_viscosity) or args.unsteady_viscosity < 0:
        parser.error("--unsteady-viscosity must be nonnegative and finite")
    audit(args.exe.resolve(), args.grid.resolve(), args.work.resolve(), args.launcher,
          args.pressure_recovery, args.compare_diagonal, args.unsteady, args.unsteady_steps,
          args.unsteady_dt, args.unsteady_preconditioner_rebuild,
          args.unsteady_energy_constraint == "on", args.unsteady_viscosity)
