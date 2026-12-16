#!/usr/bin/env python3
"""Restart warped and imported grids across independent decompositions."""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from general_flow_audit import read_fields


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def run(work, name, executable, launcher, ranks, overrides, rejection=None):
    path = work / name
    path.mkdir()
    command = ([launcher, "-n", str(ranks)] if launcher else []) + [
        str(executable), "avwis.n_cell=6 6 6", "avwis.dt=.01", "avwis.steps=8",
        "avwis.field_file=fields.csv", *overrides]
    (path / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    with (path / "run.log").open("w") as log:
        result = subprocess.run(command, cwd=path, stdout=log, stderr=subprocess.STDOUT, timeout=120)
    if rejection:
        require(result.returncode != 0 and rejection in (path / "run.log").read_text()
                and not (path / "fields.csv").exists(),
                f"{name}: expected rejection {rejection}, see {path / 'run.log'}")
        return None
    require(result.returncode == 0, f"{name}: runtime failed, see {path / 'run.log'}")
    report = json.loads((path / "general_flow.json").read_text())
    require(report["ranks"] == (ranks if launcher else 1), f"{name}: wrong ranks")
    require(report["box_count"] >= report["ranks"], f"{name}: incomplete rank coverage")
    return report, read_fields(path / "fields.csv", 6)


def check_restart(continuous, resumed, split):
    direct_report, direct_fields = continuous
    report, fields = resumed
    require(report["status"] == direct_report["status"] == "COMPLETED"
            and report["initial_step"] == split
            and report["grid_fingerprint"] == direct_report["grid_fingerprint"]
            and report["pressure_sample_ready"] and direct_report["pressure_sample_ready"]
            and report["pressure_sample_time"] == direct_report["pressure_sample_time"]
            and report["pressure_sample_bracket"] == direct_report["pressure_sample_bracket"],
            "restart lost time or pressure sample metadata")
    expected = direct_report["series"][split:]
    require(len(expected) == len(report["series"]) > 0, "restart did not finish the remaining steps")
    for original, restarted in zip(expected, report["series"]):
        require(all(restarted[key] == original[key] for key in ("step", "time", "pressure_time")),
                "restart changed the accepted time sequence")
    terminal_errors = {}
    for label, original in direct_fields.items():
        scale = np.linalg.norm(original)
        require(scale > 0, f"missing reference signal {label}")
        relative = float(np.linalg.norm(fields[label] - original) / scale)
        require(relative <= 1e-12, f"restart relative {label} error: {relative}")
        terminal_errors[label] = relative
    return terminal_errors


def write_xyz(path, stretch):
    with path.open("w") as stream:
        stream.write("7 7 7\n")
        for d in range(3):
            for n in range(7):
                t = n / 6
                triplet = [0., 0., 0.]
                triplet[d] = t + stretch * (d+1) * math.sin(2 * math.pi * t) / (2 * math.pi)
                stream.write(" ".join(f"{value:.17g}" for value in triplet) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--mpi-exec")
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--writer-exe", type=Path)
    parser.add_argument("--writer-mpi-exec")
    parser.add_argument("--writer-ranks", type=int, default=2)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="restart-", dir=args.work.resolve()))
    print(f"General-flow restart audit artifacts: {work}", flush=True)

    def reader(name, controls=(), rejection=None):
        return run(work, name, args.exe.resolve(), args.mpi_exec, args.ranks,
                   ["avwis.max_grid_size=4", *controls], rejection)

    def writer(name, controls=(), rejection=None):
        return run(work, name, (args.writer_exe or args.exe).resolve(),
                   args.writer_mpi_exec, args.writer_ranks,
                   ["avwis.max_grid_size=3", *controls], rejection)

    results = {}
    continuous = reader("continuous-default")
    path = work / "default-checkpoint"
    old_default, old_fields = writer("write-default", ["avwis.steps=4", f"avwis.checkpoint_file={path}"])
    no_steps, no_step_fields = reader("restart-without-advancing", [
        "avwis.steps=4", f"avwis.restart_file={path}"])
    require(no_steps["status"] == "COMPLETED" and no_steps["initial_step"] == 4
            and no_steps["series"] == [] and no_steps["pressure_sample_ready"]
            and no_steps["pressure_sample_time"] == old_default["pressure_sample_time"]
            and all(np.array_equal(no_step_fields[key], old_fields[key]) for key in old_fields),
            "restoring an accepted midpoint without advancing lost checkpoint diagnostics")
    resumed = reader("restart-default", [f"avwis.restart_file={path}"])
    require(old_default["pressure_sample_ready"]
            and old_default["pressure_sample_time"] != continuous[0]["pressure_sample_time"],
            "default pressure sample extension did not start with an earlier saved midpoint")
    results["extend_default_midpoint"] = check_restart(continuous, resumed, 4)

    energy_mode = ["avwis.energy_constraint=1"]
    energy_path = work / "energy-checkpoint"
    continuous = reader("continuous-energy", energy_mode)
    writer("write-energy", [*energy_mode, "avwis.stop_after=4", f"avwis.checkpoint_file={energy_path}"])
    resumed = reader("restart-energy", [*energy_mode, f"avwis.restart_file={energy_path}"])
    results["energy_split_4"] = check_restart(continuous, resumed, 4)
    reader("reject-energy-contract", [f"avwis.restart_file={energy_path}"], "contract mismatch")

    inviscid, _ = reader("continuous-inviscid", [*energy_mode, "avwis.viscosity=0"])
    for report, inviscid_run in ((continuous[0], False), (inviscid, True)):
        previous = report["initial"]["energy"]
        for row in report["series"]:
            dissipation = row["viscous_dissipation"]
            require(dissipation == 0 if inviscid_run else dissipation > 0,
                    "viscous dissipation does not match viscosity")
            energy = row["energy"]
            slop = 128 * np.finfo(float).eps * previous
            require(abs(energy - previous + report["dt"] * dissipation) <= slop,
                    "energy-constrained advance violates the discrete energy balance")
            previous = energy

    grid = work / "grid.xyz"
    write_xyz(grid, .05)
    external = [f"avwis.grid_file={grid}", "avwis.grid_format=xyz",
                "avwis.periodic=1 0 1", "avwis.velocity_boundary=periodic periodic no_slip no_slip periodic periodic",
                "avwis.pressure_sample_time=.04"]
    continuous = reader("continuous-external", external)
    for split in (4, 6):
        path = work / f"external-checkpoint-{split}"
        report, _ = writer(f"write-external-{split}", [
            *external, f"avwis.stop_after={split}", f"avwis.checkpoint_file={path}"])
        require(report["status"] == "CHECKPOINTED" and report["pressure_sample_ready"] == (split == 6),
                "checkpoint missed the requested pending or ready pressure sample")
        resumed = reader(f"restart-external-{split}", [*external, f"avwis.restart_file={path}"])
        results[f"external_split_{split}"] = check_restart(continuous, resumed, split)
    assert path.is_dir()
    retained_image = (path / "Manifest").read_bytes()
    writer("no-overwrite", [*external, "avwis.stop_after=6", f"avwis.checkpoint_file={path}"],
           "destination already exists")
    require((path / "Manifest").read_bytes() == retained_image, "existing checkpoint changed")
    require(not list(work.glob("*.staging-*")), "staging checkpoint leaked into the output workspace")

    corrupted = work / "corrupted-checkpoint"
    shutil.copytree(path, corrupted)
    payload = next(corrupted.glob("Fx_D_*"))
    with payload.open("r+b") as stream:
        stream.seek(32)
        octet = stream.read(1)
        require(len(octet) == 1, "payload too short for corruption test")
        stream.seek(32)
        stream.write(bytes([octet[0] ^ 1]))
    reader("reject-corrupt", [*external, f"avwis.restart_file={corrupted}"], "integrity mismatch")
    reader("reject-dt", [*external, "avwis.dt=.012", f"avwis.restart_file={path}"], "contract mismatch")
    reader("reject-boundary", [*external, "avwis.periodic=1 1 1", f"avwis.restart_file={path}"],
           "grid boundary mismatch")
    alternate = work / "altered.xyz"
    write_xyz(alternate, .055)
    reader("reject-grid", [*external, f"avwis.grid_file={alternate}", f"avwis.restart_file={path}"],
           "contract mismatch")
    (work / "audit.json").write_text(json.dumps({"status": "PASS", "relative_l2": results},
                                              indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
