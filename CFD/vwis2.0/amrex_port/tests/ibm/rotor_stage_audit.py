"""Audit rotor shear columns against reconstructed velocities from saved windows."""

import argparse
import csv
import json
import math
from pathlib import Path
import shlex

import numpy as np

from rotor_budget import check_tags, close, integrate_budget, read_state, require
from rotor_surface_split import configuration, header, integrate, load_row, mesh, step_range

STAGES = ("predicted", "mirrored", "provisional", "projected")
FORMAL = "viscous_moment_x"


def read_history(path):
    keys = ("step", "time", "rotor_angle", "rotor_omega", FORMAL,
            *("rotor_shear_" + stage for stage in STAGES))
    rows = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        require(set(keys).issubset(reader.fieldnames or ()), "history lacks required stage columns")
        for entry in reader:
            row = {key: float(entry[key]) for key in keys}
            require(all(map(math.isfinite, row.values())), "nonfinite stage history")
            step = int(row["step"])
            require(row["step"] == step and step >= 0 and step not in rows,
                    f"invalid or duplicated history step {row['step']:g}")
            rows[step] = row
    return rows


def analyze(work, history, ranges, *, persistent, quadratic):
    reference, mesh_signature = mesh(work / "rotor.ucd")
    anchor = header(work, ranges[0][0]-1)
    old_quadratic = shlex.split(anchor[6])[0].split()[3] == "1"
    grid, lower, spacing, dt, viscosity, old_persistent, offset = configuration(
        anchor, mesh_signature, quadratic=old_quadratic)
    require(old_persistent == persistent, "requested increment mode differs from the checkpoint")
    close(float(anchor[5].split()[0]), 1., "checkpoint inlet speed")
    close(viscosity, .01, "checkpoint predictor viscosity")
    h = float(spacing[0])
    for delta in spacing[1:]:
        close(float(delta), h, "checkpoint isotropic spacing")

    z, y, x = np.meshgrid(*(lo + delta*(np.arange(n)+.5) for lo, delta, n in
                             zip(lower[::-1], spacing[::-1], grid[::-1])), indexing="ij")
    position = np.stack((x, y, z), axis=-1)
    rows = read_history(history)
    requested = {step for first, last in ranges for step in range(first, last+1)}
    missing = requested.difference(rows)
    require(not missing, f"history lacks requested steps {sorted(missing)}")
    errors = dict.fromkeys((*STAGES, FORMAL, "checkpoint_" + FORMAL), 0.)
    windows = []
    for first, last in ranges:
        previous = load_row(work, first-1, anchor[:7], dt)
        old = read_state(work, first-1, grid)
        check_tags(old[0], position, previous["rotor_angle"])
        steps = []
        for step in range(first, last+1):
            row = load_row(work, step, anchor[:7], dt)
            recorded = rows[step]
            angle, omega = row["rotor_angle"], row["rotor_omega"]
            close(omega, previous["rotor_omega"], f"step {step}: prescribed speed")
            close(angle-previous["rotor_angle"], omega*dt, f"step {step}: shaft travel")
            for key in ("time", "rotor_angle", "rotor_omega"):
                close(row[key], recorded[key], f"step {step}: {key}")
            state = read_state(work, step, grid)
            tags, faces, pressure, _ = state
            check_tags(tags, position, angle)
            zero_pressure = np.zeros_like(pressure)
            modeled = {}

            def compare_torque(key, torque, expected):
                close(torque, expected, f"step {step}: {key}")
                errors[key] = max(errors[key], abs(torque-expected))
                modeled[key] = torque

            def sample(velocity, sample_pressure, scheme):
                _, moments, _ = integrate(
                    reference, (tags, faces, sample_pressure, velocity), angle, omega,
                    lower, spacing, viscosity, offset, quadratic=scheme)
                return float(moments[:, 1].sum())

            def observe(*velocities):
                for name, velocity in zip(STAGES, velocities):
                    sample_pressure = pressure if name == "projected" else zero_pressure
                    torque = sample(velocity, sample_pressure, quadratic)
                    compare_torque(name, torque, recorded["rotor_shear_" + name])
                compare_torque(FORMAL, modeled["projected"], recorded[FORMAL])
                checkpoint_torque = (modeled["projected"] if old_quadratic == quadratic
                                     else sample(velocities[-1], pressure, old_quadratic))
                compare_torque("checkpoint_" + FORMAL, checkpoint_torque, row[FORMAL])

            integrate_budget(old, state, previous, row, position, h, dt,
                             persistent=persistent, stage_observer=observe)
            steps.append(dict(step=step, modeled=modeled, reported={
                stage: recorded["rotor_shear_" + stage] for stage in STAGES}))
            previous, old = row, state
        windows.append(dict(first=first, last=last, steps=steps))
    return dict(status="PASS", grid=grid, dt=dt, viscosity=viscosity, persistent=persistent,
                load_offset=offset, shear_scheme="quadratic" if quadratic else "linear_fit",
                max_csv_error=errors, windows=windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="directory with rotor.ucd and saved windows")
    parser.add_argument("--history", type=Path, required=True, help="new run CSV with rotor_shear columns")
    parser.add_argument("--range", type=step_range, action="append", required=True,
                        help="inclusive FIRST:LAST, repeatable")
    parser.add_argument("--persistent", action="store_true")
    parser.add_argument("--quadratic", action="store_true")
    args = parser.parse_args()
    try:
        report = analyze(args.work, args.history, args.range,
                         persistent=args.persistent, quadratic=args.quadratic)
    except (AssertionError, OSError, ValueError, KeyError) as error:
        print(json.dumps(dict(status="FAIL", error=str(error))))
        raise SystemExit(1) from error
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
