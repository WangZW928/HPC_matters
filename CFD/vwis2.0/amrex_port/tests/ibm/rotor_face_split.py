"""Resolve the surviving-face angular impulse and shaft work by rotor blade."""

import argparse
import csv
import json
import math
import shlex
from pathlib import Path

import numpy as np

from rotor_budget import (BLADE_LOWER, BLADE_UPPER, PREFIX, blade_frames, check_tags, close,
                          face_side, mirror_traces, nearest_blade, neighbor, read_state,
                          require, rigid_velocity)
from rotor_recovery import recovered_velocity
from rotor_surface_split import SPAN_COUNT, span_indices, step_angle_parameters


PARTS = ("mirror_increment", "start_trace_correction")
CONSTRAINT = PREFIX + "constraint_persistent"


def load_step(work, step, grid, position, dt, persistent):
    label = f"step-{step:04d}"
    with (work / f"{label}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 1, f"{label}: expected one accepted CSV row")
    require(CONSTRAINT in rows[0], f"{label}: missing {CONSTRAINT}")
    row = {key: float(value) for key, value in rows[0].items()}
    require(all(map(math.isfinite, row.values())), f"{label}: nonfinite history")
    require(row["step"] == step and row[PREFIX + "recorded"] == (step > 0), f"{label}: wrong accepted step")
    close(row["time"], step * dt, f"{label}: accepted time")

    header = (work / f"{label}.chk" / "Header").read_text().splitlines()
    step_angle_parameters(shlex.split(header[6])[0].split(), allow_step_angle=False)
    require("rotor_wall_omega" not in row, f"{label}: unsupported wall angular rate column")
    options = header[5].split()
    require(options[4:6] == ["0", str(int(persistent))], f"{label}: increment mode mismatch")
    close(float(options[0]), 1., f"{label}: inlet speed")
    close(float(options[1]), .01, f"{label}: viscosity")
    motion = list(map(float, header[-2].split()))
    require(len(motion) == 13 and motion[6:11] == [0, 0, 0, 1, 0], f"{label}: expected rotation about the x-axis")
    close(motion[11], row["rotor_angle"], f"{label}: accepted angle")
    close(motion[12], row["rotor_omega"], f"{label}: accepted speed")
    state = read_state(work, step, grid)
    check_tags(state[0], position, row["rotor_angle"])
    return row, state


def normal_fields(state, h):
    tags, faces, _, velocity = state
    normal = [q / h**2 for q in faces]
    fluid = tags != 3
    for d, q in enumerate(normal):
        centered = .5 * (face_side(q, 2-d, 1) + face_side(q, 2-d, -1))
        error = float(np.max(np.abs(centered[fluid] - velocity[..., d][fluid])))
        close(error, 0., "checkpoint cell velocity and reconstructed normals")
    return normal


def raw_transverse_step(start, old_tags, tags, old_normal, position, omega, h, dt):
    """Compute the unforced transverse predictor increment on the rotor audit grid."""
    fluid = tags != 3
    old_fluid = old_tags != 3
    delta = np.zeros_like(start[..., 1:])
    for d, q in enumerate(old_normal):
        axis = 2 - d
        for side in (-1, 1):
            other = neighbor(start, axis, side, reflect=True)
            other_fluid = neighbor(fluid, axis, side)
            opened = fluid & other_fluid & ~(old_fluid & neighbor(old_fluid, axis, side))
            wall = fluid & ~other_fluid
            speed = np.where(opened, .5 * (start[..., d] + other[..., d]), face_side(q, axis, side))
            upwind = np.where((side * speed >= 0)[..., None], start[..., 1:], other[..., 1:])
            advective = speed[..., None] * upwind
            if d == 0 and side == -1:
                advective[..., 0, :] = 0.  # Prescribed inflow carries only x momentum.
            face = position[wall].copy()
            face[:, d] += side * h / 2
            trace = rigid_velocity(face, omega)
            advective[wall] = trace[:, d, None] * trace[:, 1:]
            delta += (dt / h) * (.01 / h * (other[..., 1:] - start[..., 1:]) - side * advective)
    return delta


def nearest_blades(faces, angle):
    distances = []
    for basis in blade_frames(angle):
        local = faces @ basis.T
        offset = local - np.clip(local, BLADE_LOWER, BLADE_UPPER)
        outside2 = np.sum(offset**2, axis=-1)
        inside = np.min(np.minimum(local - BLADE_LOWER, BLADE_UPPER - local), axis=-1)
        distances.append(outside2 + np.maximum(inside, 0.)**2)
    return np.argmin(distances, axis=0)


def split(old, new, q0, q1, row, position, h, dt, persistent, *, by_span=False, wall_omega=None):
    old_tags, _, _, old_velocity = old
    tags, _, pressure, _ = new
    angle = row["rotor_angle"]
    omega = row["rotor_omega"] if wall_omega is None else wall_omega
    wall_pose = dict(row, rotor_omega=omega)
    fluid, old_fluid = tags != 3, old_tags != 3
    start = np.where(fluid[..., None], old_velocity, rigid_velocity(position, omega))
    eligible = (tags == 0) & old_fluid
    for k, j, i in np.argwhere(fluid & ~old_fluid):
        center = position[k, j, i]
        hit = nearest_blade(center, angle)
        start[k, j, i] = recovered_velocity(i, j, k, center-hit, h, rigid_velocity(hit, omega),
                                            eligible, old_velocity)
    delta = raw_transverse_step(start, old_tags, tags, q0, position, omega, h, dt)
    predicted = start.copy()
    predicted[..., 1:] += delta
    before, after = mirror_traces(tags, position, wall_pose, h, start, predicted)

    groups = 3*SPAN_COUNT if by_span else 3
    counts = np.zeros(groups, dtype=int)
    impulse = np.zeros((groups, len(PARTS)))
    max_error = 0.
    persistent_fluid = fluid & old_fluid
    for d in (1, 2):
        axis = 2 - d

        def mean(values):
            return .5 * (values + neighbor(values, axis, 1))

        pair = persistent_fluid & neighbor(persistent_fluid, axis, 1)
        if d == 1:
            pair[:, -1, :] = False  # The upper y boundary has no second cell.
        current_forcing = (tags == 1) | (neighbor(tags, axis, 1) == 1)
        old_forcing = (old_tags == 1) | (neighbor(old_tags, axis, 1) == 1)
        forcing_region = current_forcing | old_forcing
        old_face = face_side(q0[d], axis, 1)
        raw_increment = mean(delta[..., d-1])
        start_trace = mean(before[..., d])
        end_trace = mean(after[..., d])

        # The default forcing layer replaces the carried normal by the full
        # end trace. The persistent mode carries the frozen image increment.
        if persistent:
            mirror_increment = end_trace - start_trace - raw_increment
            trace_correction = np.where(current_forcing, -math.expm1(-dt / h) * (start_trace - old_face), 0.)
        else:
            mirror_increment = np.where(forcing_region, end_trace - start_trace - raw_increment, 0.)
            trace_correction = np.where(forcing_region, start_trace - old_face, 0.)

        # Undo the normal pressure correction independently of the modeled
        # predictor. The arms of the two incident half-cells are identical.
        measured = face_side(q1[d], axis, 1) + (dt / h) * (neighbor(pressure, axis, 1) - pressure)
        modeled = old_face + raw_increment + mirror_increment + trace_correction
        error = float(np.max(np.abs(measured[pair] - modeled[pair]), initial=0.))
        close(error, 0., f"step {row['step']:g} {'xyz'[d]} surviving face normal")
        max_error = max(max_error, error)

        active = pair & forcing_region
        face = position[active].copy()
        face[:, d] += h / 2
        blade = nearest_blades(face, angle)
        arm = face[:, 1] if d == 2 else -face[:, 2]
        group = blade
        if by_span:
            radial_axes = np.array([frame[0] for frame in blade_frames(angle)])
            radial = np.sum(face*radial_axes[blade], axis=-1)
            group = blade*SPAN_COUNT + span_indices(radial)
        counts += np.bincount(group, minlength=groups)
        for index, term in enumerate((mirror_increment, trace_correction)):
            impulse[:, index] += np.bincount(group, h**3 * arm * term[active], minlength=groups)
    if by_span:
        return counts.reshape(3, SPAN_COUNT), impulse.reshape(3, SPAN_COUNT, len(PARTS)), max_error
    return counts, impulse, max_error


def results(counts, impulses, work):
    def terms(values):
        return {**dict(zip(PARTS, map(float, values))), "total": math.fsum(values)}

    def entry(count, impulse, shaft_work):
        return dict(faces=int(count), fluid_angular_impulse=terms(impulse), rotor_work=terms(shaft_work))

    return dict(blades=[dict(blade=b, **entry(counts[b], impulses[b], work[b])) for b in range(3)],
                total=entry(counts.sum(), impulses.sum(axis=0), work.sum(axis=0)))


def analyze(work):
    setup = json.loads((work / "summary.json").read_text())
    require(setup["status"] == "PASS", "the checkpoint budget audit must have passed")
    grid = tuple(setup["grid"])
    nx, ny, nz = grid
    factor = nx // 36
    require(factor > 0 and grid == (36*factor, 32*factor, 32*factor), "unsupported rotor audit grid")
    h, dt = .1 / factor, setup["dt"]
    require(math.isfinite(dt) and dt > 0 and setup["steps"] > 0, "expected a positive timestep and accepted steps")
    persistent = setup["persistent"]
    z, y, x = np.meshgrid(*(low + h * (np.arange(n) + .5)
                            for low, n in ((-1.6, nz), (-1.6, ny), (-1.4, nx))), indexing="ij")
    position = np.stack((x, y, z), axis=-1)

    previous, old = load_step(work, 0, grid, position, dt, persistent)
    close(previous[CONSTRAINT], 0., "startup surviving-face impulse")
    q0 = normal_fields(old, h)
    count_total = np.zeros(3, dtype=int)
    impulse_total = np.zeros((3, len(PARTS)))
    work_total = np.zeros_like(impulse_total)
    steps, max_normal_error, max_impulse_error = [], 0., 0.
    for step in range(1, setup["steps"] + 1):
        row, new = load_step(work, step, grid, position, dt, persistent)
        q1 = normal_fields(new, h)
        counts, impulse, normal_error = split(old, new, q0, q1, row, position, h, dt, persistent)
        angle_change = row["rotor_angle"] - previous["rotor_angle"]
        close(angle_change, .5 * dt * (previous["rotor_omega"] + row["rotor_omega"]), f"step {step} shaft travel")
        shaft_work = -impulse * (angle_change / dt)
        reported = row[CONSTRAINT]
        error = abs(math.fsum(impulse.flat) - reported)
        close(error, 0., f"step {step} sum of blade impulses versus CSV")
        close(math.fsum(shaft_work.flat), -reported * angle_change / dt, f"step {step} rotor work versus CSV")
        max_normal_error = max(max_normal_error, normal_error)
        max_impulse_error = max(max_impulse_error, error)
        steps.append(dict(step=step, angle=row["rotor_angle"], angle_change=angle_change,
                          csv_fluid_angular_impulse=reported, **results(counts, impulse, shaft_work)))
        count_total += counts
        impulse_total += impulse
        work_total += shaft_work
        previous, old, q0 = row, new, q1

    return dict(grid=grid, dt=dt, persistent=persistent, feedback=setup.get("feedback", False),
                face_assignment="nearest rectangular blade surface at the current pose, in blade_frames order",
                max_provisional_normal_error=max_normal_error, max_csv_impulse_error=max_impulse_error,
                steps=steps, **results(count_total, impulse_total, work_total))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="existing rotor_budget.py --work directory")
    print(json.dumps(analyze(parser.parse_args().work), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
