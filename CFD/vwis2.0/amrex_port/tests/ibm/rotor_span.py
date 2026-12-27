"""Compare surface and surviving-face shaft work over saved rotor windows."""

import argparse
import json
import math
import shlex
from pathlib import Path

import numpy as np

from rotor_budget import BLADE_LOWER, BLADE_UPPER, PREFIX, check_tags, close, read_state, require
from rotor_face_split import CONSTRAINT, PARTS, normal_fields, split
from rotor_surface_split import (
    DEFAULT_OFFSET, MOMENTS, SPAN_COUNT, SPAN_EDGES, components, configuration,
    header, integrate, load_row, mesh, step_range, step_angle_parameters, step_angle_pose,
)


def describe(area, linear, quadratic, linear_work, quadratic_work, counts, impulse, face_work):
    def face_terms(values):
        return {**components(values, PARTS), "total": math.fsum(values)}

    def surface(moments, work):
        return dict(moments=components(moments), work=components(work, ("pressure", "viscous", "total")))

    def entry(*values):
        a, l, q, lw, qw, n, j, w = values
        return dict(wetted_area=float(a), surface_linear=surface(l, lw), surface_quadratic=surface(q, qw),
                    surviving_faces=int(n), face_fluid_angular_impulse=face_terms(j),
                    face_rotor_work=face_terms(w))

    arrays = (area, linear, quadratic, linear_work, quadratic_work, counts, impulse, face_work)
    blades = []
    for blade in range(3):
        values = [array[blade] for array in arrays]
        spans = [dict(span=span, **entry(*(value[span] for value in values)))
                 for span in range(SPAN_COUNT)]
        blades.append(dict(blade=blade, spans=spans, **entry(*(v.sum(axis=0) for v in values))))
    return dict(blades=blades, total=entry(*(a.sum(axis=(0, 1)) for a in arrays)))


def analyze(work, ranges, *, persistent=False):
    reference, mesh_signature = mesh(work / "rotor.ucd")
    anchor = header(work, ranges[0][0]-1)
    grid, lower, spacing, dt, viscosity, saved_persistent, offset = configuration(
        anchor, mesh_signature, allow_step_angle=True)
    require(grid[0] in (36, 54, 72), "expected a 36, 54 or 72 cell axial grid")
    parameters = step_angle_parameters(shlex.split(anchor[6])[0].split(), allow_step_angle=True)
    require(saved_persistent == persistent, "requested increment mode differs from checkpoint")
    close(offset, DEFAULT_OFFSET, "checkpoint load offset")
    close(float(anchor[5].split()[0]), 1., "checkpoint inlet speed")
    close(viscosity, .01, "checkpoint predictor viscosity")
    h = float(spacing[0])
    for delta in spacing:
        close(float(delta), h, "checkpoint grid spacing")
    xyz = np.meshgrid(*(lo + delta*(np.arange(n)+.5) for lo, delta, n in
                        zip(lower[::-1], spacing[::-1], grid[::-1])), indexing="ij")
    position = np.stack(xyz[::-1], axis=-1)

    def load(step):
        row = load_row(work, step, anchor[:7], dt, allow_step_angle=True)
        require(row[PREFIX + "recorded"] == (step > 0), f"step {step}: wrong reaction record flag")
        if step == 0:
            close(row[CONSTRAINT], 0., "startup surviving-face impulse")
        state = read_state(work, step, grid)
        check_tags(state[0], position, row["rotor_angle"])
        return row, state, normal_fields(state, h)

    _, chord, thickness = BLADE_UPPER-BLADE_LOWER
    expected_area = 2.*(chord+thickness)*np.diff(SPAN_EDGES)
    expected_area[[0, -1]] += chord*thickness

    errors = {}
    windows = []
    for first, last in ranges:
        previous, old, q0 = load(first-1)
        steps = []
        shape = (3, SPAN_COUNT)
        totals = [np.zeros(shape), *(np.zeros((*shape, 3)) for _ in range(4)),
                  np.zeros(shape, dtype=int), *(np.zeros((*shape, len(PARTS))) for _ in range(2))]
        for step in range(first, last+1):
            row, state, q1 = load(step)
            angle, omega = row["rotor_angle"], row["rotor_omega"]
            wall_omega = row.get("rotor_wall_omega", omega)
            travel = angle-previous["rotor_angle"]
            if parameters is None:
                expected_travel = .5*dt*(omega+previous["rotor_omega"])
            else:
                # Preserve the rounding of the two independently accepted poses.
                expected_travel = step_angle_pose(parameters, step, dt)[0] - step_angle_pose(parameters, step-1, dt)[0]
            close(travel, expected_travel, f"step {step}: shaft travel")

            args = (reference, state, angle, wall_omega, lower, spacing, viscosity, offset)
            area, linear, _ = integrate(*args, by_span=True)
            _, quadratic, _ = integrate(*args, by_span=True, quadratic=True)
            counts, impulse, normal_error = split(old, state, q0, q1, row, position, h, dt,
                                                  persistent, by_span=True, wall_omega=wall_omega)
            linear_work = linear*travel
            quadratic_work = quadratic*travel
            face_work = -impulse*(travel/dt)
            torque = linear.sum(axis=(0, 1))

            def check(key, actual, expected):
                close(float(actual), float(expected), f"step {step}: {key}")
                errors[key] = max(errors.get(key, 0.), abs(float(actual)-float(expected)))

            for key, moment, work_sum in zip(MOMENTS, torque, linear_work.sum(axis=(0, 1))):
                check(key, moment, row[key])
                check(key + "_work", work_sum, travel*row[key])
            check("wetted_area", area.sum(), row["wetted_area"])
            check("span_area", np.max(np.abs(area-expected_area)), 0.)
            check("aero_power", torque[2]*omega, row["aero_power"])
            check(CONSTRAINT, math.fsum(impulse.flat), row[CONSTRAINT])
            check("face_rotor_work", math.fsum(face_work.flat), -row[CONSTRAINT]*travel/dt)
            check("provisional_normal", normal_error, 0.)
            check("quadratic_pressure_recovery", np.max(np.abs(quadratic[..., 0]-linear[..., 0])), 0.)

            values = (area, linear, quadratic, linear_work, quadratic_work, counts, impulse, face_work)
            steps.append(dict(step=step, time=row["time"], angle=angle, angle_change=travel,
                              rotor_omega=omega, rotor_wall_omega=wall_omega,
                              **describe(*values)))
            for total, value in zip(totals, values):
                total += value
            previous, old, q0 = row, state, q1
        for total in totals[:3]:
            total /= last-first+1
        windows.append(dict(first=first, last=last, steps=steps, **describe(*totals)))

    return dict(status="PASS", grid=grid, dt=dt, viscosity=viscosity, persistent=persistent,
                load_offset=offset, span_edges=SPAN_EDGES.tolist(),
                rotor_kinematics="analytic" if parameters is None else parameters[2],
                rotor_step_offset=0 if parameters is None else parameters[1],
                span_assignment="Local radial projection. Interior cuts start the next bin; "
                                "out-of-range projections clip to the end bins. Surface root and tip "
                                "cap quadrature contributes to the first and last bins.",
                face_assignment="Positive y and z MAC face centers, half a cell above the owning center, "
                                "with two fluid cells surviving the step and at least one adjacent forcing "
                                "cell in either state. Nearest rectangular surface at the accepted pose "
                                "owns the face, with ties assigned in blade_frames order.",
                surface_work_rule="Accepted pressure or viscous moment times accepted angular travel. "
                                  "Quadratic shear uses the same accepted velocity and pressure fields.",
                face_work_rule="Negative fluid angular impulse times accepted angular travel divided by dt. "
                               "This normal constraint contribution is one part of the reaction torque.",
                window_rule="Arithmetic means for surface moments and area; sums for work, impulse and face counts.",
                max_abs_error=errors, windows=windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="directory with rotor.ucd and saved step archives")
    parser.add_argument("--range", type=step_range, action="append", required=True,
                        help="inclusive FIRST:LAST; repeat to report multiple windows")
    parser.add_argument("--persistent", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(analyze(args.work, args.range, persistent=args.persistent), indent=2, allow_nan=False))
    except (AssertionError, OSError, ValueError, KeyError) as error:
        print(json.dumps(dict(status="FAIL", error=str(error))))
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
