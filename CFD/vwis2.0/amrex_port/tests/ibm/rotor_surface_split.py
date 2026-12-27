"""Rebuild three-blade surface moments and work for the rectangular blades from make_rotor.py."""

import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path
import shlex
import sys

import numpy as np

from rotor_budget import (BLADE_LOWER, BLADE_UPPER, blade_frames, check_tags, close, read_state,
                          require, rigid_velocity)


SPAN_EDGES = np.linspace(BLADE_LOWER[0], BLADE_UPPER[0], 6)
SPAN_COUNT = len(SPAN_EDGES) - 1


def span_indices(radial):
    return np.clip(np.searchsorted(SPAN_EDGES, radial, side="right") - 1, 0, SPAN_COUNT - 1)


MOMENTS = ("pressure_moment_x", "viscous_moment_x", "torque_x")
FACES_PER_BLADE = 44
NODES_PER_BLADE = 24
DEFAULT_OFFSET = 1.5
OFFSET_MARKER = "load-offset-v1"
STEP_ANGLES = {"vwis-prescribed-v1": "vwis", "indexed-prescribed-v1": "indexed"}


def step_angle_parameters(signature, *, allow_step_angle):
    markers = [word for word in signature[17:] if word.startswith(("vwis-", "indexed-", "prescribed-axis-"))]
    if not markers:
        return None
    require(allow_step_angle and len(markers) == 1 and markers[0] in STEP_ANGLES,
            "unsupported rotor kinematics or shaft axis for this audit")
    marker = signature.index(markers[0])
    require(marker+1 < len(signature), "missing logical step offset")
    offset = int(signature[marker+1])
    omega = float(signature[7])
    require(0 <= offset <= 2**31-1 and math.isfinite(omega) and
            float(signature[6]) == 0. and float(signature[8]) == 0.,
            "expected a prescribed-speed rotor with zero initial angle")
    return omega, offset, STEP_ANGLES[markers[0]]


def step_angle_pose(parameters, step, dt):
    omega, offset, mode = parameters
    index = float(step) + float(offset)
    increment = omega*dt
    angle = increment*index
    if abs(increment) < sys.float_info.min:
        angle = omega*(dt*index) if dt < 1. else (omega*index)*dt
    wall_omega = omega if mode == "indexed" or abs(increment) < 1.e-8 else math.sin(increment)/dt
    return angle, wall_omega


def mesh(path):
    records = [line.split('#', 1)[0].split() for line in path.read_text().splitlines()]
    counts, *records = [record for record in records if record]
    nodes, faces = 3*NODES_PER_BLADE, 3*FACES_PER_BLADE
    require(list(map(int, counts)) == [nodes, faces, 0, 0, 0] and len(records) == nodes+faces,
            "expected the three closed blades from make_rotor.py")
    require(all(len(row) == 4 and int(row[0]) == i for i, row in enumerate(records[:nodes], 1)),
            "unexpected UCD node records")
    require(all(len(row) == 6 and int(row[0]) == i and row[2] == "tri"
                for i, row in enumerate(records[nodes:], 1)), "unexpected UCD face records")
    # Normalize signed zeros before matching the checkpoint's reference mesh.
    points = np.array([list(map(float, row[1:])) for row in records[:nodes]]) + 0.
    triangles = np.array([list(map(int, row[3:])) for row in records[nodes:]]) - 1
    for blade, frame in enumerate(blade_frames(0.)):
        first = blade*NODES_PER_BLADE
        blade_points = points[first:first+NODES_PER_BLADE]
        local = blade_points @ frame.T
        require(np.allclose(local.min(axis=0), BLADE_LOWER, atol=2.e-14, rtol=0.) and
                np.allclose(local.max(axis=0), BLADE_UPPER, atol=2.e-14, rtol=0.),
                f"blade {blade}: unexpected rectangle")
        start = blade*FACES_PER_BLADE
        indices = triangles[start:start+FACES_PER_BLADE]
        require(np.all((indices >= first) & (indices < first+NODES_PER_BLADE)),
                f"blade {blade}: triangles must belong to one blade")
        local_vertices = local[indices-first]
        on_lower = np.all(np.isclose(local_vertices, BLADE_LOWER, atol=2.e-14, rtol=0.), axis=1)
        on_upper = np.all(np.isclose(local_vertices, BLADE_UPPER, atol=2.e-14, rtol=0.), axis=1)
        on_face = on_lower | on_upper
        require(np.all(np.any(on_face, axis=1)), f"blade {blade}: triangles must lie on rectangular faces")
        vertices = points[indices]
        cross = np.cross(vertices[:, 1]-vertices[:, 0], vertices[:, 2]-vertices[:, 0])
        outward = np.sum(cross*(vertices.mean(axis=1)-blade_points.mean(axis=0)), axis=-1)
        require(np.all(np.isfinite(outward) & (outward != 0)), f"blade {blade}: degenerate triangles")
        indices[outward < 0] = indices[outward < 0][:, [0, 2, 1]]

    # The singleton checkpoint fingerprints the outward-oriented reference mesh.
    checksum = 14695981039346656037
    data = points.astype('<f8').tobytes() + triangles.astype('<i4').tobytes()
    for byte in data:
        checksum = ((checksum ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return points[triangles].reshape(3, FACES_PER_BLADE, 3, 3), [nodes, faces, checksum]


def header(work, step):
    return (work / f"step-{step:04d}.chk" / "Header").read_text().splitlines()


def configuration(lines, mesh_signature, *, quadratic=False, allow_step_angle=False):
    require(len(lines) == 9 and lines[0].startswith("avwis-ibm-checkpoint-v1 ") and
            shlex.split(lines[0])[-2:] == ["3", "8"], "expected a singleton 3-D binary64 IBM checkpoint")
    require(list(map(int, lines[1].split())) == mesh_signature, "rotor.ucd differs from checkpoint mesh")
    domain = [line.split() for line in lines[2:5]]
    require([int(axis[0]) for axis in domain] == [0, 0, 0] and
            [int(axis[4]) for axis in domain] == [0, 0, 1], "unsupported grid origin or periodicity")
    grid = tuple(int(axis[1])+1 for axis in domain)
    nx, ny, nz = grid
    require(nx > 0 and ny > 0 and 8*nx == 9*ny and ny == nz, "expected the rotor audit grid")
    lower, upper = (np.array([float(axis[i]) for axis in domain]) for i in (2, 3))
    require(np.array_equal(lower, [-1.4, -1.6, -1.6]) and np.array_equal(upper, [2.2, 1.6, 1.6]),
            "unexpected rotor domain bounds")
    options = lines[5].split()
    require(len(options) == 6 and options[4] == '0' and options[5] in ('0', '1'),
            "expected standard Cartesian flow with optional persistent increments")
    viscosity = float(options[1])
    signature = shlex.split(lines[6])[0].split()
    require(len(signature) >= 17 and signature[0] == "ibm-flow-v1" and
            signature[3] == str(int(quadratic)) and signature[5] == '1' and list(map(float, signature[11:17])) == [0.]*6 and
            "legacy-faces-v1" not in signature and "fsi" not in signature,
            "expected triangular loads with the requested shear scheme on the fixed-center x-axis rotor")
    step_angle_parameters(signature, allow_step_angle=allow_step_angle)
    dt = float(signature[1])
    require(math.isfinite(dt) and dt > 0 and math.isfinite(viscosity) and viscosity >= 0,
            "invalid timestep or viscosity")
    offset = DEFAULT_OFFSET
    if OFFSET_MARKER in signature:
        require(signature.count(OFFSET_MARKER) == 1 and signature[-2] == OFFSET_MARKER,
                "expected the load offset at the end of the checkpoint signature")
        offset = float(signature[-1])
        require(1. <= offset <= 2. and offset != DEFAULT_OFFSET, "invalid checkpoint load offset")
    return grid, lower, (upper-lower)/grid, dt, viscosity, options[5] == '1', offset


def load_row(work, step, contract, dt, *, allow_step_angle=False):
    label = f"step-{step:04d}"
    lines = header(work, step)
    require(len(lines) == 9 and lines[:7] == contract, f"{label}: checkpoint configuration changed")
    history = shlex.split(lines[8])
    require(len(history) == 1 and history[0].split()[1:2] == [str(step)],
            f"{label}: checkpoint step differs from requested step")
    motion = list(map(float, lines[7].split()))
    require(len(motion) == 13 and motion[:11] == [0.]*9+[1., 0.], f"{label}: invalid accepted rotor pose")
    with (work / f"{label}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 1, f"{label}: expected one accepted CSV row")
    row = {key: float(value) for key, value in rows[0].items()}
    require(row["step"] == step and all(map(math.isfinite, row.values())), f"{label}: invalid accepted history")
    close(row["time"], step*dt, f"{label}: accepted time")
    close(row["rotor_angle"], motion[11], f"{label}: checkpoint angle")
    parameters = step_angle_parameters(shlex.split(lines[6])[0].split(), allow_step_angle=allow_step_angle)
    require(("rotor_wall_omega" in row) == (parameters is not None),
            f"{label}: wall angular rate column disagrees with the kinematics signature")
    if parameters is None:
        close(row["rotor_omega"], motion[12], f"{label}: checkpoint speed")
    else:
        expected_angle, expected_wall_omega = step_angle_pose(parameters, step, dt)
        close(row["rotor_angle"], expected_angle, f"{label}: logical-step angle")
        close(row["rotor_omega"], parameters[0], f"{label}: prescribed shaft speed")
        close(row["rotor_wall_omega"], expected_wall_omega, f"{label}: wall angular rate")
        close(row["rotor_wall_omega"], motion[12], f"{label}: checkpoint wall angular rate")
    return row


def trilinear(samples, tags, pressure, velocity, lower, spacing):
    centered = (samples-lower)/spacing - .5
    base = np.floor(centered).astype(int)
    fraction = centered-base
    p = np.zeros(samples.shape[:-1])
    u = np.zeros_like(samples)
    nz, ny, nx = tags.shape
    for offset in product((0, 1), repeat=3):
        x, y, z = np.moveaxis(base+offset, -1, 0)
        weight = np.prod(np.where(offset, fraction, 1.-fraction), axis=-1)
        require(np.all((0 <= x) & (x < nx) & (0 <= y) & (y < ny)), "sample stencil outside the XY grid")
        index = (z % nz, y, x)
        require(np.all((weight == 0) | (tags[index] != 3)), "sample stencil includes a solid donor")
        p += weight*pressure[index]
        u += weight[..., None]*velocity[index]
    return p, u


def check_sample_paths(points, targets, angle):
    # The outward ray leaves its own convex box. Check the full segment
    # to the farther sample against the remaining boxes in local coordinates.
    for obstacle, frame in enumerate(blade_frames(angle)):
        other = np.arange(3) != obstacle
        origin = points[other] @ frame.T
        direction = (targets[other]-points[other]) @ frame.T
        parallel = direction == 0.
        outside = np.any(parallel & ((origin < BLADE_LOWER) | (origin > BLADE_UPPER)), axis=-1)
        denominator = np.where(parallel, 1., direction)
        t0 = (BLADE_LOWER-origin)/denominator
        t1 = (BLADE_UPPER-origin)/denominator
        enter = np.max(np.where(parallel, -np.inf, np.minimum(t0, t1)), axis=-1)
        exit = np.min(np.where(parallel, np.inf, np.maximum(t0, t1)), axis=-1)
        require(not np.any(~outside & (np.maximum(enter, 0.) <= np.minimum(exit, 1.))),
                f"surface sample path intersects blade {obstacle}")


def integrate(reference, state, angle, omega, lower, spacing, viscosity, offset=DEFAULT_OFFSET,
              *, quadratic=False, by_span=False):
    tags, _, pressure, velocity = state
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    faces = reference @ rotation.T
    cross = np.cross(faces[:, :, 1]-faces[:, :, 0], faces[:, :, 2]-faces[:, :, 0])
    twice_area = np.linalg.norm(cross, axis=-1)
    normal = cross/twice_area[..., None]
    weight = twice_area[..., None]/6.
    rule = (np.ones((3, 3)) + 3.*np.eye(3))/6.
    points = rule @ faces

    projected_width = np.abs(normal) @ spacing
    distance = projected_width[..., None]*np.array([offset, offset+1.])
    samples = points[..., None, :] + distance[:, :, None, :, None]*normal[:, :, None, None, :]
    upper = lower+spacing*np.array(tags.shape[::-1])
    require(np.all((lower <= samples) & (samples < upper)), "surface sample outside the physical domain")
    check_sample_paths(points, samples[..., 1, :], angle)
    p, u = trilinear(samples, tags, pressure, velocity, lower, spacing)
    relative = u-rigid_velocity(samples, omega)
    n = normal[:, :, None, None, :]
    tangent = relative - np.sum(relative*n, axis=-1, keepdims=True)*n

    pressure_trace = (offset+1.)*p[..., 0] - offset*p[..., 1]
    if quadratic:
        near, far = np.moveaxis(distance, -1, 0)
        weights = np.stack((far/(near*(far-near)), -near/(far*(far-near))), axis=-1)
    else:
        weights = distance / np.sum(distance**2, axis=-1, keepdims=True)
    derivative = np.sum(tangent*weights[:, :, None, :, None], axis=-2)
    pressure_traction = -pressure_trace[..., None]*normal[:, :, None, :]
    viscous_traction = viscosity*derivative

    slip = (offset+1.)*tangent[..., 0, :] - offset*tangent[..., 1, :]
    if by_span:
        radial = np.array([points[blade] @ frame[0]
                           for blade, frame in enumerate(blade_frames(angle))])
        groups = span_indices(radial) + SPAN_COUNT*np.arange(3)[:, None, None]

        def reduce_samples(values):
            return np.bincount(groups.ravel(), np.broadcast_to(values, groups.shape).ravel(),
                               minlength=3*SPAN_COUNT).reshape(3, SPAN_COUNT)

        area = reduce_samples(weight)
    else:
        def reduce_samples(values):
            return np.sum(values, axis=(1, 2))

        area = np.sum(twice_area/2., axis=1)
    pressure_moment = reduce_samples(weight*np.cross(points, pressure_traction)[..., 0])
    viscous_moment = reduce_samples(weight*np.cross(points, viscous_traction)[..., 0])
    moments = np.stack((pressure_moment, viscous_moment, pressure_moment+viscous_moment), axis=-1)
    slip_rms = np.sqrt(reduce_samples(weight*np.sum(slip**2, axis=-1))/area)
    return area, moments, slip_rms


def step_range(text):
    try:
        first, last = map(int, text.split(":"))
        if 1 <= first <= last:
            return first, last
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected inclusive FIRST:LAST with 1 <= FIRST <= LAST")


def components(values, labels=MOMENTS):
    return dict(zip(labels, map(float, values)))


def load_offset(text):
    try:
        value = float(text)
        if 1. <= value <= 2.:
            return value
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected a load offset in [1, 2]")


def load_report(area, moments, work, slip):
    work_labels = ("pressure", "viscous", "total")
    return dict(blades=[dict(blade=b, wetted_area=float(area[b]), moments=components(moments[b]),
                             work=components(work[b], work_labels), tangent_slip_proxy_rms=float(slip[b]))
                        for b in range(3)],
                moments=components(moments.sum(axis=0)),
                work=components(work.sum(axis=0), work_labels),
                tangent_slip_proxy_rms=float(np.sqrt(np.sum(area*slip**2)/area.sum())))


def analyze(work, ranges, offsets=()):
    reference, mesh_signature = mesh(work / "rotor.ucd")
    summary = work / "summary.json"
    setup = json.loads(summary.read_text()) if summary.exists() else None
    if not ranges:
        saved = (int(p.stem.split('-')[1]) for p in work.glob("step-*.csv"))
        last = setup["steps"] if setup is not None else max(saved, default=0)
        require(last > 0, "expected at least one accepted advance")
        ranges = [(1, last)]
    anchor = header(work, ranges[0][0]-1)
    grid, lower, spacing, dt, viscosity, persistent, actual_offset = configuration(anchor, mesh_signature)
    if setup is not None:
        require(setup["status"] == "PASS", "checkpoint budget audit did not pass")
        require(tuple(setup["grid"]) == grid and setup.get("persistent", False) == persistent,
                "summary grid or increment mode differs from the checkpoint")
        close(setup["dt"], dt, "summary timestep")
    xyz = np.meshgrid(*(lo + delta*(np.arange(n)+.5) for lo, delta, n in
                        zip(lower[::-1], spacing[::-1], grid[::-1])), indexing="ij")
    position = np.stack(xyz[::-1], axis=-1)

    checked = (*MOMENTS, "wetted_area", "aero_power")
    errors = dict.fromkeys(checked, 0.)
    windows = {offset: [] for offset in (actual_offset, *offsets)}
    for first, last in ranges:
        previous = load_row(work, first-1, anchor[:7], dt)
        steps = {offset: [] for offset in windows}
        moment_sum = {offset: np.zeros((3, 3)) for offset in windows}
        work_sum = {offset: np.zeros((3, 3)) for offset in windows}
        square_sum = {offset: np.zeros(3) for offset in windows}
        area_sum = {offset: np.zeros(3) for offset in windows}
        for step in range(first, last+1):
            row = load_row(work, step, anchor[:7], dt)
            angle, omega = row["rotor_angle"], row["rotor_omega"]
            state = read_state(work, step, grid)
            check_tags(state[0], position, angle)
            travel = angle-previous["rotor_angle"]
            close(travel, .5*dt*(omega+previous["rotor_omega"]), f"step {step}: shaft travel")
            for offset in windows:
                try:
                    area, moments, slip = integrate(reference, state, angle, omega,
                                                    lower, spacing, viscosity, offset)
                except AssertionError as error:
                    raise AssertionError(f"step {step}, load offset {offset:g}: {error}") from error
                if offset == actual_offset:
                    total = moments.sum(axis=0)
                    for key, modeled in zip(checked, (*total, area.sum(), total[2]*omega)):
                        close(float(modeled), row[key], f"step {step}: {key}")
                        errors[key] = max(errors[key], abs(float(modeled)-row[key]))
                step_work = travel*moments
                moment_sum[offset] += moments
                work_sum[offset] += step_work
                square_sum[offset] += area*slip**2
                area_sum[offset] += area
                steps[offset].append(dict(step=step, time=row["time"], angle=angle, angle_change=travel,
                                          **load_report(area, moments, step_work, slip)))
            previous = row
        for offset in windows:
            count = last-first+1
            area = area_sum[offset]
            slip = np.sqrt(square_sum[offset]/area)
            report = load_report(area/count, moment_sum[offset]/count, work_sum[offset], slip)
            windows[offset].append(dict(first=first, last=last, steps=steps[offset], **report))

    report = dict(grid=grid, dt=dt, viscosity=viscosity, persistent=persistent, load_offset=actual_offset,
                  work_rule="current surface torque times accepted angular travel",
                  window_moment_rule="arithmetic mean of the accepted step moments",
                  tangent_slip_proxy="area RMS of the two-sample linear extrapolation of wall-relative tangential velocity",
                  max_csv_error=errors, windows=windows[actual_offset])
    if offsets:
        report["offset_sweep"] = [dict(load_offset=offset, windows=windows[offset]) for offset in offsets]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="directory with rotor.ucd and step archives")
    parser.add_argument("--range", type=step_range, action="append", help="inclusive FIRST:LAST, repeatable")
    parser.add_argument("--offset", type=load_offset, action="append", default=[],
                        help="repeatable offline sampling offset in [1, 2], in projected cell widths")
    args = parser.parse_args()
    print(json.dumps(analyze(args.work, args.range, args.offset), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
