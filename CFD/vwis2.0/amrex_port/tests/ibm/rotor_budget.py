"""Audit the discrete x-shaft impulse from successive IBM checkpoint fields."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

import regular_translation_restart as checkpoint
from rotor_feedback import CONSTRAINT_PARTS, PREFIX
from rotor_recovery import recovered_velocity

CASES = Path(__file__).resolve().parents[2] / "cases" / "ibm"
TERMS = ("geometry", "advection", "diffusion", "pressure", "constraint")
EXTERNAL = ("capacity", "outer", "interior", "seam", "boundary")
TOL = 3.e-11


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close(actual, expected, label):
    require(math.isclose(actual, expected, rel_tol=TOL, abs_tol=TOL),
            f"{label}: {actual:.17g} != {expected:.17g}")


def neighbor(array, axis, side, reflect=False):
    """Neighbor of each center, with periodic z and one physical ghost layer."""
    result = np.roll(array, -side, axis=axis)
    if axis == 0:
        return result
    edge = [slice(None)] * array.ndim
    edge[axis] = 0 if side == -1 else -1
    edge = tuple(edge)
    result[edge] = array[edge]
    if reflect:
        if axis == 1:
            result[edge][..., 1] *= -1
        elif side == -1:
            result[edge] *= -1
            result[edge][..., 0] += 2
    return result


def face_side(array, axis, side):
    indices = [slice(None)] * 3
    indices[axis] = slice(1, None) if side == 1 else slice(None, -1)
    return array[tuple(indices)]


def read_state(root, step, grid):
    label = f"step-{step:04d}"
    path = root / (label + ".chk")
    tags = checkpoint.field(root / (label + ".plt") / f"plt{step:05d}" / "Level_0", "Cell", grid=grid)[4]
    require(np.isin(tags, [0, 1, 3]).all(), f"{label}: invalid tags")
    faces = [checkpoint.field(path, "F" + axis, grid=grid)[0] for axis in "xyz"]
    pressure = checkpoint.field(path, "Pressure", grid=grid)[0]
    velocity = np.moveaxis(checkpoint.field(path, "Velocity", grid=grid), 0, -1)
    return tags, faces, pressure, velocity


def rigid_velocity(position, omega):
    velocity = np.zeros_like(position)
    velocity[..., 1] = -omega * position[..., 2]
    velocity[..., 2] = omega * position[..., 1]
    return velocity


def blade_frames(angle):
    beta = math.pi / 6
    cb, sb = math.cos(beta), math.sin(beta)
    for index in range(3):
        theta = angle + math.tau * index / 3
        c, s = math.cos(theta), math.sin(theta)
        yield np.array([[0, c, s], [-sb, -s * cb, c * cb], [cb, -s * sb, c * sb]])


BLADE_LOWER = np.array([.5, -.18, -.08])
BLADE_UPPER = np.array([math.sqrt(1 - (.18 * math.cos(math.pi / 6)
                                    + .08 * math.sin(math.pi / 6))**2), .18, .08])


def check_tags(tags, position, angle):
    """Derive solid and forcing masks from the three oriented boxes."""
    solid = np.zeros(tags.shape, dtype=bool)
    for basis in blade_frames(angle):
        local = position @ basis.T
        solid |= np.all((local >= BLADE_LOWER) & (local <= BLADE_UPPER), axis=-1)
    # No blade reaches the physical boundaries or the periodic seam.
    padded = np.pad(solid, 1)
    nz, ny, nx = tags.shape
    near_solid = np.zeros_like(solid)
    for k in range(3):
        for j in range(3):
            for i in range(3):
                near_solid |= padded[k:k+nz, j:j+ny, i:i+nx]
    expected = np.where(solid, 3, np.where(near_solid, 1, 0))
    require(np.array_equal(tags, expected), "analytic blade mask and checkpoint tags disagree")


def nearest_blade(point, angle):
    """Closest point on the union of the three rectangular blade surfaces."""
    lower, upper = BLADE_LOWER, BLADE_UPPER
    closest, distance = None, math.inf
    for basis in blade_frames(angle):
        local = basis @ point
        clamped = np.clip(local, lower, upper)
        if np.array_equal(local, clamped):
            distances = np.concatenate((local - lower, upper - local))
            face = np.argmin(distances)
            clamped[face % 3] = (lower if face < 3 else upper)[face % 3]
        candidate = clamped @ basis
        gap = np.linalg.norm(candidate - point)
        if gap < distance:
            closest, distance = candidate, gap
    return closest


def mirror_traces(tags, position, row, h, *fields):
    """Evaluate frozen image stencils on the unforced start and predictor fields."""
    eligible = tags == 0
    traces = [u.copy() for u in fields]
    for k, j, i in np.argwhere(tags == 1):
        center = position[k, j, i]
        hit = nearest_blade(center, row["rotor_angle"])
        wall = rigid_velocity(hit, row["rotor_omega"])
        for target, source in zip(traces, fields):
            target[k, j, i] = recovered_velocity(i, j, k, center-hit, h, wall, eligible, source)
    return traces


def connected_faces(fluid):
    """Count y and z fluid pairs once, including the periodic z seam."""
    return (np.count_nonzero(fluid[:, :-1] & fluid[:, 1:]) +
            np.count_nonzero(fluid[:-1] & fluid[1:]) +
            np.count_nonzero(fluid[-1] & fluid[0]))


def transverse_changes(old_fluid, fluid):
    """Count each changed pair once, even if both cells are covered together."""
    opened = closed = 0
    for axis in (0, 1):
        before = old_fluid & np.roll(old_fluid, -1, axis=axis)
        after = fluid & np.roll(fluid, -1, axis=axis)
        if axis == 1:  # Only z is periodic.
            before[:, -1] = after[:, -1] = False
        opened += np.count_nonzero(after & ~before)
        closed += np.count_nonzero(before & ~after)
    require(opened - closed == connected_faces(fluid) - connected_faces(old_fluid),
            "transverse fluid pair balance")
    return int(opened), int(closed)


def modeled_normal(tags, old_tags, d, axis, side, pair, interface, outer, opened,
                   trace, q0, before, after, relaxation, persistent):
    """Construct one provisional face incidence from the two cell traces."""
    start_normal = .5 * (before[..., d] + neighbor(before[..., d], axis, side))
    end_normal = .5 * (after[..., d] + neighbor(after[..., d], axis, side))
    regular = (tags == 0) & (neighbor(tags, axis, side) == 0)
    # Standard carry requires two regular endpoints in both poses.
    # Persistent carry accepts forced endpoints and relaxes their old normal.
    if persistent:
        carry = pair & ~opened
    else:
        old_regular = (old_tags == 0) & (neighbor(old_tags, axis, side) == 0)
        carry = pair & ~opened & regular & old_regular
    relaxing = carry & ~regular
    relaxation_normal = relaxation * (start_normal - q0)
    carried = q0 + (end_normal - start_normal) + np.where(relaxing, relaxation_normal, 0.)
    modeled = np.where(interface, trace, np.where(carry, carried, end_normal))
    if d == 0 and side == 1:
        outlet = np.where((tags == 0) & (old_tags == 0),
                          q0 + (after[..., d] - before[..., d]), after[..., d])
        modeled = np.where(outer, outlet, modeled)
    else:
        modeled = np.where(outer, float(d == 0), modeled)
    return modeled, relaxing, relaxation_normal


def integrate_budget(old, new, row0, row, position, h, dt, *, persistent=False, stage_observer=None):
    old_tags, old_faces, _, old_velocity = old
    tags, new_faces, pressure, new_velocity = new
    volume = h**3
    old_normal = [face / h**2 for face in old_faces]
    new_normal = [face / h**2 for face in new_faces]
    old_fluid, fluid = old_tags != 3, tags != 3
    revealed, covered = fluid & ~old_fluid, old_fluid & ~fluid
    old_wall = rigid_velocity(position, row0["rotor_omega"])
    wall = rigid_velocity(position, row["rotor_omega"])

    def reconstruct(normals):
        return np.stack([.5 * (face_side(q, 2-d, -1) + face_side(q, 2-d, 1))
                         for d, q in enumerate(normals)], axis=-1)

    old_cart, cart = reconstruct(old_normal), reconstruct(new_normal)
    require(np.max(np.abs(old_cart[old_fluid] - old_velocity[old_fluid])) < TOL and
            np.max(np.abs(cart[fluid] - new_velocity[fluid])) < TOL,
            "checkpoint cell velocity and reconstructed normals disagree")

    def moment(vector, mask):
        return float(np.sum((position[..., 1] * vector[..., 2]
                            - position[..., 2] * vector[..., 1])[mask]))

    start = np.where(fluid[..., None], old_cart, wall)
    if np.any(revealed):
        eligible = (tags == 0) & old_fluid
        for k, j, i in np.argwhere(revealed):
            center = position[k, j, i]
            image_origin = nearest_blade(center, row["rotor_angle"])
            start[k, j, i] = recovered_velocity(
                i, j, k, center - image_origin, h,
                rigid_velocity(image_origin, row["rotor_omega"]), eligible, old_velocity)

    result = dict.fromkeys((*TERMS, *EXTERNAL, *CONSTRAINT_PARTS), 0.)
    result["angular_before"] = volume * moment(old_cart, old_fluid)
    result["angular_after"] = volume * moment(cart, fluid)
    result["capacity"] = volume * (moment(wall, revealed) - moment(old_wall, covered))
    result["geometry"] = volume * (moment(old_cart - wall, revealed)
                                  - moment(old_cart - old_wall, covered))
    result.update(revealed=int(np.count_nonzero(revealed)), covered=int(np.count_nonzero(covered)))
    predictor_delta = np.zeros_like(start)
    result["opened_faces"], result["closed_faces"] = transverse_changes(old_fluid, fluid)
    result.update(relaxed_faces=0, max_face_normal_error=0., max_relaxation_normal=0.)
    normal_data = []
    impulse_scale = dt * h**2

    # Work with oriented face fluxes. Each fluid cell receives its two signed
    # incidences per direction. Count fluid pairs once to obtain the arm jump.
    for d in range(3):
        axis = 2 - d
        for side in (-1, 1):
            physical = np.zeros(tags.shape, dtype=bool)
            if d != 2:
                edge = [slice(None)] * 3
                edge[axis] = 0 if side == -1 else -1
                physical[tuple(edge)] = True
            other_fluid = neighbor(fluid, axis, side)
            pair = fluid & other_fluid & ~physical
            interface = fluid & ~other_fluid & ~physical
            outer = fluid & physical
            other = neighbor(start, axis, side, reflect=True)
            q0 = face_side(old_normal[d], axis, side)
            q1 = face_side(new_normal[d], axis, side)
            opened = ~old_fluid | ~neighbor(old_fluid, axis, side)
            speed = np.where(opened & pair, .5 * (start[..., d] + other[..., d]), q0)
            advective = speed[..., None] * np.where((side * speed >= 0)[..., None], start, other)
            if d == 0 and side == -1:
                advective[physical] = [1, 0, 0]
            face_position = position.copy()
            face_position[..., d] += side * .5 * h
            trace = rigid_velocity(face_position, row["rotor_omega"])
            advective[interface] = (trace[..., d, None] * trace)[interface]
            advection = -side * impulse_scale * advective
            diffusion = impulse_scale * .01 / h * (other - start)
            transport = advection + diffusion
            predictor_delta += transport / volume
            result["advection"] += moment(advection, interface)
            result["diffusion"] += moment(diffusion, interface)
            result["outer"] += moment(transport, outer)
            if d > 0 and side == 1:
                # For a positive face flux, the recipient's arm minus that
                # of its donor is +h, with a further -Lz at the z wrap.
                contribution = (1 if d == 1 else -1) * h * (-transport[..., 3-d])
                result["interior"] += float(np.sum(contribution[pair]))
                if d == 2:
                    result["seam"] -= tags.shape[0] * float(np.sum(contribution[-1][pair[-1]]))
            if d:
                pressure_impulse = np.zeros_like(start)
                pressure_impulse[..., d] = -side * impulse_scale * pressure
                result["pressure"] += moment(pressure_impulse, interface)
                result["outer"] += moment(pressure_impulse, outer)
            gradient = side * (neighbor(pressure, axis, side) - pressure) / h
            provisional = q1 + np.where(pair, dt * gradient, 0.)
            if d or persistent or stage_observer is not None:
                normal_data.append((d, axis, side, pair, interface, outer, opened, trace[..., d].copy(),
                                    q0, provisional))

    if persistent or stage_observer is not None:
        predicted = np.where(fluid[..., None], start + predictor_delta, wall)
        if persistent:
            before, after = mirror_traces(tags, position, row, h, start, predicted)
            relaxation = -math.expm1(-dt / h)
        else:
            before = start
            after, = mirror_traces(tags, position, row, h, predicted)
            relaxation = 0.
    if stage_observer is not None:
        provisional_cells = np.zeros_like(start)
    for d, axis, side, pair, interface, outer, opened, trace, q0, provisional in normal_data:
        newly_opened = pair & opened
        surviving = pair & ~opened
        if persistent or stage_observer is not None:
            modeled, relaxing, relaxation_normal = modeled_normal(
                tags, old_tags, d, axis, side, pair, interface, outer, opened,
                trace, q0, before, after, relaxation, persistent)
        if stage_observer is not None:
            provisional_cells[..., d] += .5 * modeled
        if persistent or stage_observer is not None:
            active = pair | interface
            error = float(np.max(np.abs(modeled[active] - provisional[active]), initial=0.))
            if not error <= TOL:
                index = np.unravel_index(np.argmax(np.where(active, np.abs(modeled-provisional), 0.)), tags.shape)
                close(error, 0., f"{'xyz'[d]} side {side} at {index} provisional normal error")
            result["max_face_normal_error"] = max(result["max_face_normal_error"], error)
        if persistent:
            provisional = np.where(active, modeled, provisional)
            if d and side == 1:
                result["relaxed_faces"] += int(np.count_nonzero(relaxing))
                magnitude = float(np.max(np.abs(relaxation_normal[relaxing]), initial=0.))
                result["max_relaxation_normal"] = max(result["max_relaxation_normal"], magnitude)
        if d == 0:
            continue
        increment = predictor_delta[..., d]
        average = .5 * (increment + neighbor(increment, axis, side))
        difference = (provisional - q0) - np.where(pair, average, increment)
        arm = position[..., 1] if d == 2 else -position[..., 2]
        impulse = .5 * volume * arm * difference
        for key, mask in zip(CONSTRAINT_PARTS, (interface, newly_opened, surviving)):
            result[key] += float(np.sum(impulse[mask]))
        result["boundary"] += float(np.sum(impulse[outer]))

    if stage_observer is not None:
        stage_observer(predicted, after, np.where(fluid[..., None], provisional_cells, wall),
                       np.where(fluid[..., None], cart, wall))
    result["constraint"] = math.fsum(result[key] for key in CONSTRAINT_PARTS)
    result["torque"] = -sum(result[key] for key in TERMS) / dt
    result["delta"] = result["angular_after"] - result["angular_before"]
    result["residual"] = result["delta"] - (sum(result[key] for key in EXTERNAL) - dt * result["torque"])
    return result


def compare(expected, row, dt):
    """Check the conservation law before checking the reported decomposition."""
    torque = row[PREFIX + "torque"]
    step = int(row["step"])
    close(expected["residual"], 0., f"step {step} independent closure")
    close(expected["delta"], sum(expected[key] for key in EXTERNAL) - dt * torque,
          f"step {step} measured torque balance")
    close(row[PREFIX + "recorded"], 1., f"step {step} recording flag")
    for key in ("angular_before", "angular_after", "torque", *TERMS, *EXTERNAL, *CONSTRAINT_PARTS):
        close(row[PREFIX + key], expected[key], f"step {step} {key}")
    for key in ("covered", "revealed"):
        require(row["newly_" + key] == expected[key], f"step {step} wrong {key} count")


def check_tampering(expected, row, dt):
    # Compensating errors can obey both reported sum identities.
    pairs = [(key, None) for key in ("torque", *TERMS, *EXTERNAL, *CONSTRAINT_PARTS)]
    pairs += [("advection", "diffusion"), *zip(CONSTRAINT_PARTS, CONSTRAINT_PARTS[1:])]
    for key, compensate in pairs:
        altered = row.copy()
        altered[PREFIX + key] += 1.e-5
        if compensate:
            altered[PREFIX + compensate] -= 1.e-5
        try:
            compare(expected, altered, dt)
        except AssertionError:
            continue
        raise AssertionError(f"oracle accepted corrupted {key} ({compensate=})")


def audit(args, root):
    subprocess.run([sys.executable, "-B", str(CASES / "make_rotor.py"), "rotor.ucd"],
                   cwd=root, check=True)
    command = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    command += [str(args.exe.resolve()), str(CASES / "rotor.in")]
    nx, ny, nz = (base * args.grid_factor for base in (36, 32, 32))
    h = .1 / args.grid_factor
    z, y, x = np.meshgrid(*(low + h * (np.arange(n) + .5)
                            for low, n in ((-1.6, nz), (-1.6, ny), (-1.4, nx))), indexing="ij")
    position = np.stack((x, y, z), axis=-1)
    command += [f"ibm.n_cell={nx} {ny} {nz}", f"ibm.dt={args.dt:.17g}",
                f"ibm.rotor_angle={args.angle:.17g}", f"ibm.rotor_omega={args.omega:.17g}",
                "ibm.rotor_reaction=1", "ibm.plot_interval=1"]
    if args.persistent:
        command.append("ibm.persistent_increment=1")
    if args.feedback:
        command += ["ibm.shaft_torque=reaction", "ibm.rotor_inertia=0.2",
                    "ibm.generator_damping=0.02"]

    rows, budgets = [], []
    summary = dict(status="FAIL", ranks=args.ranks, feedback=args.feedback, steps=args.steps,
                   persistent=args.persistent, dt=args.dt, omega=args.omega,
                   angle=args.angle, grid=[nx, ny, nz])
    try:
        for step in range(args.steps + 1):
            label = f"step-{step:04d}"
            options = [f"ibm.steps={step}", f"ibm.output={label}.csv",
                       f"ibm.checkpoint={label}.chk", f"ibm.plot_dir={label}.plt"]
            if step:
                options.append(f"ibm.restart=step-{step-1:04d}.chk")
            with (root / (label + ".log")).open("x") as log:
                subprocess.run(command + options, cwd=root, check=True, stdout=log,
                               stderr=subprocess.STDOUT, timeout=240)
            with (root / (label + ".csv")).open() as stream:
                history = [{key: float(value) for key, value in entry.items()}
                           for entry in csv.DictReader(stream)]
            require(len(history) == 1, f"{label}: expected one accepted step")
            row = history[0]
            require(all(map(math.isfinite, row.values())), f"{label}: nonfinite history")
            close(row["step"], step, "accepted step")
            close(row["time"], step * args.dt, "accepted time")
            state = read_state(root, step, (nx, ny, nz))
            check_tags(state[0], position, row["rotor_angle"])
            for tag, name in ((0, "fluid"), (1, "forced"), (3, "solid")):
                require(row[name] == np.count_nonzero(state[0] == tag) > 0,
                        f"{label}: wrong {name} cell count")
            if step:
                previous = rows[-1]
                mid = .5 * (previous["rotor_omega"] + row["rotor_omega"])
                close(row["rotor_angle"] - previous["rotor_angle"], args.dt * mid, "shaft travel")
                if args.feedback and step > 1:
                    applied = previous[PREFIX + "torque"]
                    close(row["torque_used"], applied, "lagged shaft torque")
                    close(.2 * (row["rotor_omega"] - previous["rotor_omega"]),
                          args.dt * (applied - .02 * mid), "shaft angular impulse")
                    close(row["generator_power"], .02 * mid**2, "generator dissipation")
                else:
                    close(row["rotor_omega"], args.omega, "prescribed speed")
                    close(row.get("torque_used", 0.), 0., "startup shaft torque")
                budget = integrate_budget(old, state, previous, row, position, h, args.dt,
                                          persistent=args.persistent)
                budgets.append(dict(step=step, **budget, reported={k[len(PREFIX):]: v
                                    for k, v in row.items() if k.startswith(PREFIX)}))
                compare(budget, row, args.dt)
                check_tampering(budget, row, args.dt)
            else:
                close(row["rotor_angle"], args.angle, "initial angle")
                close(row["rotor_omega"], args.omega, "initial speed")
                for key in ("recorded", "torque", "angular_before", "angular_after",
                            *TERMS, *EXTERNAL, *CONSTRAINT_PARTS):
                    close(row[PREFIX + key], 0., f"startup {key}")
            rows.append(row)
            old = state

        summary.update({key: sum(entry[key] for entry in budgets)
                        for key in ("revealed", "covered", "opened_faces", "closed_faces", "relaxed_faces")})
        summary.update(unchanged=sum(not (entry["revealed"] or entry["covered"]) for entry in budgets),
                       max_impulse_residual=max(abs(entry["residual"]) for entry in budgets),
                       max_face_normal_error=max(entry["max_face_normal_error"] for entry in budgets),
                       max_relaxation_normal=max(entry["max_relaxation_normal"] for entry in budgets))
        if not args.feedback and args.steps == 10 and args.grid_factor == 1 and (
            args.dt, args.angle, args.omega
        ) == (.01, .07, .125):
            require(all(summary[key] > 0 for key in ("covered", "revealed", "unchanged",
                                                    "opened_faces", "closed_faces")),
                    "default regression must exercise mask changes and an unchanged mask")
        if args.persistent:
            require(summary["relaxed_faces"] > 0, "persistent regression did not exercise trace relaxation")
            if args.grid_factor == 1 and args.dt == .01 and args.angle == .07:
                require(summary["max_relaxation_normal"] > TOL, "trace relaxation was numerically inactive")
        if not args.feedback and args.omega == 0:
            require(summary["unchanged"] == args.steps and not summary["opened_faces"],
                    "stationary rotor opened faces")
        summary["status"] = "PASS"
    except Exception as error:
        summary["error"] = str(error)
        raise
    finally:
        for name, data in (("budget", budgets), ("summary", summary)):
            (root / (name + ".json")).write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
        print(json.dumps(summary, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--ranks", type=int, choices=(1, 4), default=1)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--work", type=Path, help="new directory retaining checkpoints and reports")
    target.add_argument("--work-root", type=Path, help="parent of a temporary work directory")
    parser.add_argument("--feedback", action="store_true")
    parser.add_argument("--persistent", action="store_true", help="audit persistent_increment face normals")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--dt", type=float, default=.01)
    parser.add_argument("--omega", type=float, default=.125)
    parser.add_argument("--angle", type=float, default=.07)
    parser.add_argument("--grid-factor", type=int, default=1)
    args = parser.parse_args()
    if (min(args.steps, args.grid_factor) < 1 or args.dt <= 0
            or not all(map(math.isfinite, (args.dt, args.omega, args.angle)))):
        parser.error("positive steps, dt and grid factor and finite shaft inputs required")
    if args.work:
        root = args.work.resolve()
        root.mkdir(parents=True)
        audit(args, root)
    else:
        with tempfile.TemporaryDirectory(prefix="rotor-budget-", dir=args.work_root.resolve()) as directory:
            audit(args, Path(directory))


if __name__ == "__main__":
    main()
