"""Independent binary-mask, momentum and power audit of accepted 3-D cylinder steps.

All vectors are in laboratory coordinates. Impulses and work are integrated
over one time step, with unit density. Surface forces in the input act on the
body. The pressure correction is inverted from accepted integrated volume
rates and the independently computed 64-gon distance. On newly generated
runs, stage momenta from the solver are checked against the checkpoint-based
decomposition. Historical runs can replay the inferred decomposition.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

from cylinder_audit import CASES, COLUMNS, H, INTEGER_COLUMNS, NX, NY, NZ, PERIOD, RADIUS, SIDES, run, vector
from cylinder_audit import REACTION_COLUMNS, REACTION_FIELDS, REACTION_FLAG
from regular_translation_restart import field
from swept_flow_audit import EPS, first_transition
from transition_audit import verify_motion

NU = 0.01
A, V = H**2, H**3
SHAPE = (NZ, NY, NX)
INFLOW = np.array([1., 0., 0.])
STAGE_FIELDS = ("start", "predicted", "carried", "contracted", "implicit", "projected")
RECORDED = "momentum_budget_recorded"
BUDGET_COLUMNS = {RECORDED} | {f"momentum_{stage}_{d}" for stage in STAGE_FIELDS for d in "xyz"}
IMPULSE_TOLERANCE = 5.e-11
CONTROL_COLUMNS = {"mode", "step", "time", "initial_divergence", "divergence",
                   "newly_revealed", "newly_covered"} | {
                       f"{name}_{d}" for name in ("position", "velocity", "pressure_force", "viscous_force")
                       for d in "xyz"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def budget_rows(path, columns, require_reaction=False):
    with path.open(newline="", encoding="ascii") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or ()
        base = set(fields)-REACTION_COLUMNS
        reaction_fields = set(fields) & REACTION_COLUMNS
        require(len(fields) == len(set(fields)) and base in (columns, columns | BUDGET_COLUMNS)
                and reaction_fields in (set(), REACTION_COLUMNS),
                f"{path}: unexpected CSV columns")
        require(not require_reaction or reaction_fields, f"{path}: missing reaction columns")
        history = []
        for values in reader:
            require(set(values) == set(fields) and all(value is not None for value in values.values()),
                    f"{path}: malformed CSV row")
            row = {key: (int(value) if key in INTEGER_COLUMNS or key in (RECORDED, REACTION_FLAG) else float(value))
                   for key, value in values.items() if key != "mode"}
            require(all(math.isfinite(value) for value in row.values()), f"{path}: nonfinite CSV value")
            if "mode" in values:
                row["mode"] = values["mode"]
            if RECORDED in row:
                require(row[RECORDED] == int(row["step"] > 0), f"{path}: missing or invalid stage flag")
            if reaction_fields:
                recorded = row[REACTION_FLAG]
                require(recorded == int(row["step"] > 0),
                        f"{path}: missing or invalid reaction flag at step {row['step']}")
                if not recorded:
                    require(all(row[key] == 0 for key in REACTION_COLUMNS),
                            f"{path}: unrecorded reaction contains nonzero data")
            history.append(row)
        return history


def peak(x):
    return float(np.max(np.abs(x), initial=0.))


def dot(a, b):
    return np.sum(a*b, axis=-1)


def load(path, row, coupled):
    header = (path/"Header").read_text().splitlines()
    require(header[5].startswith("1 0.01 ") and "mirror-remap-v1" in header[5] and
            ("open-sweep-v1" in header[5]) == coupled, f"wrong projection mode at {path}")
    x = np.array(vector(row, "position")) - [0., 0., .25]
    w = np.array(vector(row, "velocity"))
    require(header[2:5] == ["0 47 -2 4 0", "0 31 -2 2 0", "0 3 0 0.5 1"], "unexpected grid")
    motion = np.array([float(item) for item in header[7].split()])
    require(peak(motion[:3]-x) < 1.e-13 and peak(motion[3:6]-w) < 1.e-13,
            f"motion not paired with CSV at {path}")
    u = np.moveaxis(field(path, "Velocity"), 0, -1)
    p = field(path, "Pressure")[0]
    q = [field(path, "F"+letter)[0] for letter in "xyz"]
    # The cylinder spans z. Use line segments of the extruded polygon, not
    # a circular radial approximation or the solver's tree and stencils.
    j, i = np.indices((NY, NX))
    xy = np.stack((-2+(i+.5)*H-x[0], -2+(j+.5)*H-x[1]), -1)
    theta = np.arange(SIDES)*math.tau/SIDES
    points = RADIUS*np.stack((np.cos(theta), np.sin(theta)), -1)
    edges = np.roll(points, -1, axis=0)-points
    v = xy[:, :, None, :]-points
    solid = np.all(v[..., 1]*edges[:, 0] >= v[..., 0]*edges[:, 1], axis=-1)
    nearest = v-np.clip(dot(v, edges)/dot(edges, edges), 0., 1.)[..., None]*edges
    d2 = dot(nearest, nearest)
    offset = nearest[j, i, np.argmin(d2, axis=-1)]
    band = np.logical_or.reduce([np.roll(solid, (a, b), (0, 1))
                                 for a in (-1, 0, 1) for b in (-1, 0, 1)]) & ~solid
    g = np.where(band, np.maximum(np.sqrt(dot(offset, offset)), H*np.finfo(float).eps), np.inf)
    fluid = np.broadcast_to(~solid, SHAPE)
    forced = np.broadcast_to(band, SHAPE)
    gap = np.broadcast_to(g, SHAPE)
    if "solid" in row:
        require((~fluid).sum() == row["solid"] and forced.sum() == row["forced"], "mask counts")
    require(peak(u[~fluid]-w) < 1.e-13, "solid speed")
    require(peak((reconstruct(q)-u)[fluid]) < 1.e-12, "velocity not reconstructed from accepted faces")
    divergence = peak(div(q)[fluid])/V
    require(divergence < 1.01e-10 and abs(divergence-row["divergence"]) < 1.e-12, "accepted face divergence")
    return dict(row=row, u=u, p=p, q=q, x=x, wall=w, fluid=fluid, gap=gap,
                regular=fluid & ~forced, offset=offset,
                wall_extrapolation="wall-extrapolation-v1" in header[5].split(),
                pressure=np.array(vector(row, "pressure_force")),
                viscous=np.array(vector(row, "viscous_force")))


def pair(values, d):
    axis = 2-d
    pads = [(0, 0)]*values.ndim
    pads[axis] = (1, 1)
    extended = np.pad(values, pads, mode="wrap" if d == 2 else "edge")
    return tuple(np.take(extended, range(s, s+values.shape[axis]+1), axis=axis) for s in (0, 1))


def div(q):
    return sum(np.diff(v, axis=2-d) for d, v in enumerate(q))


def reconstruct(q):
    return np.stack([.5*(np.take(v, range(v.shape[2-d]-1), axis=2-d)+
                          np.take(v, range(1, v.shape[2-d]), axis=2-d))/A
                     for d, v in enumerate(q)], -1)


def momentum(u, mask):
    return V*np.sum(u[mask], axis=0)


def kinetic(u, mask):
    return .5*V*np.sum(dot(u[mask], u[mask]))


def image(cell, old, new):
    # For this extruded body the surface-normal ray lies in one z plane.
    # Intersect the first two Cartesian grid lines in each direction, testing
    # both ends of each interpolation interval. Retain each real k plane.
    k, j, i = cell
    valid = new["regular"][k] & old["fluid"][k]
    g = new["offset"][j, i]
    length = np.linalg.norm(g)
    ray = g/length
    samples = []
    for r in (1, 2):
        for d in (0, 1):
            if abs(ray[d]) < 1.e-14:
                continue
            distance = r*H/abs(ray[d])
            t = abs(distance*ray[1-d])/(r*H)
            if t > 1.+1.e-13:
                continue
            a = np.array((i, j))
            a[d] += r*int(np.sign(ray[d]))
            b = a.copy()
            b[1-d] += r*int(np.sign(ray[1-d]))
            if valid[a[1], a[0]] and valid[b[1], b[0]]:
                value = (1-t)*old["u"][k, a[1], a[0]]+t*old["u"][k, b[1], b[0]]
                samples.append((distance, value))
    if samples:
        distance, value = min(samples, key=lambda q: q[0])
    else:
        candidates = []
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                along = H*(dx*ray[0]+dy*ray[1])
                if along > 0 and valid[j+dy, i+dx]:
                    candidates.append((dx*dx+dy*dy, -along, old["u"][k, j+dy, i+dx]))
        require(candidates, "unsupported wall-only recovery")
        _, minus, value = min(candidates, key=lambda q: q[:2])
        distance = -minus
    return new["wall"]+(length/(length+distance))*(value-new["wall"])


def remap(a, b, coupled):
    old, fluid = a["fluid"], b["fluid"]
    opened, closed, kept = fluid & ~old, old & ~fluid, old & fluid
    nr, nc = int(opened.sum()), int(closed.sum())
    require(nr == b["row"]["newly_revealed"] and nc == b["row"]["newly_covered"], "wrong transition")
    u = a["u"].copy()
    u[~fluid] = b["wall"]
    for key in np.argwhere(opened):
        u[tuple(key)] = image(tuple(key), a, b)
    recovered = u.copy()
    if coupled:
        for key in np.argwhere(opened | closed):
            targets = []
            for axis in range(3):
                for s in (-1, 1):
                    q = key.copy()
                    q[axis] += s
                    q[0] %= NZ
                    if 0 <= q[1] < NY and 0 <= q[2] < NX and kept[tuple(q)]:
                        targets.append(tuple(q))
            key = tuple(key)
            amount = a["u"][key]-a["wall"] if closed[key] else b["wall"]-recovered[key]
            require(targets, "isolated changing cell")
            for q in targets:
                u[q] += amount/len(targets)
    capacity = V*(nr*b["wall"]-nc*a["wall"])
    cap_energy = .5*V*(nr*dot(b["wall"], b["wall"])-nc*dot(a["wall"], a["wall"]))
    impulse = momentum(u, fluid)-momentum(a["u"], old)
    transfer = momentum(u-recovered, kept)
    reveal_rel = momentum(recovered-b["wall"], opened)
    cover_rel = momentum(a["u"]-a["wall"], closed)
    require(peak(impulse-capacity-reveal_rel+cover_rel-transfer) < 2.e-11, "remap split")
    if coupled:
        require(peak(impulse-capacity) < 2.e-11, "moving capacity")
    return u, dict(revealed=nr, covered=nc, capacity=capacity, cap_energy=cap_energy,
                   covered_relative=cover_rel, revealed_relative=reveal_rel, redistribution=transfer,
                   remap_excess=impulse-capacity, switched_accepted=momentum(b["u"], opened)-
                   momentum(a["u"], closed), persistent_accepted=momentum(b["u"]-a["u"], kept))


def viscous_wall_jump(state, start, d, fluid_l, interface):
    """Return the oriented fluid-solid velocity jump for the viscous stencil."""
    face = np.argwhere(interface)
    axis = 2-d
    side = np.where(fluid_l[tuple(face.T)], 1, -1)
    cell = face.copy()
    cell[:, axis] -= side > 0
    fluid = start[tuple(cell.T)]
    wall = state["wall"]
    ghost = np.broadcast_to(wall, fluid.shape).copy()
    if len(face):
        # The extruded polygon can only have x and y interfaces. The
        # independently computed offset points from the polygon to the cell.
        offset = state["offset"][cell[:, 1], cell[:, 2]]
        dist2 = dot(offset, offset)
        toward = -side*offset[:, d]
        ratio = np.full_like(dist2, np.inf)
        np.divide(dist2, H*toward, out=ratio, where=toward > 0)
        ratio[dist2 == 0] = 0.
        far = cell.copy()
        far[:, axis] -= side
        in_grid = (far[:, axis] >= 0) & (far[:, axis] < start.shape[axis])
        eligible = np.flatnonzero(in_grid & (ratio <= 1.))
        eligible = eligible[state["fluid"][tuple(far[eligible].T)]]
        r = ratio[eligible, None]
        ghost[eligible] += (r-1.)/(1.+r)*(start[tuple(far[eligible].T)]-wall)
    return side[:, None]*(ghost-fluid), dot(fluid-wall, fluid-ghost)


def faces(a, b, start, dt, coupled):
    """Rebuild the explicit transport and independently invert the pressure solve."""
    adv, visc, dq, bare, scale, removed, bulk = [], [], [], [], [], [], []
    width = max(np.linalg.norm(b["x"]-a["x"]), math.sqrt(NU*dt))
    ip_wall, ip_weight = np.zeros(3), np.zeros(3)
    iv_wall, ia_wall = np.zeros(3), np.zeros(3)
    mac, work_weight = 0., 0.
    rates = []
    adv_loss, adv_boundary, visc_loss = 0., 0., 0.
    for d in range(3):
        fluid_l, fluid_r = pair(b["fluid"], d)
        both = fluid_l & fluid_r
        interface = fluid_l ^ fluid_r
        old_l, old_r = pair(a["fluid"], d)
        left, right = pair(start, d)
        g_l, g_r = pair(b["gap"], d)
        p_l, p_r = pair(b["p"], d)
        g = np.minimum(g_l, g_r)
        old_g = np.minimum(*pair(a["gap"], d))
        t = np.minimum(g/width, 1.)
        beta = np.maximum(1.e-12, t*t*(3-2*t)) if coupled else np.ones_like(t)
        inverse = np.maximum(1.e-14, 1./(1.+.5*NU*dt*(np.maximum(1/g_l-1/H, 0.)**2 +
                                                       np.maximum(1/g_r-1/H, 0.)**2)))
        # The Neumann inlet and slip boundaries have no pressure
        # correction. The zero-pressure outlet is half a cell away.
        jump = np.where(both, p_r-p_l, 0.)
        mult = np.ones_like(jump)
        if d == 0:
            jump[:, :, -1] = -p_l[:, :, -1]
            mult[:, :, -1] = 2.
            inverse[:, :, (0, -1)] = 1.
            left[:, :, 0] = 2*INFLOW-right[:, :, 0]
        if d == 1:
            left[:, 0, :, 1] *= -1
            right[:, -1, :, 1] *= -1
        unique = np.ones_like(both, dtype=bool)
        if d == 2:
            unique[-1] = False
        corrected = b["q"][d]
        full = -dt*A/H*mult*jump
        correction = full*inverse
        dq.append(correction)
        bare.append(full)
        ip_wall[d] = dt*A*np.sum(np.where(fluid_r, p_r, -p_l)[interface & unique])
        ip_weight[d] = dt*A*np.sum(((1-inverse)*jump)[unique])
        mac += H/A*np.sum((corrected*correction/mult)[unique])
        work_weight += dt*np.sum(((1-inverse)*corrected*jump)[unique])
        normal = b["wall"][d]
        speed = np.where(old_l & old_r, a["q"][d]/A, .5*(left[..., d]+right[..., d]))
        speed = np.where(both, normal+beta*(speed-normal), normal)
        transported = np.where((speed >= 0)[..., None], left, right)
        transported[~both] = b["wall"]
        if d == 0:
            transported[:, :, 0] = INFLOW
        adv.append((A*speed)[..., None]*transported)
        visc_jump = right-left
        if b["wall_extrapolation"]:
            visc_jump[interface], wall_loss = viscous_wall_jump(b, start, d, fluid_l, interface)
        visc.append((NU*A/H)*visc_jump)
        rates.append(A*speed)
        orientation = (fluid_l.astype(float)-fluid_r.astype(float))*unique
        # Independent discrete kinetic-energy identities for the explicit
        # update. At the wall the transported vector is w regardless of sign.
        internal = unique.copy()
        if d < 2:
            planes = [slice(None)]*3
            planes[2-d] = [0, -1]
            internal[tuple(planes)] = False
        jump2 = dot(right-left, right-left)
        adv_loss -= .5*dt*A*np.sum((np.abs(speed)*jump2)[both & internal])
        adv_boundary += .5*dt*A*np.sum(orientation*speed*jump2)
        exterior = 0.
        if d == 0:
            # Half-cell Dirichlet ghost: |u_g-u_i|^2 = 4|U_in-u_i|^2.
            exterior = .5*np.sum(jump2[:, :, 0])
            adv_boundary -= .125*dt*A*np.sum(jump2[:, :, 0])
        if d == 1:
            # At transverse slip walls only the normal component reflects.
            exterior = .5*np.sum(jump2[:, (0, -1)])
        if b["wall_extrapolation"]:
            interior_loss = np.sum(jump2[both & internal])+np.sum(wall_loss[internal[interface]])
        else:
            interior_loss = np.sum(jump2[(fluid_l | fluid_r) & internal])
        visc_loss -= dt*NU*A/H*(interior_loss+exterior)
        iv_wall += dt*np.sum(orientation[..., None]*visc[-1], axis=(0, 1, 2))
        ia_wall -= dt*np.sum(orientation[..., None]*adv[-1], axis=(0, 1, 2))
        x0, x1 = np.minimum(old_g/H, 1.), np.minimum(g/H, 1.)
        c0, c1 = (s*s*(3-2*s) for s in (x0, x1))
        contraction = np.zeros_like(c0)
        use = both & old_l & old_r & (c1 < c0)
        contraction[use] = 1-c1[use]/c0[use]
        removed.append(contraction*(a["q"][d]-A*a["wall"][d]))
        scale.append(both)
        bulk.append(both & (g >= H))
        require(peak((corrected-A*normal)[interface]) < 1.e-13, "wall penetration")
    du_adv, du_visc = -dt/V*div(adv), dt/V*div(visc)
    predicted = start+du_adv+du_visc
    mask = b["fluid"]
    adv_div = -.5*dt*np.sum((dot(start, start)*div(rates))[mask])
    qstar = [q-c for q, c in zip(b["q"], dq)]
    pre = peak(div(qstar)[b["fluid"]])/V
    require(abs(pre-b["row"]["initial_divergence"]) < 5.e-10, "incorrect preprojection divergence")
    wrong = peak(div(bare)[b["fluid"]]-div(dq)[b["fluid"]])/V
    # Before the implicit mirror trace: carry only the predictor increment
    # and contract the old wall-relative rate on shrinking fluid faces.
    raw, carried = [], []
    err = 0.
    for d in range(3):
        lower, upper = pair(predicted[..., d]-start[..., d], d)
        rate = np.where(scale[d], a["q"][d]+.5*A*(lower+upper), A*b["wall"][d])
        if d == 0:
            rate[:, :, 0] = A
        if d == 1:
            rate[:, (0, -1), :] = 0.
        raw.append(rate)
        carried.append(rate-removed[d])
        err = max(err, peak((qstar[d]-carried[d])[bulk[d]]))
    require(err < 2.e-11, f"bulk predictor discrepancy {err}")
    # Exterior physical tractions and energy fluxes. y walls have zero
    # normal velocity, z is periodic, and the outlet has zero pressure.
    ip_ext = dt*A*np.array([b["p"][:, :, 0].sum(),
                           b["p"][:, 0].sum()-b["p"][:, -1].sum(), 0.])
    ia_ext = dt*(NY*NZ*A*INFLOW-np.sum(a["q"][0][:, :, -1, None]*start[:, :, -1], axis=(0, 1)))
    iv_ext = -dt*visc[0][:, :, 0].sum(axis=(0, 1))
    iv_ext += dt*(visc[1][:, -1]-visc[1][:, 0]).sum(axis=(0, 1))
    wa_ext = .5*dt*(NY*NZ*A-np.sum(a["q"][0][:, :, -1]*dot(start[:, :, -1], start[:, :, -1])))
    wv_ext = dot(iv_ext, INFLOW)
    wp_ext = dot(ip_ext, INFLOW)
    wp_wall = dot(ip_wall, b["wall"])
    wp_div = dt*np.sum((div(b["q"])*b["p"])[b["fluid"]])
    require(abs(mac-wp_div-wp_ext-wp_wall-work_weight) < 1.e-11, "pressure summation by parts")
    diag = dict(outer_adv=ia_ext, outer_visc=iv_ext, outer_p=ip_ext, wall_adv=ia_wall,
                wall_visc=iv_wall, wall_p=ip_wall, mobility=ip_weight, work_outer_adv=wa_ext,
                work_outer_visc=wv_ext, work_outer_p=wp_ext, work_wall_p=wp_wall,
                work_wall_visc=dot(iv_wall, b["wall"]), work_wall_adv=.5*dot(ia_wall, b["wall"]),
                adv_div=adv_div, adv_upwind=adv_loss, adv_boundary=adv_boundary, visc_laplacian=visc_loss,
                work_variable_mobility=work_weight, pressure_div_work=wp_div, pressure_mac=mac,
                pre_div=pre, incorrect_unit_mobility=wrong, bulk_face_error=err)
    return du_adv, du_visc, reconstruct(raw), reconstruct(carried), reconstruct(qstar), diag


def carry_partition(a, b, start, increment, carry):
    """Attribute the signed fluid impulse before contraction and mirror weighting."""
    wall_persistent = np.zeros(3)
    wall_new = np.zeros(3)
    predictor_loss = np.zeros(3)
    boundary = np.zeros(3)
    copies = (slice(None), slice(None), slice(None, -1))
    counts = {name: np.zeros(3, dtype=int) for name in ("persistent_faces", "new_faces", "removed_faces")}
    old_q = reconstruct(a["q"])
    history = momentum(old_q-start, b["fluid"])
    for d, unique in enumerate(copies):
        old_l, old_r = pair(a["fluid"], d)
        new_l, new_r = pair(b["fluid"], d)
        face_slice = tuple(unique if axis == 2-d else slice(None) for axis in range(3))
        old_wall = (old_l ^ old_r)[face_slice]
        new_wall = (new_l ^ new_r)[face_slice]
        old_flux = a["q"][d][face_slice]
        persistent = old_wall & new_wall
        added = new_wall & ~old_wall
        counts["persistent_faces"][d] = np.count_nonzero(persistent)
        counts["new_faces"][d] = np.count_nonzero(added)
        counts["removed_faces"][d] = np.count_nonzero(old_wall & ~new_wall)
        # The staircase face has exactly one fluid cell. Its reconstructed
        # momentum contribution is h/2 times the normal volume rate, with
        # both sides of the body using the same global component sign.
        require(peak(old_flux[persistent]-A*a["wall"][d]) < 1.e-13,
                "accepted flux on retained wall face differs from the old wall speed")
        wall_persistent[d] = .5*V*counts["persistent_faces"][d]*(b["wall"][d]-a["wall"][d])
        wall_new[d] = .5*H*np.sum(A*b["wall"][d]-old_flux[added])

        # Arithmetic average of a predictor increment contributes half of
        # the cell's impulse through each adjustable face. The other half
        # is lost when that face is prescribed (immersed, inlet or slip).
        left, right = pair(increment[..., d], d)
        fluid_increment = np.where(new_l, left, right)[face_slice]
        blocked = np.sum(fluid_increment[new_wall])
        if d == 0:
            boundary[d] = -.5*V*np.sum(increment[:, :, 0, d])
        if d == 1:
            boundary[d] = -.5*V*np.sum(increment[:, (0, -1), :, d])
        predictor_loss[d] = -.5*V*blocked+boundary[d]

    remainder = carry-wall_persistent-wall_new
    error = peak(remainder-history-predictor_loss)
    require(error < 2.e-11, f"constraint-face carry partition differs by {error}")
    return dict(fixed_mask=bool(np.array_equal(a["fluid"], b["fluid"])), **counts,
                persistent_wall_impulse=wall_persistent, new_wall_impulse=wall_new,
                remainder=remainder, projected_old_face_history=history,
                predictor_stencil_loss=predictor_loss, boundary_impulse=boundary, closure=error)


def direct_budget(row, checkpoints, previous, mask, stages, momentum_defect, capacity):
    if not row.get(RECORDED):
        return None
    observed = {name: np.array(vector(row, "momentum_"+name)) for name in STAGE_FIELDS}
    reference = {name: momentum(u, mask) for name, u in zip(STAGE_FIELDS, checkpoints)}
    differences = {name: observed[name]-reference[name] for name in STAGE_FIELDS}
    for name, difference in differences.items():
        require(peak(difference) < 2.e-11,
                f"step {row['step']}: direct {name} momentum differs from independent audit by {difference}")
    impulses = {"remap": observed["start"]-previous}
    impulses.update({name: observed[after]-observed[before]
                     for name, before, after in zip(("predict", "carry", "contract", "implicit", "project"),
                                                    STAGE_FIELDS, STAGE_FIELDS[1:])})
    for name, impulse in impulses.items():
        require(peak(impulse-stages[name]["impulse"]) < 5.e-11,
                f"step {row['step']}: direct {name} impulse differs from independent audit")
    # The accepted-state check above independently tests parity with the
    # checkpoint. Preserve full surface force and exterior input as measured.
    direct_defect = momentum_defect+differences["projected"]
    return dict(momentum=observed, difference_from_checkpoint_audit=differences, impulse=impulses,
                momentum_after_capacity=direct_defect-capacity)


def check_reaction(row, dt, reference, delta_m, outer, capacity, wall):
    """Compare the reported impulse and its attribution to the checkpoint ledger."""
    observed = {name: np.array(vector(row, "reaction_"+name)) for name in REACTION_FIELDS}
    body_impulse = dt*observed["force"]
    differences = {name: observed[name]-expected for name, expected in reference.items()}
    interface = ("transport", "pressure", "constraint", "geometry")
    reference_body_impulse = -sum(reference[name] for name in interface)
    differences["body_impulse"] = body_impulse-reference_body_impulse
    # Use the independently reconstructed external boundary loss for closure.
    balance = delta_m-outer-capacity-reference["boundary"]+body_impulse
    partition = body_impulse+sum(observed[name] for name in interface)
    errors = {name: peak(value) for name, value in differences.items()}
    errors.update(global_balance=peak(balance), reported_partition=peak(partition))
    for name, value in errors.items():
        require(value < IMPULSE_TOLERANCE,
                f"step {row['step']}: reaction {name} differs by {value:.17g}")
    return dict(observed=observed, reference_impulse=reference,
                body_impulse=body_impulse, reference_body_impulse=reference_body_impulse,
                impulse_error=differences, global_balance=balance, reported_partition=partition,
                max_abs_impulse_error=errors, work_on_body=dot(body_impulse, wall),
                power_on_body=dot(observed["force"], wall))


def check_reaction_tampering(row, dt, reference, delta_m, outer, capacity, wall):
    """Reject bad records even when force and the reported partition agree."""
    # Each mutation preserves the sum of the reported wall impulses plus
    # dt*force. A partition-only check would accept both CSV records.
    transfer = 1000*IMPULSE_TOLERANCE
    for changes, expected in (
        ({"reaction_pressure_y": transfer, "reaction_constraint_y": -transfer}, "pressure"),
        ({"reaction_transport_x": transfer, "reaction_force_x": -transfer/dt}, "transport"),
    ):
        altered = row.copy()
        for key, offset in changes.items():
            altered[key] += offset
        try:
            check_reaction(altered, dt, reference, delta_m, outer, capacity, wall)
        except ValueError as error:
            require(f"reaction {expected} differs" in str(error), f"unexpected tamper rejection: {error}")
        else:
            raise ValueError(f"reaction audit accepted tampered {expected} impulse")
    return True


def step(a, b, coupled, tamper=False):
    require(a["wall_extrapolation"] == b["wall_extrapolation"], "wall extrapolation changed within a trajectory")
    n = int(b["row"]["step"])
    dt = b["row"]["time"]-a["row"]["time"]
    mask = b["fluid"]
    start, change = remap(a, b, coupled)
    da, dv, raw, carried, star, face = faces(a, b, start, dt, coupled)
    pred = start+da+dv
    du = b["u"]-star
    delta_m = momentum(b["u"], mask)-momentum(a["u"], a["fluid"])
    delta_k = kinetic(b["u"], mask)-kinetic(a["u"], a["fluid"])
    stages = {}
    for name, prev, after in (("remap", a["u"], start), ("predict", start, pred),
                              ("carry", pred, raw), ("contract", raw, carried),
                              ("implicit", carried, star), ("project", star, b["u"])):
        before = a["fluid"] if name == "remap" else mask
        stages[name] = dict(impulse=momentum(after, mask)-momentum(prev, before),
                            kinetic=kinetic(after, mask)-kinetic(prev, before))
    ip = stages["project"]["impulse"]
    pressure_loss = .5*V*np.sum(dot(du[mask], du[mask]))
    work_center = V*np.sum(dot(b["u"][mask], du[mask]))
    require(peak(ip-face["outer_p"]-face["wall_p"]-face["mobility"]) < 2.e-11,
            "pressure impulse mismatch")
    require(abs(stages["project"]["kinetic"]-work_center+pressure_loss) < 2.e-11,
            "pressure energy mismatch")
    require(peak(momentum(da, mask)-face["outer_adv"]-face["wall_adv"]) < 2.e-11,
            "internal advection does not cancel")
    require(peak(momentum(dv, mask)-face["outer_visc"]-face["wall_visc"]) < 2.e-11,
            "internal diffusion does not cancel")
    require(peak(change["switched_accepted"]+change["persistent_accepted"]-delta_m) < 2.e-11,
            "mask impulse mismatch")
    mid = .5*(pred+start)
    adv_k, visc_k = (V*np.sum(dot(mid[mask], increment[mask])) for increment in (da, dv))
    require(abs(adv_k+visc_k-stages["predict"]["kinetic"]) < 2.e-11, "predictor energy")
    time_k = .5*V*np.sum(dot((da+dv)[mask], (da+dv)[mask]))
    require(abs(adv_k+visc_k-time_k-sum(face[key] for key in (
        "work_outer_adv", "work_wall_adv", "adv_div", "adv_upwind", "adv_boundary",
        "work_outer_visc", "work_wall_visc", "visc_laplacian"))) < 2.e-11, "transport work")
    # End-point force is on the body. A second estimate uses trapezoidal
    # force and actual travel, which need not vanish at a reversal.
    wall = b["wall"]
    fp, fv = b["pressure"], b["viscous"]
    wb_p, wb_v = dt*dot(fp, wall), dt*dot(fv, wall)
    trapezoid = .5*dot(a["pressure"]+a["viscous"]+fp+fv, b["x"]-a["x"])
    outer = face["outer_adv"]+face["outer_visc"]+face["outer_p"]
    boundary_work = face["work_outer_adv"]+face["work_outer_visc"]+face["work_outer_p"]
    mismatch = delta_m-outer+dt*(fp+fv)
    excess_k = delta_k-boundary_work+wb_p+wb_v
    parts = dict(capacity=change["capacity"], remap=change["remap_excess"],
                 wall_adv=face["wall_adv"], viscous=face["wall_visc"]+dt*fv,
                 pressure=face["wall_p"]+dt*fp, mobility=face["mobility"])
    energy = dict(capacity=change["cap_energy"], remap=stages["remap"]["kinetic"]-change["cap_energy"],
                  wall_adv=face["work_wall_adv"], viscous=face["work_wall_visc"]+wb_v,
                  adv_upwind=face["adv_upwind"], adv_div=face["adv_div"], adv_boundary=face["adv_boundary"],
                  visc_laplacian=face["visc_laplacian"], explicit_time=time_k,
                  pressure=face["work_wall_p"]+wb_p, mobility=face["work_variable_mobility"],
                  pressure_div=face["pressure_div_work"], center_minus_face=work_center-face["pressure_mac"],
                  projection_damping=-pressure_loss)
    for stage in ("carry", "contract", "implicit"):
        parts[stage] = stages[stage]["impulse"]
        energy[stage] = stages[stage]["kinetic"]
    closure_m = peak(mismatch-sum(parts.values()))
    closure_k = abs(excess_k-math.fsum(energy.values()))
    require(max(closure_m, closure_k) < 5.e-11, "incomplete diagnostic partition")
    report = dict(step=n, dt=dt, wall_extrapolation=b["wall_extrapolation"], mask=change, operators=face, stages=stages, delta_m=delta_m, delta_k=delta_k,
                  pressure_force=fp, viscous_force=fv, pressure_work_on_body=wb_p, viscous_work_on_body=wb_v,
                  body_work_trapezoid=trapezoid, wall_end=wall, momentum_defect=mismatch, energy_remainder=excess_k,
                  momentum_after_capacity=mismatch-change["capacity"],
                  energy_after_capacity=excess_k-change["cap_energy"],
                  impulse_parts=parts, work_parts=energy, bookkeeping_m=closure_m, bookkeeping_k=closure_k)
    report["carry_partition"] = carry_partition(a, b, start, da+dv, stages["carry"]["impulse"])
    report["surface_body_impulse"] = dt*(fp+fv)
    if b["row"].get(REACTION_FLAG):
        split = report["carry_partition"]
        history = split["projected_old_face_history"]
        boundary = split["boundary_impulse"]
        reference = dict(transport=face["wall_adv"]+face["wall_visc"],
                         pressure=face["wall_p"]+face["mobility"],
                         geometry=change["remap_excess"]+history,
                         boundary=boundary,
                         constraint=parts["carry"]+parts["contract"]+parts["implicit"]-history-boundary)
        report["reaction"] = check_reaction(b["row"], dt, reference, delta_m, outer, change["capacity"], wall)
        # Compare both candidate loads with and without the same exterior trace loss.
        report["surface_after_boundary"] = report["momentum_after_capacity"]-boundary
        report["reaction_after_capacity"] = delta_m-outer-change["capacity"]+report["reaction"]["body_impulse"]
        if tamper:
            report["reaction"]["tampering_rejected"] = check_reaction_tampering(
                b["row"], dt, reference, delta_m, outer, change["capacity"], wall)
        report["reaction"]["work_trapezoid"] = (
            .5*dot(np.array(vector(a["row"], "reaction_force"))+report["reaction"]["observed"]["force"],
                   b["x"]-a["x"]) if a["row"].get(REACTION_FLAG) else None)
    direct = direct_budget(b["row"], (start, pred, raw, carried, star, b["u"]),
                           momentum(a["u"], a["fluid"]), mask, stages, mismatch, change["capacity"])
    if direct is not None:
        report["direct_momentum"] = direct
    return report


def flatten(item, prefix=""):
    out = {}
    for key, value in item.items():
        label = prefix+key
        if isinstance(value, dict):
            out.update(flatten(value, label+"_"))
        elif isinstance(value, np.ndarray) and value.ndim:
            for d, number in zip("xyz", value):
                out[label+"_"+d] = number
        else:
            out[label] = value
    return out


MODES = ("mirror", "coupled")
BRANCH = ("low", "high")


def launch_cases(args, folder, steps):
    """Generate only checkpoints and CSV rows for the two controls."""
    launcher = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    for mode in MODES:
        path = folder/mode
        path.mkdir(parents=True)
        run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], path, "mesh")
        for name, sign in zip(BRANCH, (-1, 1)):
            case = path/name
            case.mkdir()
            amplitude = first_transition()+sign*EPS
            command = launcher+[str(args.exe.resolve()), str(CASES/"oscillating_cylinder.in"),
                                "ibm.surface=../cylinder.ucd", "ibm.mirror_remap=1", "ibm.momentum_budget=1",
                                "ibm.interface_reaction=1",
                                f"ibm.dt={PERIOD/steps}", f"ibm.motion_amplitude=0 {amplitude} 0"]
            if mode == "coupled":
                command.append("ibm.open_sweep=1")
            if args.wall_extrapolation:
                command.append("ibm.wall_extrapolation=1")
            for n in range(steps//4-2, steps//4+2):
                options = [f"ibm.steps={n}", f"ibm.output={n}.csv", f"ibm.checkpoint={n}.chk"]
                if n > steps//4-2:
                    options.append(f"ibm.restart={n-1}.chk")
                run(command+options, case, str(n))


def threshold_states(path, mode, branch, steps, require_reaction):
    ids = sorted(int(file.stem) for file in path.glob("*.csv") if file.stem.isdigit())
    require(ids == list(range(steps//4-2, steps//4+2)), f"wrong threshold history in {path}")
    history, states = [], []
    for n in ids:
        history += budget_rows(path/f"{n}.csv", COLUMNS, require_reaction)
        require([r["step"] for r in history] == list(range(n+1)), "incomplete accepted trajectory")
        states.append(load(path/f"{n}.chk", history[-1], mode == "coupled"))
    amplitude = first_transition()+(EPS if branch == "high" else -EPS)
    changes = verify_motion(history, steps, amplitude)
    require([n for n, move in enumerate(changes) if move] ==
            ([steps//4, steps//4+1] if branch == "high" else []), "unexpected first switch")
    return states


def check_uniform(report, new):
    n = report["step"]
    if "direct_momentum" in report:
        direct = report["direct_momentum"]
        previous = V*new["fluid"].sum()*INFLOW
        require(max(peak(value-previous) for value in direct["momentum"].values()) < 1.e-11 and
                peak(direct["momentum_after_capacity"]) < 1.e-11, "nonzero directly recorded co-motion budget")
    if "reaction" in report:
        reaction = report["reaction"]
        require(max(peak(reaction["body_impulse"]), abs(reaction["work_on_body"])) < 1.e-11,
                "nonzero comoving reaction impulse or work")
    net = {1: 0, 2: 0, 3: 16, 4: -16}[n]
    c = report["mask"]
    require(c["revealed"]-c["covered"] == net and c["revealed"]+c["covered"] > 0,
            "co-motion skipped the prescribed mask changes")
    require(peak(new["u"]-INFLOW) < 1.e-12 and peak(new["p"]) < 1.e-12 and
            peak(new["wall"]-INFLOW) < 1.e-14, "uniform perturbation")
    require(peak(c["capacity"]-net*V*INFLOW) < 1.e-14 and
            abs(c["cap_energy"]-.5*net*V) < 1.e-14, "incorrect moving capacity")
    if net:
        # Negative control. Omitting the changing binary capacity must
        # leave measurable, sign-sensitive changes in BOTH invariants.
        require(abs(report["momentum_defect"][0]-net*V) < 1.e-11 and
                abs(report["energy_remainder"]-.5*net*V) < 1.e-11,
                "inactive omitted-capacity control")
    require(max(peak(report["momentum_after_capacity"]), abs(report["energy_after_capacity"]),
                peak(report["pressure_force"]), peak(report["viscous_force"]),
                abs(report["body_work_trapezoid"]),
                max(peak(item["impulse"]) for name, item in report["stages"].items() if name != "remap"),
                max(abs(item["kinetic"]) for name, item in report["stages"].items() if name != "remap"))
            < 1.e-11, "nonzero comoving impulse or work after capacity")


def compare(records, steps):
    """Compare the two crossing steps against the unswitched trajectory."""
    data = {(r["mode"], r["branch"], r["step"]): r for r in records}
    def rates(r):
        dt = r["dt"]
        imp = r["impulse_parts"]
        result = dict(momentum_y=r["momentum_after_capacity"][1]/dt,
                      energy=r["energy_after_capacity"]/dt,
                      pressure_y=imp["pressure"][1]/dt, mobility_y=imp["mobility"][1]/dt,
                      pressure_total_y=(imp["pressure"][1]+imp["mobility"][1])/dt,
                      body_work=(r["pressure_work_on_body"]+r["viscous_work_on_body"])/dt,
                      trapezoid=r["body_work_trapezoid"]/dt,
                      surface_force_y=r["surface_body_impulse"][1]/dt)
        split = r["carry_partition"]
        result["carry_y"] = imp["carry"][1]/dt
        for name in ("persistent_wall_impulse", "new_wall_impulse", "remainder",
                     "projected_old_face_history", "predictor_stencil_loss"):
            result[f"carry_{name}_y"] = split[name][1]/dt
        if include_reaction:
            reaction = r["reaction"]
            result.update(reaction_force_y=reaction["observed"]["force"][1],
                          reaction_power=reaction["power_on_body"],
                          boundary_y=split["boundary_impulse"][1]/dt,
                          surface_after_boundary_y=r["surface_after_boundary"][1]/dt,
                          reaction_after_capacity_y=r["reaction_after_capacity"][1]/dt,
                          reaction_closure_y=reaction["global_balance"][1]/dt)
        if include_reaction_trapezoid:
            result["reaction_trapezoid_power"] = r["reaction"]["work_trapezoid"]/dt
        if include_direct:
            direct = r["direct_momentum"]
            result["direct_momentum_y"] = direct["momentum_after_capacity"][1]/dt
            for name, impulse in direct["impulse"].items():
                result[f"direct_{name}_y"] = impulse[1]/dt
        return result
    include_reaction = all("reaction" in r for r in data.values() if r["branch"] != "uniform")
    include_reaction_trapezoid = include_reaction and all(
        r["reaction"]["work_trapezoid"] is not None for r in data.values() if r["branch"] != "uniform")
    include_direct = all("direct_momentum" in r for r in data.values() if r["branch"] != "uniform")
    summary = {}
    for mode in MODES:
        summary[mode] = []
        for n in range(steps//4-1, steps//4+2):
            low, high = [rates(data[mode, branch, n]) for branch in BRANCH]
            diff = {name: high[name]-low[name] for name in low}
            summary[mode].append(dict(step=n, low=low, high=high, high_minus_low=diff))
            print(mode, "step", n, "high-minus-low rates", diff, flush=True)
    for key in ("momentum_y", "energy", "pressure_y", "mobility_y"):
        def jump(mode):
            return max(abs(step["high_minus_low"][key]) for step in summary[mode][1:])
        require(jump("coupled") < .1*jump("mirror"), f"large crossing sensitivity of {key}")
    return summary


def audit(args, out):
    fields = args.fields
    if args.exe:
        steps = args.steps or 64
        fields = out/"fields"
        launch_cases(args, fields, steps)
    else:
        ids = sorted(int(p.stem) for p in (fields/"mirror"/"high").glob("*.csv") if p.stem.isdigit())
        require(ids in (list(range(14, 18)), list(range(30, 34))), "need full 64 or 128 sweep fields")
        steps = 4*ids[2]
        require(args.steps in (None, steps), "requested steps do not match checkpoint interval")
    control = args.control
    if args.control_exe:
        control = out/"control"
        control.mkdir()
        mesh = (fields/"coupled"/"cylinder.ucd").resolve()
        run([str(args.control_exe.resolve()), f"control.surface={mesh}"], control, "comoving")
    uniform = budget_rows(control/"control.csv", CONTROL_COLUMNS, args.require_reaction or bool(args.control_exe))
    require(len(uniform) in ((10,) if args.control_exe else (6, 10)), "incomplete co-motion control")
    if len(uniform) == 6:
        print("Replaying integer displacements only. Half-cell capacity controls were not recorded.", flush=True)
    records = []
    for mode in MODES:
        coupled = mode == "coupled"
        for branch in ("uniform", *BRANCH):
            if branch == "uniform":
                data = [row for row in uniform if row["mode"] == mode]
                require([row["step"] for row in data] == list(range(len(uniform)//2)),
                        "invalid co-motion sequence")
                states = [load(control/f"{mode}{i}.chk", row, coupled) for i, row in enumerate(data)]
            else:
                states = threshold_states(fields/mode/branch, mode, branch, steps,
                                          args.require_reaction or bool(args.exe))
            expected_wall = False if branch == "uniform" else (
                args.wall_extrapolation if args.exe or args.wall_extrapolation else None)
            if expected_wall is not None:
                require(all(state["wall_extrapolation"] == expected_wall for state in states),
                        f"wrong wall extrapolation marker at {mode}/{branch}")
            for old, new in zip(states, states[1:]):
                tamper = coupled and branch == "high" and new["row"]["step"] == steps//4
                report = step(old, new, coupled, tamper=tamper)
                if args.require_direct or (args.control_exe if branch == "uniform" else args.exe):
                    require("direct_momentum" in report, f"missing direct budget at {mode}/{branch}/{report['step']}")
                if branch == "uniform":
                    check_uniform(report, new)
                else:
                    require(report["operators"]["incorrect_unit_mobility"] > 1.e-8, "inactive pressure control")
                report.update(mode=mode, branch=branch)
                records.append(report)
                print(mode, branch, report["step"], "Jy", report["momentum_defect"][1],
                      "Jx_capacity", report["mask"]["capacity"][0], "dK-W", report["energy_remainder"],
                      "checks", report["bookkeeping_m"], report["bookkeeping_k"], flush=True)
    summary = compare(records, steps)
    reaction_records = [record for record in records if "reaction" in record]
    worst = {}
    if reaction_records:
        for term in reaction_records[0]["reaction"]["max_abs_impulse_error"]:
            record = max(reaction_records, key=lambda r: r["reaction"]["max_abs_impulse_error"][term])
            worst[term] = dict(error=record["reaction"]["max_abs_impulse_error"][term],
                               mode=record["mode"], branch=record["branch"], step=record["step"])
    pairs = {}
    for mode, entries in summary.items():
        pair = [entry["high_minus_low"] for entry in entries[1:]]
        keys = ("surface_force_y", "reaction_force_y", "body_work", "reaction_power")
        dt = PERIOD/steps
        pairs[mode] = {key: dict(peak=max(abs(r[key]) for r in pair),
                                signed_integral=dt*sum(r[key] for r in pair),
                                absolute_integral=dt*sum(abs(r[key]) for r in pair))
                       for key in keys if all(key in r for r in pair)}
    rates = dict(steps=steps, modes=summary, reversal_pair=pairs, reaction_worst=worst)
    for label, result in (("budget", records), ("rates", rates)):
        (out/f"{label}.json").write_text(json.dumps(result, indent=2, allow_nan=False,
                                                    default=lambda x: x.tolist())+"\n")
    flat = [flatten(r) for r in records]
    with (out/"budget.csv").open("x", newline="") as stream:
        columns = list(dict.fromkeys(key for row in flat for key in row))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(flat)
    print("Finished", len(records), "physical step budgets", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fields", type=Path, help="non-quick open_sweep_audit.py working directory")
    source.add_argument("--exe", type=Path, help="avwis_ibm_flow executable")
    seed = parser.add_mutually_exclusive_group(required=True)
    seed.add_argument("--control", type=Path, help="existing co-motion checkpoints and CSV")
    seed.add_argument("--control-exe", type=Path, help="serial avwis_ibm_step_budget executable")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--work", type=Path, help="new permanent working directory")
    destination.add_argument("--work-root", type=Path, help="parent of a temporary working directory")
    parser.add_argument("--steps", type=int, choices=(64, 128))
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--require-direct", action="store_true", help="require recorded momenta in all input CSVs")
    parser.add_argument("--require-reaction", action="store_true", help="require reaction records in all inputs")
    parser.add_argument("--wall-extrapolation", action="store_true",
                        help="enable extrapolation for threshold runs or require it in archived threshold fields")
    args = parser.parse_args()
    if args.ranks < 1 or (args.fields and args.ranks != 1):
        parser.error("use positive --ranks only with --exe")
    if args.work:
        args.work.mkdir(parents=True)
        audit(args, args.work.resolve())
    else:
        with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as directory:
            audit(args, Path(directory))
