"""Independent physics and convergence audit for a full-channel report."""

import math

import numpy as np

from audit import require
from bump_channel import adjacent, signed_net_flux
from bump_channel_full_state import (
    FULL_NASA, INFLOW, KINEMATIC_ROUNDOFF, LIMITS, VISCOSITY, checksum, dot, full_initial_fields,
    kinetic_energy, linf, read_report, read_snapshot, recover_velocity, staged_flux, write_json,
)

def snapshot_physics(u, p, flux, geometry, outlet):
    areas, volume = geometry.areas, geometry.volume
    section = flux[2].sum(axis=(1, 2))
    open_area = np.linalg.norm(areas[2][[0, -1]], axis=-1)
    p_in = float(np.average(p[0], weights=open_area[0]))
    p_out = float(np.average(p[-1], weights=open_area[1]))
    p_outface = p[-1] if outlet == "type4" else 0.0
    p_gauge = p_out if outlet == "type4" else 0.0
    wall_area = areas[1][:, [0, -1]].copy()
    wall_area[:, 0] *= -1
    wall_size = np.linalg.norm(wall_area, axis=-1)
    normal = wall_area / wall_size[..., None]
    offset = geometry.face_centers[1][:, [0, -1]] - geometry.centers[:, [0, -1]]
    distance = dot(offset, normal)
    require(np.min(distance) > 0, "wall-normal center-to-face distance must be positive")
    normal_derivative = -u[:, [0, -1]] / distance[..., None]
    traction = VISCOSITY * (normal_derivative + normal * dot(normal_derivative, normal)[..., None])
    viscous_force = np.einsum("ksic,ksi->sc", traction, wall_size)
    shear_force = np.einsum("ksic,ksi->sc", traction - normal * dot(traction, normal)[..., None], wall_size)
    wall_pressure_force = -np.einsum("ksi,ksic->sc", p[:, [0, -1]] - p_gauge, wall_area)
    profile = []
    for z in (-0.25, 0.75, 1.25, 2.25):
        centers = geometry.centers
        z_line = centers[..., 2]
        require(np.all(np.diff(z_line, axis=0) > 0), "expected monotonic streamwise cell centers")
        # Sample each wall/span line at the same physical streamwise position.
        hi = np.sum(z_line < z, axis=0)
        j, i = np.indices(hi.shape)
        lo = hi - 1
        fraction = (z - z_line[lo, j, i]) / (z_line[hi, j, i] - z_line[lo, j, i])
        location = centers[lo, j, i] + fraction[..., None] * (centers[hi, j, i] - centers[lo, j, i])
        velocity = u[lo, j, i] + fraction[..., None] * (u[hi, j, i] - u[lo, j, i])
        pressure = p[lo, j, i] + fraction * (p[hi, j, i] - p[lo, j, i])
        profile.append({"streamwise_coordinate": z, "mean_span_y": location[..., 1].mean(axis=1).tolist(),
                        "mean_span_velocity": velocity.mean(axis=1).tolist(),
                        "mean_span_pressure_relative_to_outlet": (pressure.mean(axis=1) - p_gauge).tolist()})
    return {
        "kinetic_energy": kinetic_energy(u, volume), "section_flux": section.tolist(),
        "max_section_flux_error": linf(section - INFLOW),
        "inlet_face_flux_linf_error": linf(flux[2][0] - areas[2][0, ..., 2]),
        "wall_flux_linf": linf(flux[1][:, [0, -1]]),
        "periodic_seam_flux_linf": linf(flux[0][..., -1] - flux[0][..., 0]),
        "divergence_linf": linf(signed_net_flux(flux) / volume),
        "inlet_pressure": p_in, "outlet_pressure": p_out, "pressure_drop": p_in - p_out,
        "outlet_face_pressure_model": "zero Dirichlet" if outlet == "fixed-pressure" else "adjacent cell",
        "outlet_backflow": float(np.minimum(flux[2][-1], 0).sum()),
        "wall_viscous_force": viscous_force.tolist(), "wall_shear_force": shear_force.tolist(),
        "wall_pressure_force": wall_pressure_force.tolist(),
        "wall_area": wall_size.sum(axis=(0, 2)).tolist(), "bump_profiles": profile,
        "open_pressure_power_estimate": float(np.sum((p[0] - p_gauge) * flux[2][0]) -
                                             np.sum((p_outface - p_gauge) * flux[2][-1])),
    }


def approximate_energy_budget(before, after, geometry, dt, outlet):
    old_u, _, old_flux, _ = before
    new_u, p, new_flux, _ = after
    u = 0.5 * (old_u + new_u)
    flux = [0.5 * (old + new) for old, new in zip(old_flux, new_flux)]
    volume, areas = geometry.volume, geometry.areas
    inlet_u = np.zeros_like(u[0])
    inlet_u[..., 2] = 1
    seam_u = 0.5 * (u[..., :1, :] + u[..., -1:, :])
    wall_u = np.zeros_like(u[:, :1])
    boundaries = ((seam_u, seam_u), (wall_u, wall_u), (inlet_u[None], u[-1:]))
    integrated_gradient = np.zeros((*u.shape, 3))
    for d, (low, high) in enumerate(boundaries):
        faces = np.concatenate((low, 0.5 * (adjacent(u, d, False) + adjacent(u, d, True)), high),
                               axis=2-d)
        integrated_gradient += np.diff(faces[..., :, None] * areas[d][..., None, :], axis=2-d)
    gradient = integrated_gradient / volume[..., None, None]
    strain = 0.5 * (gradient + gradient.swapaxes(-1, -2))
    dissipation = float(2 * VISCOSITY * np.sum(strain**2 * volume[..., None, None]))
    influx = float(0.5 * np.sum(flux[2][0] - dot(u[-1], u[-1]) * flux[2][-1]))
    out_p = p[-1] if outlet == "type4" else 0
    pressure_work = float(np.sum(p[0] * flux[2][0]) - np.sum(out_p * flux[2][-1]))
    inlet_stress = 2 * VISCOSITY * np.einsum("...ij,...j->...i", strain[0], -areas[2][0])
    viscous_work = float(dot(inlet_stress, inlet_u).sum())
    measured = (kinetic_energy(new_u, volume) - kinetic_energy(old_u, volume)) / dt
    estimate = influx + pressure_work + viscous_work - dissipation
    return {
        "measured_kinetic_energy_rate": measured, "advective_net_influx": influx,
        "estimated_open_pressure_power": pressure_work, "estimated_inlet_viscous_power": viscous_work,
        "estimated_viscous_dissipation": dissipation, "estimated_kinetic_energy_rate": estimate,
        "measured_minus_estimated_rate": measured - estimate,
    }




def kinematic_increment(before, after, geometry):
    """Check the face recovery and midpoint product identities on a snapshot pair."""
    old_u, _, old_flux, _ = before
    new_u, _, new_flux, _ = after
    delta = [new - old for old, new in zip(old_flux, new_flux)]
    boundary = [np.zeros_like(values) for values in delta]
    # J walls and K inlet/outlet are the physical faces. Both stored I faces
    # at the periodic seam remain in the interior contribution.
    boundary[1][:, [0, -1]] = delta[1][:, [0, -1]]
    boundary[2][[0, -1]] = delta[2][[0, -1]]
    interior = [values - faces for values, faces in zip(delta, boundary)]
    velocity_changes = [recover_velocity(faces, geometry.areas) for faces in (delta, interior, boundary)]

    volume = geometry.volume
    midpoint = 0.5 * (old_u + new_u)
    speed = np.maximum(1.0, np.maximum(np.max(np.abs(old_u), axis=-1), np.max(np.abs(new_u), axis=-1)))
    quantities = (
        ("linear_momentum", volume[..., None] * (new_u - old_u),
         [volume[..., None] * change for change in velocity_changes], (volume * speed)[..., None]),
        ("kinetic_energy", 0.5 * volume * (dot(new_u, new_u) - dot(old_u, old_u)),
         [volume * dot(midpoint, change) for change in velocity_changes], volume * speed**2),
    )
    diagnostics = {}
    for name, actual, (recovered, internal, physical), scale in quantities:
        cell_error = recovered - actual
        cell_split_error = internal + physical - recovered
        actual_sum, recovered_sum, internal_sum, physical_sum = (
            values.sum(axis=(0, 1, 2)) for values in (actual, recovered, internal, physical)
        )
        global_error = recovered_sum - actual_sum
        global_split_error = internal_sum + physical_sum - recovered_sum
        cell_tolerance = KINEMATIC_ROUNDOFF * scale
        global_tolerance = cell_tolerance.sum(axis=(0, 1, 2))
        require(np.all(np.abs(cell_error) <= cell_tolerance) and
                np.all(np.abs(cell_split_error) <= cell_tolerance) and
                np.all(np.abs(global_error) <= global_tolerance) and
                np.all(np.abs(global_split_error) <= global_tolerance),
                f"snapshot increments violate the {name} kinematic identity")
        diagnostics[name] = {
            "actual": actual_sum.tolist(), "recovered": recovered_sum.tolist(),
            "interior_faces": internal_sum.tolist(), "physical_boundary_faces": physical_sum.tolist(),
            "cell_linf_error": linf(cell_error), "global_linf_error": linf(global_error),
            "cell_split_linf_error": linf(cell_split_error), "global_split_linf_error": linf(global_split_error),
        }
    return diagnostics




def vwis_pressure_coefficients(geometry):
    """Rebuild the legacy face-centroid pressure weights in index coordinates."""
    coefficients = []
    for direction, centers in enumerate(geometry.face_centers):
        basis = [np.gradient(centers, axis=2-d) for d in range(3)]
        if direction == 0:
            period = centers[:, :, -1] - centers[:, :, 0]
            seam = 0.5 * (centers[:, :, 1] - centers[:, :, -2] + period)
            basis[0][:, :, 0] = seam
            basis[0][:, :, -1] = seam
        area = np.cross(basis[(direction+1) % 3], basis[(direction+2) % 3])
        coefficients.append(np.linalg.solve(np.stack(basis, axis=-1), area[..., None])[..., 0])
    return coefficients


def independent_pressure_work(old_u, new_u, pressure, geometry, coefficients, outlet):
    """Apply the mapped pressure flux and evaluate its midpoint work per unit density."""
    incremental = outlet == "type4"
    edge_order = 1 if incremental else 2
    cell_derivatives = (
        0.5 * (np.roll(pressure, -1, axis=2) - np.roll(pressure, 1, axis=2)),
        np.gradient(pressure, axis=1, edge_order=edge_order),
        np.gradient(pressure, axis=0, edge_order=edge_order),
    )

    def neighbor_cells(values, direction):
        if direction == 0:
            left = np.concatenate((values[:, :, -1:], values), axis=2)
            right = np.concatenate((values, values[:, :, :1]), axis=2)
            return left, right
        return adjacent(values, direction, False), adjacent(values, direction, True)

    flux = []
    for direction, weights in enumerate(coefficients):
        axis = 2 - direction
        interior = [slice(None)] * 3
        if direction:
            interior[axis] = slice(1, -1)
        interior = tuple(interior)
        q = weights[interior]
        left, right = neighbor_cells(pressure, direction)
        gradient = q[..., direction] * (right - left)
        for tangent, slope in enumerate(cell_derivatives):
            if tangent != direction:
                low, high = neighbor_cells(slope, direction)
                gradient += 0.5 * q[..., tangent] * (low + high)
        # The unforced momentum predictor retains prescribed inlet and wall
        # fluxes, giving homogeneous Neumann data on low K and both J faces.
        normal = np.zeros(weights.shape[:-1])
        normal[interior] = gradient
        if direction == 2 and not incremental:
            # VWiS uses the one-sided normal gradient at the zero-pressure exit.
            normal[-1] = weights[-1, ..., 2] * (-9 * pressure[-1] + pressure[-2]) / 3
        flux.append(normal)
    pressure_rate = -recover_velocity(flux, geometry.areas)
    cell_work = 0.5 * geometry.volume[..., None] * (old_u + new_u) * pressure_rate
    return float(cell_work.sum()), float(np.abs(cell_work).sum())


def discrete_work_sample(row, scheduled, outlet, cell_count):
    """Validate the sampled discrete power split and its solver-defect bounds."""
    step = row["step"]
    work = row.get("work")
    require((work is not None) == scheduled, f"step {step}: discrete work schedule disagrees with report")
    if not scheduled:
        return None

    powers = ("kinetic_power", "convective_power", "viscous_power", "pressure_power", "outlet_repair_power")
    keys = (*powers, "power_residual", "face_equation_defect_linf", "face_equation_defect_limit",
            "power_residual_limit", "face_roundoff_scale", "face_defect_power", "face_defect_power_absolute_sum",
            "power_roundoff_scale", "power_roundoff_limit")
    require(isinstance(work, dict) and all(key in work for key in keys),
            f"step {step}: incomplete discrete work sample")
    require(all(type(work.get(key)) in (int, float) and math.isfinite(work[key]) for key in keys),
            f"step {step}: nonfinite or missing discrete work values")
    defect = work["face_equation_defect_linf"]
    face_limit = work["face_equation_defect_limit"]
    solver_defect = row["momentum_defect"]
    require(0 <= defect <= face_limit and solver_defect <= face_limit <= solver_defect + 1e-12,
            f"step {step}: discrete work face defect exceeds the accepted solver defect and roundoff bound")
    power_terms = [work[key] for key in powers]
    residual = work["power_residual"]
    power_limit = work["power_residual_limit"]
    summation_roundoff = KINEMATIC_ROUNDOFF * max(1.0, math.fsum(abs(value) for value in power_terms))
    require(abs(residual) <= power_limit, f"step {step}: discrete work residual exceeds its limit")
    require(abs(residual - math.fsum([power_terms[0], *(-value for value in power_terms[1:])]))
            <= summation_roundoff, f"step {step}: discrete work terms do not close")
    require(outlet == "type4" or work["outlet_repair_power"] == 0,
            f"step {step}: fixed-pressure work has an outlet repair term")
    scale = work["face_roundoff_scale"]
    expected_limit = solver_defect + KINEMATIC_ROUNDOFF * scale
    require(scale >= 0 and abs(face_limit - expected_limit) <= KINEMATIC_ROUNDOFF * expected_limit,
            f"step {step}: discrete work face roundoff is inconsistent")
    projected = work["face_defect_power"]
    absolute_work = work["face_defect_power_absolute_sum"]
    power_roundoff = work["power_roundoff_limit"]
    power_scale = work["power_roundoff_scale"]
    expected_roundoff = KINEMATIC_ROUNDOFF * (1 + cell_count) * power_scale
    expected_power_limit = absolute_work + power_roundoff
    require(0 <= absolute_work and 0 <= power_scale and
            abs(power_roundoff - expected_roundoff) <= KINEMATIC_ROUNDOFF * expected_roundoff and
            abs(projected) <= expected_power_limit and abs(residual - projected) <= power_roundoff and
            abs(power_limit - expected_power_limit) <= KINEMATIC_ROUNDOFF * expected_power_limit,
            f"step {step}: discrete work projected defect and power roundoff are inconsistent")
    return {"step": step, **{key: work[key] for key in keys}}


def audit(args):
    inputs, geometry, report, provenance = read_report(args.inputs, args.report)
    series, dt = report["series"], report["dt"]
    advances = len(series) - 1
    require(advances >= args.minimum_steps and dt == args.expected_dt and
            (args.expected_steps is None or advances == args.expected_steps),
            "report time step or completed advance count differs from the requested audit")
    by_step = {snap["step"]: snap for snap in report["snapshots"]}
    interval = report["snapshot_interval"]
    require(isinstance(interval, int) and interval > 0, "invalid report snapshot interval")
    work_steps = {1, advances - 1, advances, *range(interval, advances + 1, interval)}
    required_snapshots = {0, *work_steps, *args.require_snapshot}
    if report.get("audit_discrete_work", False):
        require(list(by_step) == sorted(by_step), "discrete work snapshots must be sorted by step")
    else:
        work_steps.clear()
    require(len(by_step) == len(report["snapshots"]) and required_snapshots <= by_step.keys() and
            all(isinstance(step, int) and 0 <= step <= advances for step in by_step),
            "incomplete, duplicate, or out-of-range full snapshots")
    volume = np.asarray(report["volume"]).reshape(geometry.volume.shape)
    require(np.isfinite(volume).all() and np.min(volume) > 0, "nonpositive or nonfinite solver volume")
    geom_metrics = geometry.diagnostics(volume)
    problems = []
    if geom_metrics["reported_volume_max_relative_difference"] > 1e-9:
        problems.append("solver cell volumes disagree with independent signed tetrahedron volumes")
    outlet = inputs["outlet"]
    energy = []
    max_values = {key: 0.0 for key in (*LIMITS, "pressure_residual_l2", "pressure_compatibility_defect",
                                      "max_speed", "outlet_backflow_flux", "iterations", "pressure_iterations")}
    wall_forces = []
    pressure_drops = []
    builds = reuses = solves = 0
    setup_seconds = step_seconds = 0.0
    previous_snapshot = None
    previous_step = None
    snapshot_metrics = []
    energy_budgets = []
    kinematic_increments = []
    discrete_work = []
    pressure_coefficients = vwis_pressure_coefficients(geometry) if work_steps else None
    seed_flux, seed_velocity = full_initial_fields(geometry.nodes, geometry.areas, outlet)
    require(all(np.array_equal(a, b) for a, b in zip(seed_flux, staged_flux(args.inputs, geometry.areas))),
            "staged initial flux differs from the independently regenerated seed")
    for step, row in enumerate(series):
        p_time = (step - 0.5) * dt if step else None
        velocity_clock_ok = abs(row["velocity_time"] - step * dt) <= 1e-11 * max(step * dt, dt)
        pressure_clock_ok = row["pressure_time"] is None if step == 0 else (
            row["pressure_time"] is not None and abs(row["pressure_time"] - p_time) <= 1e-11 * max(p_time, dt))
        require(row["step"] == step and velocity_clock_ok and pressure_clock_ok,
                f"invalid velocity or pressure clock at step {step}")
        section = np.asarray(row["section_flux"])
        require(section.shape == (geometry.nodes.shape[0],) and np.isfinite(section).all(),
                f"step {step}: invalid cross-section flux series")
        errors = {
            "section_flux": linf(section - INFLOW), "divergence": row["divergence"],
            "boundary_flux": row["boundary_flux_error"], "wall_trace": row["wall_trace_linf"],
            "momentum_defect": row["momentum_defect"], "fixed_point_error": row["fixed_point_error"],
            "pressure_residual_l2": row["pressure_residual_l2"],
            "pressure_compatibility_defect": abs(row["pressure_compatibility_defect"]),
            "max_speed": row["max_speed"], "outlet_backflow_flux": abs(row["outlet_backflow_flux"]),
            "iterations": row["iterations"], "pressure_iterations": row["pressure_iterations"],
        }
        require(all(math.isfinite(x) and x >= 0 for x in errors.values()),
                f"step {step}: nonfinite or negative solver diagnostic")
        for key, value in errors.items():
            max_values[key] = max(max_values[key], value)
            if key in LIMITS and value > LIMITS[key]:
                problems.append(f"step {step}: {key}={value:.5g} exceeds {LIMITS[key]:.5g}")
        require(abs(row["inlet_flux"] - section[0]) <= 1e-11 and
                abs(row["outlet_flux"] - section[-1]) <= 1e-11 and
                abs(row["mass_imbalance"] - (section[-1] - section[0])) <= 1e-11 and
                abs(row["max_section_flux_error"] - linf(section - section[0])) <= 1e-11 and
                row["outlet_backflow_flux"] <= 0,
                f"step {step}: inconsistent section, inlet, outlet, backflow or imbalance flux")
        if outlet == "type4" and errors["outlet_backflow_flux"] > LIMITS["section_flux"]:
            problems.append(f"step {step}: type4 outlet contains backflow")
        scalars = ("inlet_pressure", "outlet_pressure", "pressure_min", "pressure_max",
                   "pressure_drop", "kinetic_energy")
        vectors = {"velocity_min": (3,), "velocity_max": (3,), "wall_area": (2,),
                   "wall_viscous_force": (2, 3), "wall_shear_force": (2, 3)}
        require(all(math.isfinite(row[key]) for key in scalars) and
                all(np.shape(row[key]) == shape and np.isfinite(row[key]).all()
                    for key, shape in vectors.items()), f"step {step}: invalid physical scalars")
        require(row["pressure_min"] - 1e-11 <= min(row["inlet_pressure"], row["outlet_pressure"]) and
                max(row["inlet_pressure"], row["outlet_pressure"]) <= row["pressure_max"] + 1e-11 and
                abs(row["pressure_drop"] - (row["inlet_pressure"] - row["outlet_pressure"])) <= 1e-11 and
                np.all(np.asarray(row["velocity_min"]) <= np.asarray(row["velocity_max"])) and
                min(row["wall_area"]) > 0, f"step {step}: inconsistent physical scalars")
        require(row["kinetic_energy"] > 0, f"step {step}: nonpositive kinetic energy")
        energy.append(row["kinetic_energy"])
        wall_forces.append(row["wall_viscous_force"])
        pressure_drops.append(row["pressure_drop"])
        n_build = row["pressure_preconditioner_builds"]
        n_reuse = row["pressure_preconditioner_reuses"]
        n_solves = row["pressure_solves"]
        counts = (n_build, n_reuse, n_solves, row["iterations"], row["pressure_iterations"])
        require(all(isinstance(count, int) and count >= 0 for count in counts) and n_build + n_reuse <= n_solves,
                f"step {step}: invalid pressure work ledger")
        options = report["solver_options"]
        expected_solves = 1 if outlet == "type4" else row["iterations"]
        require(row["pressure_status"] == ("converged" if step else None) and
                ((n_solves == expected_solves and 0 < row["iterations"] <= options["max_iterations"] and
                  row["pressure_iterations"] <= options["pressure_max_iterations"]) if step else not any(counts)),
                f"step {step}: missing pressure or momentum convergence")
        require(not n_reuse or builds + n_build > 0, f"step {step}: reused pressure data before setup")
        for key in ("pressure_preconditioner_setup_seconds", "step_seconds"):
            require(math.isfinite(row[key]) and row[key] >= 0, f"step {step}: invalid {key}")
        builds += n_build
        reuses += n_reuse
        solves += n_solves
        setup_seconds += row["pressure_preconditioner_setup_seconds"]
        step_seconds += row["step_seconds"]
        work = discrete_work_sample(row, step in work_steps, outlet, volume.size)
        if step not in by_step:
            continue

        snapshot = by_step[step]
        state = read_snapshot(snapshot, row, geometry)
        u, p, flux, _ = state
        data = snapshot_physics(u, p, flux, geometry, outlet)
        if step == 0:
            require(linf(u - seed_velocity) < 1e-10 and linf(p) < 1e-12 and
                    max(linf(a - b) for a, b in zip(flux, seed_flux)) < 1e-13,
                    "published initial state differs from the prepared seed")
        wall_size = (2, 3, u.shape[0], u.shape[2])
        ghosts = np.asarray(snapshot["wall_ghost_velocity"]).reshape(wall_size).transpose(2, 0, 3, 1)
        require(np.isfinite(ghosts).all(), f"step {step}: nonfinite wall ghost velocity")
        trace = float(np.linalg.norm(0.5 * (u[:, [0, -1]] + ghosts), axis=-1).max())
        data["wall_velocity_trace_linf"] = trace
        max_values["wall_flux"] = max(max_values["wall_flux"], data["wall_flux_linf"])
        max_values["inlet_face_flux"] = max(max_values["inlet_face_flux"], data["inlet_face_flux_linf_error"])
        if (data["inlet_face_flux_linf_error"] > LIMITS["inlet_face_flux"] or
                data["divergence_linf"] > LIMITS["divergence"] or
                data["max_section_flux_error"] > LIMITS["section_flux"] or
                max(data["wall_flux_linf"], data["periodic_seam_flux_linf"]) > LIMITS["wall_flux"] or
                trace > LIMITS["wall_trace"]):
            problems.append(f"step {step}: snapshot violates local continuity or inlet/wall/periodic conditions")
        for key, value in (("section_flux", section), ("outlet_backflow", row["outlet_backflow_flux"]),
                           ("kinetic_energy", energy[-1]), ("pressure_drop", pressure_drops[-1]),
                           ("inlet_pressure", row["inlet_pressure"]), ("outlet_pressure", row["outlet_pressure"]),
                           ("wall_area", row["wall_area"]), ("wall_viscous_force", row["wall_viscous_force"]),
                           ("wall_shear_force", row["wall_shear_force"]),
                           ("wall_velocity_trace_linf", row["wall_trace_linf"])):
            if not np.allclose(data[key], value, rtol=1e-9, atol=1e-11):
                problems.append(f"step {step}: independent snapshot disagrees with compact {key}")
        extrema = (
            (u.min(axis=(0, 1, 2)), row["velocity_min"]), (u.max(axis=(0, 1, 2)), row["velocity_max"]),
            (np.linalg.norm(u, axis=-1).max(), row["max_speed"]),
            (p.min(), row["pressure_min"]), (p.max(), row["pressure_max"]),
        )
        if not all(np.allclose(actual, observed, rtol=1e-9, atol=1e-11) for actual, observed in extrema):
            problems.append(f"step {step}: independent snapshot disagrees with compact field extrema")
        snapshot_metrics.append({"step": step, "velocity_time": row["velocity_time"],
                                 "pressure_time": row["pressure_time"], **data})
        if previous_snapshot is not None:
            increment = kinematic_increment(previous_snapshot, state, geometry)
            kinematic_increments.append({"starting_step": previous_step, "ending_step": step, **increment})
            if step == previous_step + 1:
                energy_budgets.append({"pressure_time": p_time, "ending_step": step,
                                       **approximate_energy_budget(previous_snapshot, state, geometry, dt, outlet)})
                if work is not None:
                    actual = increment["kinetic_energy"]["actual"]
                    error = work["kinetic_power"] * dt - actual
                    tolerance = 2 * KINEMATIC_ROUNDOFF * max(1.0, energy[step-1], energy[step])
                    require(abs(error) <= tolerance, f"step {step}: discrete kinetic work disagrees with snapshots")
                    work["kinetic_increment_from_snapshots"] = actual
                    work["kinetic_increment_error"] = error

                    pressure_power, absolute_work = independent_pressure_work(
                        previous_snapshot[0], u, p, geometry, pressure_coefficients, outlet)
                    pressure_error = work["pressure_power"] - pressure_power
                    pressure_tolerance = KINEMATIC_ROUNDOFF * max(1.0, absolute_work)
                    require(abs(pressure_error) <= pressure_tolerance,
                            f"step {step}: discrete pressure work disagrees with snapshots "
                            f"(signed error {pressure_error:.5g}, limit {pressure_tolerance:.5g})")
                    work["pressure_power_from_snapshots"] = pressure_power
                    work["pressure_power_error"] = pressure_error
        if work is not None:
            discrete_work.append(work)
        previous_step, previous_snapshot = step, state
    if builds != 1 or reuses == 0:
        problems.append(f"expected one persistent pressure setup followed by reuse, found {builds} builds and {reuses} reuses")
    u_end = previous_snapshot[0]
    change = linf(u_end - seed_velocity)
    if change <= 1e-10:
        problems.append("final snapshot did not evolve from the initial velocity")
    summary = {
        "status": "FAIL" if problems else "PASS", "errors": problems, "inputs": inputs,
        "mesh_scope": inputs.get("mesh_scope", FULL_NASA),
        "solver_run": provenance, "report": str(args.report), "report_sha256": checksum(args.report),
        "discretization": report["discretization"], "pressure_scheme": report["pressure_scheme"],
        "solver_options": report["solver_options"], "backend": report.get("backend"),
        "nprocs": report["nprocs"], "box_count": report["box_count"],
        "dt": dt, "viscosity": report["viscosity"], "advances": advances,
        "time": series[-1]["velocity_time"], "final_pressure_time": series[-1]["pressure_time"],
        "geometry": geom_metrics, "limits": LIMITS, "max_step_diagnostics": max_values,
        "pressure_work": {"solves": solves, "builds": builds, "reuses": reuses,
                          "setup_seconds": setup_seconds, "step_seconds": step_seconds},
        "final_velocity_change_linf": change,
        "kinetic_energy_trend": {"initial": energy[0], "final": energy[-1], "minimum": min(energy),
                                 "maximum": max(energy), "net_change": energy[-1] - energy[0]},
        "adjacent_cell_pressure_drop_range": [min(pressure_drops), max(pressure_drops)],
        "wall_viscous_force_range": np.stack([np.min(wall_forces, axis=0),
                                            np.max(wall_forces, axis=0)]).tolist(),
        "snapshots": snapshot_metrics, "adjacent_snapshot_energy_budgets": energy_budgets,
        "kinematic_consistency": {
            "scope": (
                "Kinematic consistency of discrete face-to-cell velocity recovery, linear momentum increments, "
                "and the quadratic kinetic-energy identity. Increments compare successive saved snapshots."
            ),
            "scaled_absolute_roundoff_tolerance": KINEMATIC_ROUNDOFF,
            "velocity_snapshots_checked": len(snapshot_metrics),
            "adjacent_snapshot_increments": kinematic_increments,
        },
        "energy_budget_scope": (
            "Density one. The open domain exchanges kinetic energy and pressure work. Estimated rates "
            "use adjacent snapshots, outlet velocity extrapolation and a face-interpolated Green–Gauss "
            "strain; outlet viscous work is neglected. Residuals are descriptive continuum-budget estimates."
        ),
        "wall_force_scope": (
            "Force on the fluid per unit density. Viscous traction uses the projected wall distance "
            "and stationary no-slip trace. Pressure traction uses adjacent-cell pressure with the "
            "fixed pressure datum or the area-weighted type4 outlet reference."
        ),
    }
    if work_steps:
        summary["discrete_work"] = {
            "scope": "Test-only volume-weighted momentum-work split per unit density on sampled VWiS steps.",
            "samples": discrete_work,
        }
    write_json(args.output, summary)
    require(not problems, f"physical channel audit failed; see {args.output}")
