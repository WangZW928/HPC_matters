"""Compare common-time reports, with spatial refinement on the original NASA levels.

The spatial path uses the two full 45x21 and 89x41 meshes and the optional
stride-two subsample of 45x21.
"""

import math

import numpy as np

from audit import require
from bump_channel import adjacent, signed_net_flux
from bump_channel_full_state import (
    DERIVED_COARSE, FULL_NASA, INFLOW, LIMITS, NASA_SPATIAL_REFINEMENT_SHAPES, checksum, kinetic_energy,
    linf, read_report, read_snapshot, recover_velocity, staged_flux, write_json,
)

def aligned_state(inputs_dir, report_path, time):
    inputs, geometry, report, provenance = read_report(inputs_dir, report_path)
    dt = report["dt"]
    step = round(time / dt)
    tolerance = 1e-11 * max(time, dt)
    require(step > 0 and abs(step * dt - time) <= tolerance, "comparison time must be a velocity endpoint")
    snapshots = {row["step"]: row for row in report["snapshots"]}
    require(step in snapshots and step + 1 in snapshots, "comparison needs both step N and step N+1 snapshots")
    row_a, row_b = report["series"][step:step+2]
    require(row_a["step"] == step and row_b["step"] == step+1 and
            row_a["pressure_status"] == row_b["pressure_status"] == "converged" and
            abs(row_a["velocity_time"] - time) <= tolerance and
            abs(row_b["velocity_time"] - (time + dt)) <= tolerance and
            abs(row_a["pressure_time"] - (time - dt/2)) <= tolerance and
            abs(row_b["pressure_time"] - (time + dt/2)) <= tolerance,
            "adjacent successful snapshots do not bracket the target pressure time")
    u, p_a, flux, trace = read_snapshot(snapshots[step], row_a, geometry)
    _, p_b, _, _ = read_snapshot(snapshots[step+1], row_b, geometry)
    low, high = row_a["pressure_time"], row_b["pressure_time"]
    fraction = (time - low) / (high - low)
    require(0 < fraction < 1, "target time must lie between the pressure snapshots")
    p = (1 - fraction) * p_a + fraction * p_b
    require(linf(flux[2].sum(axis=(1, 2)) - INFLOW) <= LIMITS["section_flux"] and
            linf(flux[2][0] - geometry.areas[2][0, ..., 2]) <= LIMITS["inlet_face_flux"] and
            linf(signed_net_flux(flux) / geometry.volume) <= LIMITS["divergence"] and
            linf(flux[1][:, [0, -1]]) <= LIMITS["wall_flux"] and trace <= LIMITS["wall_trace"],
            f"{report_path}: source snapshot fails physical invariants")
    metadata = {
        "report": str(report_path), "report_sha256": checksum(report_path), "inputs": inputs,
        "pressure_scheme": report["pressure_scheme"], "discretization": report["discretization"],
        "dt": dt, "step": step, "velocity_time": row_a["velocity_time"],
        "pressure_times": [low, high], "pressure_weights": [1 - fraction, fraction],
        "solver_options": report["solver_options"], "solver_run": provenance,
        "backend": report.get("backend"), "nprocs": report["nprocs"], "box_count": report["box_count"],
    }
    return metadata, geometry, (u, p, flux)


def block_sum(values, factors):
    sizes = [size // factor for size, factor in zip(values.shape, factors)]
    require(all(size * factor == dim for size, factor, dim in zip(sizes, factors, values.shape)),
            "fine-grid extent is not divisible by its refinement ratio")
    grouped = [value for pair in zip(sizes, factors) for value in pair]
    return values.reshape(*grouped, *values.shape[3:]).sum(axis=(1, 3, 5))


def restrict_face(values, direction, ratio=2):
    axis = 2 - direction
    slices = [slice(None)] * 3
    slices[axis] = slice(None, None, ratio)
    factors = [ratio] * 3
    factors[axis] = 1
    return block_sum(values[tuple(slices)], factors)


def weighted_distance(reference, candidate, weight):
    w = weight[..., None] if reference.ndim > weight.ndim else weight
    error = float(np.sqrt(np.sum(w * (candidate - reference)**2)))
    norm = float(np.sqrt(np.sum(w * reference**2)))
    return {"l2": error, "linf": linf(candidate - reference),
            "relative_l2": error / norm if norm > 0 else None}


def pressure_gauge(field, volume):
    return field - np.average(field, weights=volume)


def layer_error(reference, candidate, volume):
    weight = volume[..., None] if reference.ndim > volume.ndim else volume
    square = weight * (candidate - reference)**2
    by_k = square.sum(axis=tuple(range(1, square.ndim)))
    total = float(by_k.sum())
    share = by_k / total if total > 0 else np.zeros_like(by_k)
    worst = np.argsort(-share, kind="stable")[:4]
    return {
        "distance": weighted_distance(reference, candidate, volume),
        "squared_error_share_by_coarse_k": share.tolist(),
        "outlet_layer_k": len(share) - 1,
        "outlet_layer_squared_error_share": float(share[-1]),
        "worst_layers": [{"coarse_k": int(k), "squared_error_share": float(share[k])} for k in worst],
    }


def restrict_cells(field, fine_volume, coarse_volume, ratio=2):
    if field.ndim > fine_volume.ndim:
        fine_volume = fine_volume[..., None]
        coarse_volume = coarse_volume[..., None]
    return block_sum(field * fine_volume, (ratio,) * 3) / coarse_volume


def compare_fields(reference, candidate, volume):
    u, p, f = reference
    other_u, other_p, other_f = candidate
    centered_p = pressure_gauge(p, volume)
    centered_other_p = pressure_gauge(other_p, volume)
    flux_norm_sq = sum(float(np.sum(q**2)) for q in f)
    flux_error_sq = sum(float(np.sum((r - q)**2)) for q, r in zip(f, other_f))
    return {
        "velocity": weighted_distance(u, other_u, volume),
        "axial_velocity": weighted_distance(u[..., 2], other_u[..., 2], volume),
        "pressure_after_gauge": weighted_distance(centered_p, centered_other_p, volume),
        "integrated_face_flux": {
            "l2": math.sqrt(flux_error_sq), "relative_l2": math.sqrt(flux_error_sq / flux_norm_sq),
            "linf_ijk": [linf(r - q) for q, r in zip(f, other_f)],
        },
        "section_flux_linf_difference": linf((other_f[2] - f[2]).sum(axis=(1, 2))),
        "kinetic_energy_difference": kinetic_energy(other_u, volume) - kinetic_energy(u, volume),
    }


def same_inputs(reference, candidate):
    keys = ("grid_sha256", "initial_faces_sha256", "nasa_grid_sha256", "solver_cells_ijk", "outlet",
            "inlet_axial_velocity", "inlet_volume_flux", "forcing")
    return all(reference["inputs"][key] == candidate["inputs"][key] for key in keys)


def same_numerics(reference, candidate, *, allow_preconditioner_change=False):
    keys = reference["solver_options"].keys() | candidate["solver_options"].keys()
    if allow_preconditioner_change:
        keys.discard("pressure_preconditioner")
    return (reference["pressure_scheme"] == candidate["pressure_scheme"] and
            reference["discretization"] == candidate["discretization"] and
            all(reference["solver_options"].get(key) == candidate["solver_options"].get(key) for key in keys))


def same_temporal_execution(reference, candidate):
    backends = reference["backend"], candidate["backend"]
    return (reference["nprocs"] == candidate["nprocs"] and reference["box_count"] == candidate["box_count"] and
            (None in backends or backends[0] == backends[1]))


def temporal_pair_metrics(coarser, finer, reference, candidate, volume, differences):
    u, p, _ = reference
    other_u, other_p, _ = candidate
    return {
        "coarser": coarser, "finer": finer, "differences": differences,
        "layer_diagnostics": {
            "velocity": layer_error(u, other_u, volume),
            "pressure_after_gauge": layer_error(pressure_gauge(p, volume), pressure_gauge(other_p, volume), volume),
        },
    }


def temporal_refinement(args, reference, middle, reference_state, next_state, volume, first_difference):
    pairs = [temporal_pair_metrics(reference, middle, reference_state, next_state, volume, first_difference)]
    observed = []
    # Retain the first known backend across archived reports that omit it.
    execution = reference if reference["backend"] is not None else middle
    for path in args.refined_report:
        fine, _, state = aligned_state(args.candidate_inputs, path, args.time)
        require(same_inputs(middle, fine) and same_numerics(middle, fine) and middle["dt"] == 2 * fine["dt"],
                "each temporal level must halve dt on the same grid with the same seed and numerical settings")
        require(same_temporal_execution(execution, fine),
                "each temporal level requires matched rank counts, box counts, and known backends")
        if execution["backend"] is None:
            execution = fine
        delta = compare_fields(next_state, state, volume)
        estimates = {}
        for field in ("velocity", "axial_velocity", "integrated_face_flux", "pressure_after_gauge"):
            a, b = pairs[-1]["differences"][field]["l2"], delta[field]["l2"]
            estimates[field] = {"error_reduced": b < a,
                                "observed_order": math.log2(a) - math.log2(b) if a > 0 and b > 0 else None}
        observed.append({"time_steps": [pairs[-1]["coarser"]["dt"], middle["dt"], fine["dt"]],
                         "estimates": estimates})
        pairs.append(temporal_pair_metrics(middle, fine, next_state, state, volume, delta))
        middle, next_state = fine, state
    return {"consecutive_pairs": pairs, "self_convergence": observed,
            "scope": "Observed orders are log2 ratios of successive absolute L2 self-differences at the same time."}


def mesh_level(metadata):
    inputs = metadata["inputs"]
    return inputs.get("mesh_scope", FULL_NASA), tuple(inputs["nasa_nodes"])


def check_nested(coarse, fine, ratio):
    coincident = fine.nodes[::ratio, ::ratio, ::ratio]
    require(coarse.nodes.shape == coincident.shape and np.array_equal(coarse.nodes, coincident),
            "NASA grid nodes are not exactly nested at the declared ratio in all three directions")
    return linf(coincident - coarse.nodes)


def layer_diagnostics(reference, candidate, initial_reference, initial_candidate, volume):
    u, p, _ = reference
    v, q, _ = candidate
    return {
        "initial_velocity": layer_error(initial_reference, initial_candidate, volume),
        "velocity": layer_error(u, v, volume),
        "velocity_change_from_initial": layer_error(u - initial_reference, v - initial_candidate, volume),
        "pressure_after_gauge": layer_error(pressure_gauge(p, volume), pressure_gauge(q, volume), volume),
    }


def absolute_spatial_differences(reference, candidate, startup_layers, volume):
    diffs = compare_fields(reference, candidate, volume)
    return {
        "velocity_l2": diffs["velocity"]["l2"],
        "pressure_after_gauge_l2": diffs["pressure_after_gauge"]["l2"],
        "integrated_face_flux_l2": diffs["integrated_face_flux"]["l2"],
        "initial_velocity_l2": startup_layers["initial_velocity"]["distance"]["l2"],
        "velocity_change_from_initial_l2": startup_layers["velocity_change_from_initial"]["distance"]["l2"],
    }


def spatial_pair(coarse, fine, state, initial_u, ratio, common_weights):
    node_error = check_nested(coarse, fine, ratio)
    fine_u, fine_p, fine_flux = state
    factors = (ratio,) * 3
    volume = block_sum(fine.volume, factors)
    restricted_u = restrict_cells(fine_u, fine.volume, volume, ratio)
    restricted_p = restrict_cells(fine_p, fine.volume, volume, ratio)
    restricted_u0 = restrict_cells(initial_u, fine.volume, volume, ratio)
    restricted_flux = [restrict_face(flux, d, ratio) for d, flux in enumerate(fine_flux)]
    restricted_balance = signed_net_flux(restricted_flux)
    child_balance = block_sum(signed_net_flux(fine_flux), factors)
    fine_integral = np.sum(fine_u * fine.volume[..., None], axis=(0, 1, 2))
    restricted_integral = np.sum(restricted_u * volume[..., None], axis=(0, 1, 2))
    face_discrepancies = [
        weighted_distance(coarse_area, restrict_face(fine_area, d, ratio), np.ones(coarse_area.shape[:3]))
        for d, (coarse_area, fine_area) in enumerate(zip(coarse.areas, fine.areas))
    ]
    mapped = coarse.nodes
    for axis in range(3):
        target_shape = list(mapped.shape)
        target_shape[axis] = ratio * (target_shape[axis] - 1) + 1
        refined = np.empty(target_shape)
        indexes = [slice(None)] * 3
        indexes[axis] = slice(None, None, ratio)
        refined[tuple(indexes)] = mapped
        left, right = adjacent(mapped, 2-axis, False), adjacent(mapped, 2-axis, True)
        for offset in range(1, ratio):
            indexes[axis] = slice(offset, None, ratio)
            refined[tuple(indexes)] = left + (offset / ratio) * (right - left)
        mapped = refined
    diagnostics = {
        "refinement_ratio_ijk": list(factors), "coincident_node_difference_linf": node_error,
        "fine_vs_coarse_trilinear_node_difference_linf": linf(fine.nodes - mapped),
        "coarse_volume_total": float(coarse.volume.sum()), "fine_volume_total": float(fine.volume.sum()),
        "coarse_volume_relative_linf_difference": linf((volume - coarse.volume) / coarse.volume),
        "coarse_volume_relative_l1_difference": float(np.sum(np.abs(volume - coarse.volume)) / coarse.volume.sum()),
        "coarse_face_area_vector_discrepancy_ijk": face_discrepancies,
        "fine_velocity_integral": fine_integral.tolist(), "restricted_velocity_integral": restricted_integral.tolist(),
        "velocity_integral_difference_linf": linf(restricted_integral - fine_integral),
        "restriction_flux_balance_difference_linf": linf(restricted_balance - child_balance),
    }
    require(linf(restricted_integral - fine_integral) <= 1e-11 * max(1.0, linf(fine_integral)) and
            linf(restricted_balance - child_balance) <= 1e-13,
            "restriction fails conservation of cell integrals or net face flux")
    return (restricted_u, restricted_p, restricted_flux), restricted_u0, (
        volume if common_weights is None else common_weights), diagnostics


def compare(args):
    require(math.isfinite(args.time) and args.time > 0, "comparison time must be positive and finite")
    ref, coarse, reference = aligned_state(args.reference_inputs, args.reference_report, args.time)
    cand, fine, candidate = aligned_state(args.candidate_inputs, args.candidate_report, args.time)
    require(same_numerics(ref, cand, allow_preconditioner_change=args.mode == "preconditioner"),
            "paired comparison requires matched pressure scheme, stencils, and solver settings")
    if args.mode == "spatial":
        require(len(args.refined_report) == int(args.refined_inputs is not None),
                "supplemental spatial comparison requires one --refined-report and --refined-inputs")
    else:
        require(args.refined_inputs is None and (args.mode == "temporal" or not args.refined_report),
                "extra input grids are only allowed in the supplemental spatial comparison")
        require(mesh_level(ref)[0] == mesh_level(cand)[0] == FULL_NASA,
                "same-grid comparisons require full NASA mesh reports")
    for label, row in (("reference", ref), ("candidate", cand)):
        expected_backend = getattr(args, f"expect_{label}_backend")
        expected_ranks = getattr(args, f"expect_{label}_ranks")
        require(expected_backend is None or row["backend"] == expected_backend,
                f"{label} report does not verify the requested {expected_backend} backend")
        require(expected_ranks is None or row["nprocs"] == expected_ranks,
                f"{label} report does not verify the requested {expected_ranks} MPI ranks")
    matched_inputs = same_inputs(ref, cand)
    geometry = None
    startup_layers = None
    spatial_refinement = None
    if args.mode == "spatial":
        require(ref["dt"] == cand["dt"], "spatial comparison needs the same dt")
        coarse_u0 = recover_velocity(staged_flux(args.reference_inputs, coarse.areas), coarse.areas)
        fine_u0 = recover_velocity(staged_flux(args.candidate_inputs, fine.areas), fine.areas)
        supplemental = args.refined_inputs is not None
        coarse_shape, fine_shape = NASA_SPATIAL_REFINEMENT_SHAPES
        expected_levels = ((DERIVED_COARSE, coarse_shape), (FULL_NASA, coarse_shape)) if supplemental else (
            (FULL_NASA, coarse_shape), (FULL_NASA, fine_shape))
        require((mesh_level(ref), mesh_level(cand)) == expected_levels,
                "spatial comparison needs full 45x21 then full 89x41, or an explicitly derived third level")
        weight = coarse.volume if supplemental else None
        candidate, restricted_u0, volume, geometry = spatial_pair(coarse, fine, candidate, fine_u0, 2, weight)
        startup_layers = layer_diagnostics(reference, candidate, coarse_u0, restricted_u0, volume)
        if supplemental:
            extra, finest, final_state = aligned_state(args.refined_inputs, args.refined_report[0], args.time)
            require(mesh_level(extra) == (FULL_NASA, fine_shape) and
                    extra["dt"] == ref["dt"] and same_numerics(ref, extra),
                    "supplemental finer level must be full 89x41 with matched dt, scheme, and stopping criteria")
            check_nested(fine, finest, 2)
            finest_u0 = recover_velocity(staged_flux(args.refined_inputs, finest.areas), finest.areas)
            final_state, final_u0, _, fine_geometry = spatial_pair(coarse, finest, final_state, finest_u0, 4, weight)
            spatial_refinement = {
                "mesh_scope": DERIVED_COARSE,
                "finest": extra,
                "comparison_volume": "derived coarse cell volumes shared by all three comparisons",
                "geometry_derived_to_finest": fine_geometry,
                "derived_vs_full_45x21": absolute_spatial_differences(reference, candidate, startup_layers, volume),
                "derived_vs_full_89x41": absolute_spatial_differences(
                    reference, final_state, layer_diagnostics(reference, final_state, coarse_u0, final_u0, volume),
                    volume),
                "full_45x21_vs_full_89x41_on_derived": absolute_spatial_differences(
                    candidate, final_state, layer_diagnostics(candidate, final_state, restricted_u0, final_u0, volume),
                    volume),
                "scope": ("The additional mesh is a stride-two subsample of full 45x21, used only for "
                          "sensitivity. The comparisons share that derived index grid. Mapped geometry and "
                          "layout-dependent seeds contribute to the absolute L2 differences."),
            }
        interpretation = (
            "Cell averages use physical fine-cell volumes. Integrated face fluxes sum fine subfaces. "
            "Full-grid sensitivity uses the volume of all eight fine cells in each paired index cell. "
            "Mapped geometry also contributes to the two-mesh difference."
            if not supplemental else spatial_refinement["scope"]
        )
    else:
        require(matched_inputs, f"{args.mode} comparison requires identical grid and seed hashes")
        if args.mode == "temporal":
            require(ref["dt"] == 2 * cand["dt"], "temporal comparisons require a factor of two in dt")
            require(same_temporal_execution(ref, cand),
                    "temporal comparisons require matched rank counts, box counts, and known backends")
        else:
            require(ref["dt"] == cand["dt"], f"{args.mode} comparisons require identical dt")
        if args.mode == "preconditioner":
            require(ref["backend"] is not None and ref["backend"] == cand["backend"] and
                    ref["nprocs"] == cand["nprocs"] and ref["box_count"] == cand["box_count"],
                    "preconditioner comparison requires the same verified backend, ranks, and box count")
            require(ref["solver_options"]["pressure_preconditioner"] != cand["solver_options"]["pressure_preconditioner"],
                    "preconditioner comparison requires different pressure preconditioners")
        volume = coarse.volume
        interpretation = (
            "Time levels use the same physical grid and initial state. A single pair measures "
            "a self-difference. Three or more levels also estimate observed temporal order."
            if args.mode == "temporal" else
            "Inputs, stencils, and the physical time are matched across both reports."
        )
        if args.mode == "preconditioner":
            interpretation = ("The pressure preconditioners differ on the same grid, initial state, numerical "
                              "scheme, solver tolerances, backend, rank count, and box count.")

    distances = compare_fields(reference, candidate, volume)
    criteria = {"velocity": args.velocity_relative_limit, "integrated_face_flux": args.flux_relative_limit,
                "pressure_after_gauge": args.pressure_relative_limit}
    criteria = {name: limit for name, limit in criteria.items() if limit is not None}
    require(all(math.isfinite(limit) and limit >= 0 for limit in criteria.values()),
            "relative-error limits must be finite and nonnegative")
    problems = [f"{name} exceeded its relative L2 limit" for name, limit in criteria.items()
                if distances[name]["relative_l2"] is None or distances[name]["relative_l2"] > limit]
    refinement = (temporal_refinement(args, ref, cand, reference, candidate, volume, distances)
                  if args.mode == "temporal" else None)
    write_json(args.output, {
        "status": "FAIL" if problems else ("PASS" if criteria else "MEASURED"),
        "errors": problems, "mode": args.mode, "common_physical_time": args.time,
        "reference": ref, "candidate": cand, "identical_grid_and_initial_state": matched_inputs,
        "mapped_geometry": geometry, "differences": distances,
        "spatial_layer_diagnostics": startup_layers, "spatial_refinement": spatial_refinement,
        "temporal_refinement": refinement,
        "relative_l2_limits": criteria, "interpretation": interpretation,
    })
    require(not problems, f"{args.mode} comparison failed; see {args.output}")
