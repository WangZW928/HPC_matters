"""Independent audit of a serialized compensated VWiS pressure increment."""

import math

import numpy as np

from audit import require


COMPENSATION_SCALARS = {
    "pressure_compensated_increment", "pressure_single_residual_l2", "pressure_residual_limit",
}
COMPENSATION_FIELDS = COMPENSATION_SCALARS | {"phi_low"}
EPSILON = np.finfo(float).eps


def validate_metadata(row, *, full, supported):
    present = COMPENSATION_FIELDS.intersection(row)
    if not present:
        return False
    step = row.get("step")
    require(supported and type(step) is int and step > 0,
            f"advance {step}: compensated pressure requires an accepted full-mesh VWiS stage")
    expected = COMPENSATION_FIELDS if full else COMPENSATION_SCALARS
    require(present == expected and row["pressure_compensated_increment"] is True,
            f"advance {step}: incomplete or unexpected compensated pressure fields")
    accepted, rejected, limit = (row.get(key) for key in ("pressure_residual_l2",
                                                          "pressure_single_residual_l2", "pressure_residual_limit"))
    require(all(type(value) in (int, float) and math.isfinite(value) for value in (accepted, rejected, limit)) and
            limit > 0 and 0 <= accepted <= limit < rejected,
            f"advance {step}: invalid compensated pressure residuals or limit")
    return True


def exact_sum(*arrays):
    """Round the exact sum of the supplied binary64 cell values."""
    values = zip(*(array.flat for array in arrays))
    return np.fromiter((math.fsum(terms) for terms in values), dtype=float,
                       count=arrays[0].size).reshape(arrays[0].shape)


def dot(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def build_metrics(nodes):
    """Derive the homogeneous type-4 Neumann face action from the archived nodes.

    The channel spans a unit logical box, is periodic in I and has homogeneous
    pressure-increment flux on J and K. Coefficient construction retains the
    face-centroid parenthesization to avoid rounding a thin-layer Jacobian
    differently. The two I seam layouts bracket the available owners.
    """
    shape = tuple(n - 1 for n in nodes.shape[:3])
    require(nodes.shape == (*tuple(n + 1 for n in shape), 3) and np.isfinite(nodes).all() and
            min(shape) >= 3, "invalid node geometry for the compensated VWiS pressure audit")
    spacing = [1.0 / n for n in reversed(shape)]
    translation = nodes[0, 0, -1] - nodes[0, 0, 0]
    shifted = np.concatenate((nodes[:, :, -2:-1] - translation, nodes,
                              nodes[:, :, 1:2] + translation), axis=2)
    coefficients = []
    seam_difference = None
    for d in range(3):
        axes = (2 - d, 2 - (d + 2) % 3, 2 - (d + 1) % 3, 3)
        faces = (shifted if d == 0 else nodes).transpose(axes)
        p0, p1, p2, p3 = faces[:, :-1, :-1], faces[:, :-1, 1:], faces[:, 1:, 1:], faces[:, 1:, :-1]
        center = (((p0 + p1) + (p2 + p3)) * 0.25).transpose(np.argsort(axes))
        basis = []
        for m, h in enumerate(spacing):
            line = np.moveaxis(center, 2 - m, 0)
            if d == m == 0:
                delta = (line[2:] - line[:-2]) * (1.0 / (h * 2))
            else:
                delta = np.empty_like(line)
                delta[1:-1] = (line[2:] - line[:-2]) * (1.0 / (h * 2))
                delta[0] = (line[1] - line[0]) * (1.0 / h)
                delta[-1] = (line[-1] - line[-2]) * (1.0 / h)
            if d == 0 and m != 0:
                delta = np.moveaxis(delta, 0, 2 - m)[:, :, 1:-1]
            else:
                delta = np.moveaxis(delta, 0, 2 - m)
            basis.append(delta)
        cofactors = [np.cross(basis[(m + 1) % 3], basis[(m + 2) % 3]) for m in range(3)]
        jacobian = dot(basis[0], cofactors[0])
        require(np.isfinite(jacobian).all() and np.all(jacobian > 0), "invalid VWiS pressure face Jacobian")
        reciprocal = 1.0 / jacobian[..., None]
        area = cofactors[d] * (spacing[(d + 1) % 3] * spacing[(d + 2) % 3])
        q = np.stack([dot(area, cofactor * reciprocal) for cofactor in cofactors], axis=-1)
        require(np.isfinite(q).all() and np.all(q[..., d] > 0), "invalid VWiS pressure coefficients")
        if d == 0:
            seam_difference = abs(q[:, :, 0] - q[:, :, -1])
            q[:, :, -1] = q[:, :, 0]
        coefficients.append(q)
    return coefficients, seam_difference, [1.0 / h for h in spacing]


def archived_metrics(path, shape):
    nx, ny, nz = (n + 1 for n in shape)
    values = np.fromstring(path.read_text(), sep=" ")
    require(values.size == 4 + 3 * nx * ny * nz and tuple(values[:4]) == (1, nx, ny, nz),
            "unexpected archive grid layout for compensated VWiS pressure")
    return build_metrics(np.moveaxis(values[4:].reshape(3, nz, ny, nx), 0, -1))


def plane(d, index):
    axes = [slice(None)] * 3
    axes[2 - d] = index
    return tuple(axes)


def face_gradient(p, metrics):
    coefficients, seam_difference, inverse_h = metrics
    gradients, scales, seam_bounds = [], [], []
    for d, q in enumerate(coefficients):
        axis = 2 - d
        face = [slice(None)] * 3
        face[axis] = slice(None, -1)
        q_low = q[tuple(face)]
        left = np.roll(p, 1, axis=axis)
        normal = (p - left) * inverse_h[d]
        g = q_low[..., d] * (p - left) * inverse_h[d]
        magnitude = abs(g)
        seam = abs(normal[:, :, 0]) * seam_difference[..., d] if d == 0 else None
        near_wall = np.zeros_like(p, dtype=bool)
        for t in (1, 2):
            if t != d:
                near_wall[plane(t, 0)] = near_wall[plane(t, -1)] = True
        for t in range(3):
            if t == d:
                continue
            tangent_axis = 2 - t
            p_plus, p_minus = np.roll(p, -1, axis=tangent_axis), np.roll(p, 1, axis=tangent_axis)
            l_plus, l_minus = np.roll(left, -1, axis=tangent_axis), np.roll(left, 1, axis=tangent_axis)
            right_delta, left_delta = p_plus - p_minus, l_plus - l_minus
            central = q_low[..., t] * 0.25 * inverse_h[t] * (right_delta + l_plus - l_minus)
            derivative = 0.25 * inverse_h[t] * (right_delta + left_delta)
            if t != 0:
                for wall, sign in ((0, 1), (-1, -1)):
                    a, b = plane(t, wall), plane(t, wall + sign)
                    derivative[a] = (0.5 * sign * inverse_h[t]) * ((p[b] - p[a]) + (left[b] - left[a]))
            term = np.where(near_wall, q_low[..., t] * derivative, central)
            g += term
            # Bound arithmetic on the resolved stencil terms, not the full
            # pressure scale times the largest coefficient on the mesh.
            ordinary_scale = abs(right_delta) + abs(left_delta) + abs(l_plus) + abs(l_minus)
            magnitude += np.where(near_wall, abs(term), abs(q_low[..., t]) * 0.25 * inverse_h[t] * ordinary_scale)
            if d == 0:
                interior_derivative = 0.25 * inverse_h[t] * (right_delta + l_plus - l_minus)
                seam += seam_difference[..., t] * abs(np.where(near_wall, derivative, interior_derivative)[:, :, 0])
        if d != 0:
            g[plane(d, 0)] = magnitude[plane(d, 0)] = 0.0
        last = g[plane(d, 0)]
        gradients.append(np.concatenate((g, np.expand_dims(last, axis)), axis=axis))
        scales.append(np.concatenate((magnitude, np.expand_dims(magnitude[plane(d, 0)], axis)), axis=axis))
        seam_bound = np.zeros_like(gradients[-1])
        if d == 0:
            seam_bound[:, :, 0] = seam_bound[:, :, -1] = seam
        seam_bounds.append(seam_bound)
    return gradients, scales, seam_bounds


def face_stencil(faces):
    return [term for d, face in enumerate(faces) for term in
            (face[plane(d, slice(None, -1))], -face[plane(d, slice(1, None))])]


def audit_increment(row, options, high, low, old_pressure, pressure, predictor, corrected, volume, metrics, impulse):
    step = row["step"]
    require(high.shape == low.shape == volume.shape,
            f"advance {step}: invalid compensated pressure component layout")
    require(np.isfinite(low).all() and np.isfinite(high).all() and np.array_equal(high + low, high),
            f"advance {step}: nonfinite or overlapping compensated pressure components")
    require(np.array_equal(pressure, exact_sum(old_pressure, high, low)),
            f"advance {step}: rounded P += phi + phi_low failed")
    # Sum volume-weighted high and low separately, so adding the low field
    # cannot round it away before the gauge check.
    weighted_hi, weighted_lo = volume * high, volume * low
    total_volume = math.fsum(volume.flat)
    mean = (math.fsum(weighted_hi.flat) + math.fsum(weighted_lo.flat)) / total_volume
    scale = (math.fsum(abs(weighted_hi).flat) + math.fsum(abs(weighted_lo).flat)) / total_volume
    gauge_bound = 64 * EPSILON * scale
    require(abs(mean) <= gauge_bound, f"advance {step}: compensated pressure increment has a nonzero volume gauge")

    high_g, high_scale, high_seam = face_gradient(high, metrics)
    low_g, low_scale, low_seam = face_gradient(low, metrics)
    gradients = [a + b for a, b in zip(high_g, low_g)]
    reconstruction = [32 * EPSILON * (a + b) + c + d
                      for a, b, c, d in zip(high_scale, low_scale, high_seam, low_seam)]
    flux_errors, flux_limits = [], []
    for d, (before, after, g, bound) in enumerate(zip(predictor, corrected, gradients, reconstruction)):
        error = abs(after - (before - impulse * g))
        face_bound = impulse * bound + 4 * EPSILON * (abs(before) + abs(impulse * g))
        require(np.all(error <= face_bound),
                f"advance {step}: compensated pressure does not reproduce corrected {'IJK'[d]} flux")
        if d in (1, 2):
            require(all(np.array_equal(after[plane(d, side)], before[plane(d, side)]) for side in (0, -1)),
                    f"advance {step}: compensated pressure changed a fixed physical face")
        else:
            require(all(np.array_equal(value[..., 0], value[..., -1]) for value in (before, after)),
                    f"advance {step}: compensated pressure does not preserve the periodic I seam")
        flux_errors.append(float(np.max(error)))
        flux_limits.append(float(np.max(face_bound)))

    raw_rhs = exact_sum(*face_stencil(predictor)) / impulse
    raw_sum = math.fsum(raw_rhs.flat)
    compatibility = 64 * EPSILON * (math.fsum(abs(raw_rhs).flat) + abs(row["inlet_flux"]) / impulse)
    require(abs(raw_sum) <= compatibility, f"advance {step}: incompatible compensated pressure RHS")
    # The established VWiS advance removes this roundoff constant before
    # submitting its RHS to the pressure solver. Check the raw equation's
    # compatibility separately above and retain both residual norms.
    rhs = raw_rhs - raw_sum / raw_rhs.size
    norm = float(np.linalg.norm(rhs.ravel()))
    target = max(options["pressure_absolute_tolerance"], options["pressure_relative_tolerance"] * norm)
    require(math.isclose(target, row["pressure_residual_limit"], rel_tol=64 * EPSILON),
            f"advance {step}: compensated pressure changed the original residual limit")

    applied = exact_sum(*face_stencil(gradients))
    residual = float(np.linalg.norm((applied - rhs).ravel()))
    raw_residual = float(np.linalg.norm((applied - raw_rhs).ravel()))
    residual_bound = float(np.linalg.norm(sum(abs(term) for term in face_stencil(reconstruction)).ravel()))
    residual_bound += 16 * EPSILON * norm
    require(abs(residual - row["pressure_residual_l2"]) <= residual_bound,
            f"advance {step}: serialized compensated pressure residual disagrees with the accepted residual")
    require(residual <= target * (1 + 64 * EPSILON),
            f"advance {step}: serialized compensated pressure residual exceeds the original limit")
    return {"raw_rhs_sum": raw_sum, "compatibility_bound": compatibility, "rhs_l2": norm,
            "volume_weighted_mean": mean, "gauge_roundoff_bound": gauge_bound,
            "low_linf": float(np.max(abs(low))),
            "flux_error_linf": flux_errors, "flux_roundoff_bound": flux_limits,
            "reported_single_residual_l2": row["pressure_single_residual_l2"],
            "reported_residual_limit": row["pressure_residual_limit"],
            "serialized_residual_l2": residual, "serialized_raw_rhs_residual_l2": raw_residual,
            "serialized_residual_roundoff_bound": residual_bound}
