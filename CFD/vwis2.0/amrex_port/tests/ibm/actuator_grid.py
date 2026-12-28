"""Engineering grid-refinement diagnostics for scalar values and sampled fields.

The scalar estimate assumes a single leading error term, C*(h/D)**p.
Establishing an asymptotic range requires evidence across grids and control of
other errors, such as time discretization and changing model parameters.
"""

import argparse
import math

import numpy as np


SAFETY_FACTOR = 1.25
ROUND_OFF_ULPS = 32


def _grid_and_data(resolutions, data, *, complex_allowed=False):
    grid = np.asarray(resolutions)
    if grid.ndim != 1 or grid.dtype.kind not in "iuf":
        raise ValueError("resolutions must be a one-dimensional real N = D/h array")
    with np.errstate(over="ignore", invalid="ignore"):
        grid = grid.astype(float, copy=False)
    if not np.isfinite(grid).all() or np.any(grid <= 0) or np.any(grid[1:] <= grid[:-1]):
        raise ValueError("resolutions must be finite, positive and strictly increasing")

    values = np.asarray(data)
    kinds = "iufc" if complex_allowed else "iuf"
    if values.dtype.kind not in kinds or values.ndim == 0 or len(values) != len(grid):
        raise ValueError("each resolution must have one numeric value or sample array")
    with np.errstate(over="ignore", invalid="ignore"):
        values = values.astype(complex if values.dtype.kind == "c" else float, copy=False)
    return grid, values


def _log_ratio(numerator, denominator):
    if numerator < denominator:
        return -_log_ratio(denominator, numerator)
    increment = (numerator - denominator) / denominator
    if math.isfinite(increment):
        return math.log1p(increment)
    return math.log(numerator) - math.log(denominator)


def _log_exprel(x):
    """Evaluate log(expm1(x)/x), including the limit at zero."""
    if abs(x) < .01:
        square = x*x
        return .5*x + square*(1./24. - square/2880.)
    return max(x, 0.) + math.log(-math.expm1(-abs(x))) - math.log(abs(x))


def _positive_order(a, b, excess):
    # The log difference ratio minus its p=0 limit is
    # log(exprel(a*p)) - log(exprel(-b*p)), with a,b the two log grid ratios.
    # exprel(x) = integral_0^1 exp(x*t) dt increases strictly in x. Jensen's
    # inequality gives log(exprel(a*p)) >= a*p/2, hence the upper bracket.
    lower, upper = 0., 2.*excess/a
    while True:
        order = lower + .5*(upper - lower)
        if order == lower or order == upper:
            return order
        if _log_exprel(a*order) - _log_exprel(-b*order) < excess:
            lower = order
        else:
            upper = order


def _richardson_triplet(grid, values):
    n_coarse, n_medium, n_fine = map(float, grid)
    coarse, medium, fine = map(float, values)
    row = dict(n_coarse=n_coarse, n_medium=n_medium, n_fine=n_fine,
               value_coarse=coarse if math.isfinite(coarse) else None,
               value_medium=medium if math.isfinite(medium) else None,
               value_fine=fine if math.isfinite(fine) else None,
               observed_order=None, extrapolated=None, uncertainty_abs=None,
               uncertainty_rel=None, status="non_finite")
    if not np.isfinite(values).all():
        return row

    coarse_delta, fine_delta = coarse - medium, medium - fine
    if not math.isfinite(coarse_delta) or not math.isfinite(fine_delta):
        row["status"] = "overflow"
        return row
    ulp = math.ulp(max(abs(coarse), abs(medium), abs(fine)))
    if min(abs(coarse_delta), abs(fine_delta)) <= ROUND_OFF_ULPS*ulp:
        row["status"] = "near_zero_difference"
        return row
    if (coarse_delta > 0) != (fine_delta > 0):
        row["status"] = "oscillatory"
        return row

    a = _log_ratio(n_medium, n_coarse)
    b = _log_ratio(n_fine, n_medium)
    log_ratio = _log_ratio(abs(coarse_delta), abs(fine_delta))
    log_limit = _log_ratio(a, b)
    excess = log_ratio - log_limit
    # Reject a root near p=0 when the data cannot distinguish it from zero.
    ratio_roundoff = ulp/abs(coarse_delta) + ulp/abs(fine_delta)
    log_roundoff = math.ulp(max(1., abs(log_ratio), abs(log_limit)))
    if excess <= 2.*ratio_roundoff + ROUND_OFF_ULPS*log_roundoff:
        row["status"] = "no_positive_order"
        return row

    order = _positive_order(a, b, excess)
    log_power = b*order
    if log_power < 700.:
        correction = fine_delta/math.expm1(log_power)
    else:
        # Beyond this point the denominator is exp(log_power) to machine precision.
        correction = math.copysign(math.exp(math.log(abs(fine_delta)) - log_power), fine_delta)
    if correction == 0.:
        row["status"] = "underflow"
        return row
    extrapolated = fine - correction
    uncertainty = SAFETY_FACTOR*abs(correction)
    if not math.isfinite(extrapolated) or not math.isfinite(uncertainty):
        row["status"] = "overflow"
        return row

    row.update(observed_order=order, extrapolated=extrapolated, uncertainty_abs=uncertainty)
    zero_tolerance = ROUND_OFF_ULPS*max(ulp, math.ulp(abs(correction)))
    if abs(extrapolated) <= zero_tolerance:
        row["status"] = "near_zero_extrapolated"
    else:
        relative = uncertainty/abs(extrapolated)
        if relative == 0.:
            row["status"] = "underflow"
        else:
            row.update(uncertainty_rel=relative, status="ok")
    return row


def richardson(resolutions, values):
    """Return one scalar Richardson row for each consecutive grid triplet.

    Supply positive N = D/h in increasing order and one real value per grid.
    Invalid grid or array structure raises ValueError. Unavailable estimates
    in otherwise valid rows are None and the status records the reason.
    Fine-grid uncertainty is 1.25 times the absolute Richardson correction.
    Relative uncertainty uses the absolute extrapolated value and is a fraction.
    """
    grid, values = _grid_and_data(resolutions, values)
    if values.ndim != 1:
        raise ValueError("scalar Richardson analysis requires one real scalar per grid")
    return [_richardson_triplet(grid[i:i+3], values[i:i+3]) for i in range(len(grid)-2)]


def _centered_angles(angles, period):
    wrapped = np.asarray(np.fmod(angles, period))
    half = .5*period
    np.subtract(wrapped, period, out=wrapped, where=wrapped >= half)
    np.add(wrapped, period, out=wrapped, where=wrapped < -half)
    return wrapped


def _scaled_magnitudes(samples):
    """Return component scale and magnitudes divided by that scale."""
    real_magnitude = np.abs(samples.real)
    scale = float(np.max(real_magnitude))
    if not np.iscomplexobj(samples):
        return scale, real_magnitude/scale if scale else real_magnitude
    scale = max(scale, float(np.max(np.abs(samples.imag))))
    if scale == 0.:
        return scale, real_magnitude
    return scale, np.hypot(real_magnitude/scale, samples.imag/scale)


def _profile_row(grid, coarse, fine, period):
    row = dict(n_coarse=float(grid[0]), n_fine=float(grid[1]), l2_relative=None,
               linf_absolute=None, status="non_finite")
    if not np.isfinite(coarse).all() or not np.isfinite(fine).all():
        return row

    with np.errstate(over="ignore", under="ignore"):
        if period is None:
            difference = coarse - fine
        else:
            fine = _centered_angles(fine, period)
            difference = _centered_angles(_centered_angles(coarse, period) - fine, period)
        if not np.isfinite(difference).all():
            row["status"] = "overflow"
            return row

        diff_scale, diff_magnitude = _scaled_magnitudes(difference)
        fine_scale, fine_magnitude = _scaled_magnitudes(fine)
        linf = diff_scale*float(np.max(diff_magnitude))
        if math.isfinite(linf):
            row["linf_absolute"] = linf
        if fine_scale == 0.:
            row["status"] = "zero_reference" if math.isfinite(linf) else "overflow"
            return row

        # The scale ratio can overflow or underflow before the norms cancel it.
        # Merge the mantissas and exponents before restoring the overall scale.
        diff_fraction, diff_exponent = math.frexp(diff_scale)
        fine_fraction, fine_exponent = math.frexp(fine_scale)
        norm_ratio = float(np.linalg.norm(diff_magnitude.ravel()) /
                           np.linalg.norm(fine_magnitude.ravel()))
        try:
            relative = math.ldexp((diff_fraction/fine_fraction)*norm_ratio,
                                  diff_exponent - fine_exponent)
        except OverflowError:
            row["status"] = "overflow"
            return row
    if diff_scale > 0. and relative == 0.:
        row["status"] = "underflow"
    else:
        row.update(l2_relative=relative, status="ok" if math.isfinite(linf) else "overflow")
    return row


def profile_differences(resolutions, samples, *, period=None):
    """Return one sample-difference row per adjacent pair of increasing N.

    The caller supplies real or complex arrays sampled at identical physical
    positions, in matching order and shape, on every grid. L2 is unweighted
    and relative to the fine grid. Linf is in the original sample units.
    For real angle arrays, pass their period in those units (2*pi/3 for a
    threefold orientation in radians). Differences use the shortest periodic
    displacement and the fine-grid L2 reference is centered about zero.
    """
    grid, samples = _grid_and_data(resolutions, samples, complex_allowed=True)
    if 0 in samples.shape[1:]:
        raise ValueError("profiles must contain at least one sample")
    if period is not None:
        period_array = np.asarray(period)
        if period_array.ndim != 0 or period_array.dtype.kind not in "iuf" or np.iscomplexobj(samples):
            raise ValueError("periodic samples must be real and have a finite positive period")
        period = float(period_array)
        if not math.isfinite(period) or period <= 0.:
            raise ValueError("periodic samples must be real and have a finite positive period")
    return [_profile_row(grid[i:i+2], samples[i], samples[i+1], period) for i in range(len(grid)-1)]


def self_test():
    grid = np.array([8., 13., 21., 32.])
    for order in (1., 2., 1.5):
        for coefficient in (-4., 4.):
            values = 2. + coefficient/grid**order
            for i, row in enumerate(richardson(grid, values)):
                assert row["status"] == "ok", row
                expected_uncertainty = SAFETY_FACTOR*abs(coefficient)/grid[i+2]**order
                np.testing.assert_allclose([row["observed_order"], row["extrapolated"],
                                            row["uncertainty_abs"], row["uncertainty_rel"]],
                                           [order, 2., expected_uncertainty, expected_uncertainty/2.],
                                           rtol=1.e-11)

    triple = [8., 16., 32.]
    for values, status in (([4., 2., 3.], "oscillatory"),
                           ([4., 4., 3.], "near_zero_difference"),
                           ([4., 3., 2.], "no_positive_order"),
                           ([4., 3.5, 2.], "no_positive_order"),
                           ([4., 3., np.nan], "non_finite"),
                           ([1.7e308, -1.7e308, -1.], "overflow")):
        row, = richardson(triple, values)
        assert row["status"] == status and row["observed_order"] is None, row
    row, = richardson(triple, [4., 2., 1.])
    assert row["status"] == "near_zero_extrapolated" and row["uncertainty_rel"] is None, row
    np.testing.assert_allclose([row["extrapolated"], row["uncertainty_abs"]], [0., 1.25], atol=1.e-14)
    row, = richardson([8., 32., 64.], [3.5, 2., 1.])
    assert row["status"] == "no_positive_order", row
    for invalid_grid in ([8., 8., 32.], [8., 32., 16.], [0., 16., 32.], [8., 16., np.inf]):
        try:
            richardson(invalid_grid, [4., 2., 1.])
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid grid {invalid_grid}")

    row, = profile_differences([8., 16.], [[1j, 2.], [2j, 2.]])
    assert row["status"] == "ok", row
    np.testing.assert_allclose([row["l2_relative"], row["linf_absolute"]], [1./math.sqrt(8.), 1.])
    row, = profile_differences([8., 16.], [[1., 2.], [0., 0.]])
    assert row["status"] == "zero_reference" and row["l2_relative"] is None, row
    assert row["linf_absolute"] == 2., row
    row, = profile_differences([8., 16.], [59., -59.], period=120.)
    np.testing.assert_allclose([row["l2_relative"], row["linf_absolute"]], [2./59., 2.])
    for magnitude in (1.e-300, 1.e300):
        row, = profile_differences([8., 16.], [[magnitude, 0.], [2.*magnitude, 0.]])
        assert row["status"] == "ok", row
        np.testing.assert_allclose(row["l2_relative"], .5)
        np.testing.assert_allclose(row["linf_absolute"], magnitude, atol=0.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    self_test()
    print("Actuator grid diagnostic self-test passed")
