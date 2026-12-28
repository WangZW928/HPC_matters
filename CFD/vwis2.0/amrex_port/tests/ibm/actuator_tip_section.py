"""Sample the NREL 5 MW tip region on common physical stations across grids."""

import argparse
import math

import numpy as np
from scipy.ndimage import map_coordinates

from actuator_vortex import D, THETA, U, harmonic


X_D = np.linspace(.125, .5, 25)
R_R = np.linspace(.85, 1.15, 49)


def sample(coords, cells):
    """Return arrays for the same physical annulus on every Cartesian mesh.

    coords holds uniform cell-centre axes (x/D, y/D, z/D) in the rotor frame.
    cells holds the eleven native plot components as [component, z, y, x].
    The annulus must lie within the bounds of the cell centres on all axes.

    x_D, r_R and theta_rad are the axial, radial and angular axes. The signed
    fields q and omega_theta are indexed by (x, radius, theta) and scaled by
    (D/U)**2 and D/U, respectively. Theta is measured from +y toward +z.

    q_ring (x, theta) is the radial maximum of positive Q. Its angular mean
    and third Fourier coefficient are q_ring_mean and c3. f3 is the ratio of
    abs(c3) to q_ring_mean. strong marks the stations with f3 >= .1 and
    abs(c3) > 1.e-8. phase_rad is -arg(c3)/3 at those stations. A fit over
    the initial run of n_winding strong stations gives pitch_D when there
    are at least three stations and a nonzero fitted slope.

    q_pos_area integrates positive Q over the annulus with dA/D**2.
    omega_theta_dr integrates the signed angular mean with dr/D.
    q_peak and its coordinates describe the largest sampled positive Q.
    q_peak_width_D is the radial full width at half maximum divided by D
    along the peak azimuth. It measures width along a fixed radial cut.
    A diameter normal to the vortex centreline requires a different cut.
    All metrics are indexed by x except q_ring and the scalar arrays
    n_winding and pitch_D. Missing phases, pitch, peak locations or widths
    are NaN.
    """
    axes = tuple(np.asarray(axis, dtype=float) for axis in coords)
    if len(axes) != 3 or any(axis.ndim != 1 or axis.size < 2 for axis in axes):
        raise ValueError("expected three cell-centre coordinate axes (x, y, z)")
    if cells.shape != (11, *(axis.size for axis in reversed(axes))):
        raise ValueError("expected cells[11, z, y, x] matching the coordinate axes")

    spacing = [axis[1]-axis[0] for axis in axes]
    for axis, step in zip(axes, spacing):
        if step <= 0 or not np.isfinite(axis).all() or not np.allclose(np.diff(axis), step, rtol=1.e-8, atol=0.):
            raise ValueError("expected finite, uniformly increasing coordinate axes")
    x, y, z = axes
    dx, dy, dz = spacing

    radius = .5*R_R[:, None]  # r/D
    cos_theta, sin_theta = np.cos(THETA), np.sin(THETA)
    shape = (X_D.size, R_R.size, THETA.size)
    points = np.empty((3, *shape[1:]))
    points[0] = (radius*sin_theta-z[0])/dz
    points[1] = (radius*cos_theta-y[0])/dy
    q = np.empty(shape)
    omega_theta = np.empty(shape)
    omega_z = np.empty(shape[1:])
    q_scale = (D/U)**2
    omega_scale = D/U
    for i, ix in enumerate((X_D-x[0])/dx):
        points[2].fill(ix)
        map_coordinates(cells[10], points, output=q[i], order=1, mode="constant", cval=np.nan, prefilter=False)
        q[i] *= q_scale
        # Interpolate both Cartesian components before projecting onto e_theta.
        map_coordinates(cells[8], points, output=omega_theta[i], order=1, mode="constant", cval=np.nan, prefilter=False)
        map_coordinates(cells[9], points, output=omega_z, order=1, mode="constant", cval=np.nan, prefilter=False)
        omega_theta[i] *= -sin_theta
        omega_z *= cos_theta
        omega_theta[i] += omega_z
        omega_theta[i] *= omega_scale
        if not np.isfinite(q[i]).all() or not np.isfinite(omega_theta[i]).all():
            raise ValueError(f"nonfinite annulus sample at x/D={X_D[i]:.6f}")

    return dict(x_D=X_D.copy(), r_R=R_R.copy(), theta_rad=THETA.copy(),
                q=q, omega_theta=omega_theta, **_section_metrics(q, omega_theta))


def _section_metrics(q, omega_theta):
    """Reduce fields on the fixed sampling grid to station diagnostics."""
    radius = .5*R_R  # r/D for both quadrature weights
    # Clipping commutes with the radial maximum and follows interpolation.
    q_ring = np.maximum(q.max(axis=1), 0.)
    c3, q_ring_mean = harmonic(q_ring)
    amp = np.abs(c3)
    f3 = np.divide(amp, q_ring_mean, out=np.zeros_like(amp), where=q_ring_mean > 0.)
    strong = (f3 >= .1) & (amp > 1.e-8)
    phase_rad = np.where(strong, -np.angle(c3)/3, np.nan)

    # Unwrapping can only follow a contiguous sequence starting at the first station.
    n_winding = np.count_nonzero(np.logical_and.accumulate(strong))
    phase_unwrapped_rad = np.full_like(X_D, np.nan)
    pitch_D = np.array(np.nan)
    if n_winding >= 3:
        angle = -np.unwrap(np.angle(c3[:n_winding]))/3
        phase_unwrapped_rad[:n_winding] = angle
        slope = np.polyfit(X_D[:n_winding], angle, 1)[0]
        if abs(slope) > 1.e-8:
            pitch_D[...] = math.tau/abs(slope)

    q_peak = q_ring.max(axis=1)
    radial, azimuth = np.unravel_index(q.reshape(len(X_D), -1).argmax(axis=1), q.shape[1:])
    q_peak_r_R = np.where(q_peak > 0., R_R[radial], np.nan)
    q_peak_theta_rad = np.where(q_peak > 0., THETA[azimuth], np.nan)

    # Periodic angular means and trapezoidal radial quadrature. For Q the
    # polar area element is (r/D) * d(r/D) * dtheta. For omega_theta retain
    # the signed angular mean and integrate over the radial line d(r/D).
    q_pos_area = np.empty_like(X_D)
    q_peak_width_D = np.full_like(X_D, np.nan)
    for i, section in enumerate(q):
        q_pos_area[i] = math.tau*np.trapz(np.maximum(section, 0.).mean(axis=1)*radius, radius)
        if q_peak[i] <= 0.:
            continue

        # The nearest crossing on each side brackets the peak even when the
        # radial cut contains multiple peaks. Interpolate on the signed Q cut.
        profile = section[:, azimuth[i]]
        peak_index = radial[i]
        half_height = .5*q_peak[i]
        inner = np.flatnonzero(profile[:peak_index] <= half_height)
        outer = np.flatnonzero(profile[peak_index+1:] <= half_height)
        if inner.size and outer.size:
            lo = inner[-1]
            hi = peak_index+1+outer[0]
            inner_radius = np.interp(half_height, profile[lo:lo+2], radius[lo:lo+2])
            outer_radius = np.interp(half_height, profile[hi-1:hi+1][::-1], radius[hi-1:hi+1][::-1])
            q_peak_width_D[i] = outer_radius-inner_radius
    omega_theta_dr = np.trapz(omega_theta.mean(axis=2), radius, axis=1)

    return dict(q_ring=q_ring, q_ring_mean=q_ring_mean, c3=c3, f3=f3, strong=strong,
                phase_rad=phase_rad, phase_unwrapped_rad=phase_unwrapped_rad,
                n_winding=np.asarray(n_winding), pitch_D=pitch_D,
                q_peak=q_peak, q_peak_r_R=q_peak_r_R, q_peak_theta_rad=q_peak_theta_rad,
                q_peak_width_D=q_peak_width_D, q_pos_area=q_pos_area, omega_theta_dr=omega_theta_dr)


def self_test():
    """Check trilinear interpolation, signed projection, integrals and winding."""
    x = -.093+.086*np.arange(11)
    y = -.75+.088*np.arange(18)
    z = -.82+.114*np.arange(15)
    cells = np.zeros((11, z.size, y.size, x.size))
    # Multilinear in Cartesian coordinates and exact under trilinear sampling.
    cells[10] = (x-.37)*(1.+y[None, :, None]*z[:, None, None])*(U/D)**2
    cells[8] = -(1.-4.*x)*z[:, None, None]*U/D
    cells[9] = (1.-4.*x)*y[None, :, None]*U/D

    state = sample((x, y, z), cells)
    radius = .5*R_R
    y_sample = radius[:, None]*np.cos(THETA)
    z_sample = radius[:, None]*np.sin(THETA)
    q = (X_D-.37)[:, None, None]*(1.+y_sample*z_sample)
    omega_theta = (1.-4.*X_D)[:, None, None]*radius[None, :, None]
    np.testing.assert_allclose(state["q"], q, atol=1.e-14)
    np.testing.assert_allclose(state["omega_theta"], np.broadcast_to(omega_theta, q.shape), atol=1.e-14)
    radial_integral = (radius[-1]**2-radius[0]**2)/2
    np.testing.assert_allclose(state["omega_theta_dr"], (1.-4.*X_D)*radial_integral, atol=1.e-14)
    positive_q = np.maximum(X_D-.37, 0.)
    np.testing.assert_allclose(state["q_pos_area"], math.tau*radial_integral*positive_q, atol=1.e-14)
    np.testing.assert_allclose(state["q_peak"], positive_q*(1.+radius[-1]**2/2), atol=1.e-14)
    np.testing.assert_allclose(state["q_peak_r_R"], np.where(X_D > .37, R_R[-1], np.nan))

    slope = -10.
    orientation = .42+slope*(X_D-X_D[0])
    amplitude = np.ones_like(X_D)
    amplitude[16] = .2
    ring = 2.+amplitude[:, None]*np.cos(3.*(THETA-orientation[:, None]))
    ring[18] *= 1.e-10
    radial_profile = 1.-6.*(radius-.5)**2
    q = ring[:, None, :]*radial_profile[None, :, None]
    state = _section_metrics(q, np.zeros_like(q))
    np.testing.assert_allclose(state["q_ring"], ring, atol=2.e-15)
    np.testing.assert_allclose(state["q_peak_r_R"], 1.)
    scale = np.ones_like(X_D)
    scale[18] = 1.e-10
    np.testing.assert_allclose(state["c3"], .5*scale*amplitude*np.exp(-3j*orientation), atol=2.e-15)
    strong = np.ones_like(X_D, dtype=bool)
    strong[[16, 18]] = False
    np.testing.assert_array_equal(state["strong"], strong)
    np.testing.assert_allclose(np.exp(3j*state["phase_rad"][strong]), np.exp(3j*orientation[strong]), atol=2.e-15)
    np.testing.assert_array_equal(state["n_winding"], 16)
    np.testing.assert_allclose(state["pitch_D"], math.tau/abs(slope), atol=1.e-14)
    unwrapped = np.where(np.arange(X_D.size) < 16, orientation, np.nan)
    np.testing.assert_allclose(state["phase_unwrapped_rad"], unwrapped, atol=1.e-14)
    np.testing.assert_array_equal(np.isnan(state["phase_rad"]), ~strong)

    q = np.full_like(q, -1.)
    azimuth = 23
    # Two crossings fall between radial points. Secondary peaks beyond
    # those crossings and high values at another azimuth are also present.
    q[0, 19:30, azimuth] = [8., 9., 8., 2., 7., 10., 8., 4., 8., 9., 6.]
    q[0, :, azimuth+1] = 8.
    # An interior peak truncated on one side, a peak on the boundary and
    # a profile that stays above half height on both sides.
    q[1, :25, azimuth] = 8.
    q[1, 24, azimuth] = 10.
    q[2, 0, azimuth] = 10.
    q[3, :, azimuth] = 8.
    q[3, 24, azimuth] = 10.
    # A half-height sample exactly on the boundary completes the crossing.
    q[4, :3, azimuth] = [5., 10., 5.]
    state = _section_metrics(q, np.zeros_like(q))
    expected_width = np.full_like(X_D, np.nan)
    expected_width[0] = (1.4+1.75)*(radius[1]-radius[0])
    expected_width[4] = radius[2]-radius[0]
    np.testing.assert_allclose(state["q_peak_width_D"], expected_width, atol=1.e-14)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    self_test()
    print("Tip-section interpolation, projection, integrals, winding and peak widths passed.")


if __name__ == "__main__":
    main()
