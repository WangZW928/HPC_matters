"""Measure tip-region vorticity and Q in the synthetic IBM rotor plotfiles."""

import argparse
import json
from pathlib import Path

import numpy as np

from regular_translation_restart import field


NAMES = ["u", "v", "w", "p", "ib_tag", "div"]
DIAMETER = 2.
RADIUS = 1.
AXIAL_BAND = (.125, .5)
RADIAL_BAND = (.85, 1.15)


def read_plot(path):
    header = (path / "Header").read_text().splitlines()
    if (len(header) < 18 or header[1:9] != ["6", *NAMES, "3"]
            or int(header[10]) != 0 or int(header[17]) != 0):
        raise ValueError(f"{path}: expected a single Cartesian level with {', '.join(NAMES)}")
    lo, hi, spacing = (np.asarray(header[i].split(), dtype=float) for i in (11, 12, 16))
    if any(a.shape != (3,) or not np.isfinite(a).all() for a in (lo, hi, spacing)):
        raise ValueError(f"{path}: invalid Cartesian geometry")
    if np.any(hi <= lo) or np.any(spacing <= 0):
        raise ValueError(f"{path}: invalid Cartesian bounds or spacing")
    extent = (hi-lo)/spacing
    cells = np.rint(extent)
    if np.any(cells < 1) or not np.allclose(cells, extent, rtol=1.e-12, atol=1.e-10):
        raise ValueError(f"{path}: Cartesian bounds and spacing disagree")
    shape = tuple(int(n) for n in cells)
    xyz = tuple(a+(np.arange(n)+.5)*dx for a, n, dx in zip(lo, shape, spacing))
    data = field(path / "Level_0", "Cell", grid=shape, cell_components=len(NAMES))
    metadata = dict(step=int(header[15]), time=float(header[9]), shape_xyz=shape,
                    prob_lo_xyz=lo.tolist(), prob_hi_xyz=hi.tolist(), spacing_xyz=spacing.tolist())
    return xyz, spacing, data, metadata


def vortices(velocity, tags, spacing):
    """Return valid[zyx], curl[component,zyx] and Q[zyx] at cell centers."""
    regular = tags == 0
    center = regular[:, 1:-1, 1:-1]
    stencil = (center & regular[:, 1:-1, :-2] & regular[:, 1:-1, 2:]
               & regular[:, :-2, 1:-1] & regular[:, 2:, 1:-1]
               & np.roll(center, 1, axis=0) & np.roll(center, -1, axis=0))
    mask = np.zeros_like(regular)
    mask[:, 1:-1, 1:-1] = stencil

    dx, dy, dz = spacing
    ux, vx, wx = (velocity[:, :, 1:-1, 2:]-velocity[:, :, 1:-1, :-2])/(2*dx)
    uy, vy, wy = (velocity[:, :, 2:, 1:-1]-velocity[:, :, :-2, 1:-1])/(2*dy)
    middle = velocity[:, :, 1:-1, 1:-1]
    uz, vz, wz = (np.roll(middle, -1, axis=1)-np.roll(middle, 1, axis=1))/(2*dz)
    omega = np.full((3, *tags.shape), np.nan)
    for component, derivative in zip(omega, (wy-vz, uz-wx, vx-uy)):
        component[:, 1:-1, 1:-1] = np.where(stencil, derivative, np.nan)
    q_center = -.5*(ux*ux+vy*vy+wz*wz)-(uy*vx+uz*wx+vz*wy)
    q = np.full(tags.shape, np.nan)
    q[:, 1:-1, 1:-1] = np.where(stencil, q_center, np.nan)
    return mask, omega, q


def tip_diagnostics(xyz, mask, omega, q):
    x, y, z = xyz
    y = y[None, :, None]
    z = z[:, None, None]
    radius = np.hypot(y, z)
    normalized_radius = radius/RADIUS
    x_over_d = x[None, None, :]/DIAMETER
    band = ((normalized_radius >= RADIAL_BAND[0]) & (normalized_radius <= RADIAL_BAND[1])
            & (x_over_d >= AXIAL_BAND[0]) & (x_over_d < AXIAL_BAND[1]))
    valid_band = band & mask
    positive_q = q[valid_band & (q > 0)]
    omega_theta = np.divide(y*omega[2]-z*omega[1], radius, out=np.full_like(q, np.nan),
                            where=(radius > 0) & mask)
    report = dict(
        r_over_R=dict(lower=RADIAL_BAND[0], upper=RADIAL_BAND[1], upper_inclusive=True),
        x_over_D=dict(lower=AXIAL_BAND[0], upper=AXIAL_BAND[1], upper_inclusive=False),
        total_cells=int(band.sum()),
        valid_cells=int(valid_band.sum()),
        positive_q_cells=int(positive_q.size),
        max_positive_q=float(positive_q.max()) if positive_q.size else None,
        max_abs_omega_theta=float(np.max(np.abs(omega_theta[valid_band]))) if valid_band.any() else None,
    )
    return omega_theta, report


def analyze(plot, output):
    xyz, spacing, data, grid = read_plot(plot)
    mask, omega, q = vortices(data[:3], data[4], spacing)
    omega_theta, tip = tip_diagnostics(xyz, mask, omega, q)
    report = dict(
        plot=str(plot.resolve()),
        grid=grid,
        total_cells=int(mask.size),
        valid_cells=int(mask.sum()),
        coordinates=dict(rotor_axis="x", rotor_center_xyz=[0., 0., 0.],
                         diameter=DIAMETER, radius=RADIUS,
                         sampling="physical cell centers", array_order="zyx",
                         periodic_xyz=[False, False, True],
                         x_over_D="x/D", r_over_R="hypot(y,z)/R",
                         omega_theta="(y*omega_z-z*omega_y)/hypot(y,z)"),
        stencils=dict(required_tag=0, q_definition="-0.5*tr(grad(u)^2)",
                      invalid="NaN", q_units="inverse time squared", omega_units="inverse time"),
        near_wake_tip=tip,
    )
    output.mkdir()
    np.savez_compressed(output / "fields.npz", x=xyz[0], y=xyz[1], z=xyz[2],
                        mask=mask, omega_x=omega[0], omega_y=omega[1], omega_z=omega[2],
                        omega_theta=omega_theta, Q=q)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


def self_test():
    spacing = (.2, .3, .5)
    nz, ny, nx = 6, 7, 8
    x, y, z = tuple((np.arange(n)-(n-1)/2)*dx for n, dx in zip((nx, ny, nz), spacing))
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    tags = np.zeros((nz, ny, nx))
    rotation = (2., -3., 4.)
    a, b, c = rotation
    velocity = np.stack((b*zz-c*yy, c*xx-a*zz, a*yy-b*xx))
    mask, omega, q = vortices(velocity, tags, spacing)
    np.testing.assert_equal(mask[:, 1:-1, 1:-1].all(), True)
    np.testing.assert_equal(mask.sum(), nz*(ny-2)*(nx-2))
    interior = mask.copy()
    interior[[0, -1]] = False  # A linear velocity in z is discontinuous at this seam.
    expected = np.broadcast_to(2*np.asarray(rotation)[:, None], omega[:, interior].shape)
    np.testing.assert_allclose(omega[:, interior], expected, rtol=0, atol=1.e-13)
    np.testing.assert_allclose(q[interior], np.dot(rotation, rotation), rtol=0, atol=1.e-13)

    tags[1, 2, 2] = 1
    tags[0, 5, 5] = 3
    expected_mask = mask.copy()
    for k, j, i in ((1, 2, 2), (0, 5, 5)):
        for dk, dj, di in ((0, 0, 0), (-1, 0, 0), (1, 0, 0), (0, -1, 0),
                           (0, 1, 0), (0, 0, -1), (0, 0, 1)):
            expected_mask[(k+dk) % nz, j+dj, i+di] = False
    velocity[:, tags != 0] = 1.e6
    actual, filtered_omega, filtered_q = vortices(velocity, tags, spacing)
    np.testing.assert_array_equal(actual, expected_mask)
    np.testing.assert_array_equal(filtered_omega[:, actual], omega[:, actual])
    np.testing.assert_array_equal(filtered_q[actual], q[actual])
    np.testing.assert_equal(np.isnan(filtered_omega[:, ~actual]).all(), True)
    np.testing.assert_equal(np.isnan(filtered_q[~actual]).all(), True)

    dz = spacing[2]
    theta = (zz-z[0])*(2*np.pi/(nz*dz))
    velocity = np.stack((2*np.sin(theta), -3*np.cos(theta), 4*xx+5*yy))
    mask, omega, q = vortices(velocity, np.zeros_like(tags), spacing)
    centered_wave = np.sin(2*np.pi/nz)/dz
    uz = 2*centered_wave*np.cos(theta)
    vz = 3*centered_wave*np.sin(theta)
    expected_omega = np.stack((5-vz, uz-4, np.zeros_like(theta)))
    np.testing.assert_allclose(omega[:, mask], expected_omega[:, mask], rtol=0, atol=1.e-13)
    np.testing.assert_allclose(q[mask], (-4*uz-5*vz)[mask], rtol=0, atol=1.e-13)

    xyz = (np.array([.24, .25, .75, 1.]), np.array([.85, 1.15, 1.16]), np.array([0.]))
    mask = np.ones((1, 3, 4), dtype=bool)
    mask[0, 1, 2] = False
    omega = np.zeros((3, *mask.shape))
    omega[2, 0, 0, 2] = -4
    q = np.full(mask.shape, 99.)
    q[0, 0, 1:3] = [2., -50.]
    q[0, 1, 1] = 3.
    tangent, tip = tip_diagnostics(xyz, mask, omega, q)
    np.testing.assert_allclose(tangent[0, 0, 2], -4.)
    for key, expected in (("total_cells", 4), ("valid_cells", 3), ("positive_q_cells", 2),
                          ("max_positive_q", 3.), ("max_abs_omega_theta", 4.)):
        np.testing.assert_allclose(tip[key], expected)
    print("Rigid rotation, IBM tag stencils, periodic derivatives and tip statistics passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="single rotor plotfile directory")
    parser.add_argument("--out", type=Path, help="new directory for summary.json and fields.npz")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        if args.plot is not None or args.out is not None:
            parser.error("--self-test runs separately from --plot and --out")
        self_test()
    elif args.plot is None or args.out is None:
        parser.error("provide both --plot and --out, or use --self-test")
    else:
        analyze(args.plot, args.out)


if __name__ == "__main__":
    main()
