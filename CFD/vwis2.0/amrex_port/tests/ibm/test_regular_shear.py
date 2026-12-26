"""Manufactured triangular shear and Cartesian face-traction checks."""
import unittest

import numpy as np

from regular_shear import NU, grid_faces, split, triangles


class RegularShearTest(unittest.TestCase):
    def test_affine_shear_at_periodic_seam(self):
        n = 8
        tags = np.zeros((6*n, 4*n, n//2))
        u = np.zeros((*tags.shape, 3))
        y = (np.arange(tags.shape[1])+.5)/n-2
        u[..., 0] = 2*y[None, :, None]
        u[..., 1] = 7.
        point = np.array([[.01, 0., .0], [.03, 0., .499]])
        normal = np.array([[0., 1., 0.]]*2)
        weights = np.array([.3, .45])
        for m in (8, 6):
            force = triangles((point, normal, weights), u, tags, n, m)
            for key in ("linear", "quadratic"):
                np.testing.assert_allclose(force[key], [.75*NU*2, 0., 0.], atol=1.e-13)

    def test_quadratic_shear_on_cell_centers(self):
        n = 8
        tags = np.zeros((6*n, 4*n, n//2))
        u = np.zeros((*tags.shape, 3))
        y = (np.arange(tags.shape[1])+.5)/n-2
        u[..., 0] = (2*y+3*y**2)[None, :, None]
        quad = (np.zeros((1, 3)), np.array([[0., 1., 0.]]), np.array([.5]))
        force = triangles(quad, u, tags, n, n)
        self.assertAlmostEqual(force["quadratic"][0], .5*NU*2)
        self.assertGreater(force["linear"][0], force["quadratic"][0])

    def test_grid_traction(self):
        # Square 3x3 forcing footprint around one solid center. Pressure
        # p=x gives -9h² times the unit span with a half-cell sampling shift
        # on each side, hence -12h². Each x side has one one-sided
        # point and two centered points. For u=x² the gradient at x=±h
        # is ±3h or ±2h respectively. Symmetric stress doubles each one.
        result = []
        for n in (8, 12):
            tags = np.zeros((6*n, 4*n, n))
            tags[3:6, 3:6, :] = 1
            tags[4, 4, :] = 3
            u = np.zeros((*tags.shape, 3))
            p = np.broadcast_to((np.arange(6*n)-4)[:, None, None]/n, tags.shape)
            u[..., 0] = p**2
            f = grid_faces(u, p, tags, n)
            self.assertAlmostEqual(f["pressure_x"], -12/n**2)
            self.assertAlmostEqual(f["force_x"], 28*NU/n**2)
            self.assertAlmostEqual(f["x"]["one_sided_fraction"], 1/3)
            result.append(f)
        delta = split(*result, 8, 12)
        self.assertAlmostEqual(sum(delta.values()), 28*NU*(1/12**2-1/8**2))


if __name__ == "__main__":
    unittest.main()
