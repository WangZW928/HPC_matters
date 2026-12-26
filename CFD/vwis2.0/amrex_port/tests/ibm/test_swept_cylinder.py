import math
import unittest

import numpy as np

from cylinder_audit import H, NX, NY, SPAN
from swept_projection import LEFT, VERTICAL_FLOW, net, surface_force, weights
from swept_history import advection, vortex
from face_budget import aperture
from mask_threshold import first_transition
from swept_cylinder import columns, metrics, solid_areas, swept_flux


class SweptTest(unittest.TestCase):
    def test_reversal_and_no_motion(self):
        polygons = columns()
        for poly in polygons.values():
            self.assertEqual(swept_flux(poly, .25, .14, .14), 0)
            self.assertAlmostEqual(swept_flux(poly, -.375, .03, -.05),
                                   -swept_flux(poly, -.375, -.05, .03), places=15)
        self.assertEqual(metrics(polygons, 0., 0.)['cut_l1'], 0.)
        with self.assertRaisesRegex(ValueError, 'outside'):
            solid_areas(polygons, 2.)

    def test_uniform_translation_of_rectangle(self):
        # A partially blocked face, with the wall crossing mid-step.
        rectangle = [(0., 0.), (H/2, 0.), (H/2, H), (0., H)]
        self.assertAlmostEqual(swept_flux(rectangle, H, -H/4, H/4), 3*H**2/8)
        self.assertAlmostEqual(swept_flux(rectangle, -H, -H/4, H/4), H**2/2)

    def test_shared_face_aperture(self):
        # Across x=0 the vertical chord runs exactly from -.5 to .5.
        for dy in (.01, .03):
            self.assertAlmostEqual(aperture(15, 12, 0, 1, dy), dy/H)
            self.assertEqual(aperture(15, 12, 0, 1, dy), aperture(16, 12, 0, -1, dy))
        self.assertEqual(aperture(16, 16, 1, 1, 0.), 0.)
        self.assertEqual(aperture(16, 10, 1, 1, 0.), 1.)

    def test_chord_crossing_and_reversal(self):
        polygons = columns()
        # At x=0 the lower end of the chord crosses y=-.5 halfway
        # through the step. Integrate the triangular opening in time.
        idx = 12*(NX-1)+15
        direct = weights(polygons, -.03, .03)
        reverse = weights(polygons, .03, -.03)
        self.assertAlmostEqual(direct[idx], .03/(4*H), places=13)
        self.assertTrue((direct == reverse).all())
        self.assertAlmostEqual(weights(polygons, .01, .01)[idx], .01/H, places=13)
        # Compare horizontal openings to the independently clipped area.
        for i, poly in polygons.items():
            for j in range(1, NY):
                flux = swept_flux(poly, -2+j*H, -.03, .03)
                k = NY*(NX-1)+(j-1)*NX+i
                self.assertAlmostEqual(direct[k], flux/(.06*H), places=13)

    def test_annulus_flux_and_mac_advection(self):
        for shift in (0., -.18, .18):
            flow = vortex(shift, .35)
            self.assertLess(np.max(abs(net(flow))), 1.e-14)
            self.assertLess(np.max(abs(flow[weights(columns(), shift, shift) < 1.])), 1.e-14)
        # Rigid rotation gives -(x,y) plus the background transport.
        j, i = np.divmod(LEFT, NX)
        x = -2.+H*(i+.5)
        y = -2.+H*(j+.5)
        velocity = np.where(VERTICAL_FLOW, x, -y)
        expected = np.where(VERTICAL_FLOW, -(y+.5*H), -(x+.5*H)-.25)
        interior = (i > 0) & (i < NX-2) & (j > 0) & (j < NY-2)
        np.testing.assert_allclose(advection(velocity, .25)[interior], expected[interior],
                                   rtol=0., atol=1.e-14)

    def test_constant_pressure_has_no_resultant(self):
        w = weights(columns(), -.01, .02)
        for force in surface_force(np.full(NX*NY, 3.), np.ones(NX*NY, dtype=bool), w, .005):
            self.assertLess(np.max(abs(force)), 1.e-13)

    def test_threshold_and_resolution(self):
        threshold = first_transition()
        polygons = columns()
        a, b = [metrics(polygons, threshold-eps, threshold+eps) for eps in (1.e-6, 1.e-7)]
        self.assertEqual(a['mask_l1'], b['mask_l1'])
        self.assertEqual(b['mask_l1'], 2*H**2*SPAN)
        self.assertTrue(math.isclose(a['cut_l1'], 10*b['cut_l1'], rel_tol=1.e-8))
        self.assertLess(b['cut_gcl'], 1.e-12)
        self.assertGreater(b['mask_gcl'], .99)


if __name__ == '__main__':
    unittest.main()
