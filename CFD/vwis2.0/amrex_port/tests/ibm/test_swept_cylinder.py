import math
import unittest

from cylinder_audit import H, SPAN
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
