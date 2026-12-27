"""Synthetic checks of rotor time/azimuth pairing and lagged impulse."""

import unittest

from rotor_refinement import MOMENTS, pair_histories


def history(angles, pressure, viscous, switch):
    rows = []
    for i, (angle, p, v) in enumerate(zip(angles, pressure, viscous)):
        # A swap is a switch even when it leaves the solid count unchanged.
        rows.append(dict(step=i+5, time=float(i), rotor_angle=float(angle),
                         pressure_moment_x=p, viscous_moment_x=v,
                         newly_covered=int(i == switch), newly_revealed=int(i == switch),
                         torque_used=pressure[i-1]+viscous[i-1] if i else 0.))
    return rows


class RotorRefinementTest(unittest.TestCase):
    def setUp(self):
        self.grid54 = history([0, 1, 2, 3], [10, 11, 50, 13], [-1, -2, -3, -4], 2)
        self.grid72 = history([0, 2, 4, 6], [20, 24, 28, 32], [-4, -6, -8, -10], 1)

    def test_native_time_and_common_angle(self):
        result = pair_histories(self.grid54, self.grid72)
        time = result["time"]
        self.assertEqual(time["common_interval"], [0., 3.])
        self.assertEqual(time["statistics"]["switch_sample"]["samples"], 2)
        self.assertEqual(time["statistics"]["switch_bracket"]["samples"], 0)
        self.assertEqual(time["statistics"]["other"]["samples"], 1)
        self.assertEqual([row["difference"][MOMENTS[0]] for row in time["samples"]], [13, -22, 19])
        self.assertEqual([row["difference"][MOMENTS[1]] for row in time["samples"]], [-4, -5, -6])

        phase = result["azimuth"]
        self.assertEqual(phase["common_interval"], [0., 3.])
        self.assertEqual([row["coordinate"] for row in phase["samples"]], [1., 2., 3.])
        self.assertEqual([row["category"] for row in phase["samples"]],
                         ["switch_bracket", "switch_sample", "other"])
        self.assertEqual([row["difference"][MOMENTS[0]] for row in phase["samples"]], [11, -26, 13])
        self.assertEqual([row["difference"][MOMENTS[1]] for row in phase["samples"]], [-3, -3, -3])
        bracket = phase["samples"][0]["grid72"]
        self.assertEqual((bracket["lower_step"], bracket["upper_step"], bracket["fraction"]), (5, 6, .5))
        self.assertAlmostEqual(phase["statistics"]["other"][MOMENTS[0]]["rms"], 13.)

    def test_integral_uses_old_load_and_clips_last_interval(self):
        result = pair_histories(self.grid54, self.grid72)
        time = result["time"]["impulse"]
        self.assertEqual(time["grid54"]["all"]["pressure_impulse"], 71.)
        self.assertEqual(time["grid54"]["switch_steps"]["pressure_impulse"], 11.)
        self.assertEqual(time["grid72"]["all"]["pressure_impulse"], 72.)
        self.assertEqual(time["grid72"]["switch_steps"]["pressure_impulse"], 20.)
        phase = result["azimuth"]["impulse"]
        self.assertEqual(phase["grid72"]["all"]["steps"], 2)
        self.assertEqual(phase["grid72"]["all"]["elapsed_time"], 1.5)
        self.assertEqual(phase["grid72"]["all"]["pressure_impulse"], 32.)
        self.assertEqual(phase["grid72"]["all"]["viscous_impulse"], -7.)
        self.assertEqual(phase["grid72"]["all"]["torque_used_impulse"], 25.)
        self.assertEqual(phase["difference"]["all"]["pressure_impulse"], -39.)

    def test_nonincreasing_azimuth_cannot_be_paired(self):
        self.grid72[2]["rotor_angle"] = self.grid72[1]["rotor_angle"]
        with self.assertRaisesRegex(AssertionError, "azimuth must increase strictly"):
            pair_histories(self.grid54, self.grid72)


if __name__ == "__main__":
    unittest.main()
