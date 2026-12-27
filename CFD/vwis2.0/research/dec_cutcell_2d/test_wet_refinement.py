"""Test the face-history acceptance rule without running the flow solver."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest import TestCase, main
from unittest.mock import patch

from verify_wet import main as verify


def endpoint(n, steps, rms):
    return dict(case='vortex', n=n, steps=steps, step=steps, velocity_rms=rms)


class WetRefinementTest(TestCase):
    def run_check(self, rows, *flags):
        with (patch('verify_wet.verify', return_value=rows),
              redirect_stdout(StringIO()) as report, redirect_stderr(StringIO()) as errors):
            status = verify(['unused', '--full', '--face-history', *flags])
        return status, report.getvalue(), errors.getvalue()

    def test_decreasing_time_and_space(self):
        rows = [endpoint(16, 8, 0.004), endpoint(16, 16, 0.003),
                endpoint(32, 8, 0.002), endpoint(32, 16, 0.001)]
        # Earlier steps and uniform-flow rows must not enter the trend.
        rows.extend([dict(endpoint(16, 16, 0.005), step=1),
                     dict(endpoint(32, 8, 0.006), case='uniform')])
        status, report, _ = self.run_check(rows, '--strict-refinement', 'both')
        self.assertEqual(status, 0)
        self.assertIn('time refinement at fixed n=16', report)
        self.assertIn('space refinement at fixed steps=8', report)

    def test_time_regression_does_not_fail_space_gate(self):
        for finer in (0.003, 0.004):
            with self.subTest(finer=finer):
                rows = [endpoint(16, 8, 0.003), endpoint(16, 16, finer),
                        endpoint(32, 8, 0.002), endpoint(32, 16, 0.001)]
                self.assertEqual(self.run_check(rows)[0], 0)
                self.assertEqual(self.run_check(rows, '--strict-refinement', 'space')[0], 0)
                status, report, errors = self.run_check(rows, '--strict-refinement', 'time')
                self.assertEqual(status, 1)
                self.assertIn('not decreasing', report)
                self.assertIn('failed for time', errors)

    def test_joint_refinement_cannot_satisfy_either_gate(self):
        rows = [endpoint(16, 4, 0.004), endpoint(32, 8, 0.002), endpoint(64, 16, 0.001)]
        status, report, errors = self.run_check(rows, '--strict-refinement', 'both')
        self.assertEqual(status, 1)
        self.assertIn('time refinement has no comparable levels', report)
        self.assertIn('space refinement has no comparable levels', report)
        self.assertIn('failed for time, space', errors)


if __name__ == '__main__':
    main()
