"""Exercise the M2 default and strict audit contracts with independent evidence."""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pressure_increment_audit import PRESSURE_RMS_LIMIT, main, pressure_comparison_gates


def snapshot(dt, steps, startup_control=False):
    # Uniform increments with size dt*(1+dt) give O(dt) final differences
    # at fixed time and an exact pressure recurrence on the supplied cells.
    phi = dt*(1+dt)
    p = 0.
    series = []
    for _ in range(steps):
        p += phi
        series.append({'P': [p, -p], 'Phi': [phi, -phi]})
    return {'schema': 'avwis-pressure-increment-v1', 'status': 'PASS',
            'steps': steps, 'dt': dt, 'series': series,
            'update_error': 0., 'momentum_drift': 0., 'max_divergence': 0.,
            'max_full_relative_residual': 0., 'first_step_P_equals_Phi': True,
            'standalone_replay_rejected': True, 'failed_advance_all_state_exact': True,
            'retry_commits_once': True, 'zero_update_idempotent': True,
            'replayed_faces': False, 'startup_projection':
                {'control': startup_control, 'accepted_rhs_linf': 0., 'original_rhs_linf': 2.e-8}}


def mock_run(_args, _name, dt, steps, _instantaneous=False, startup_control=False, **_kwargs):
    return snapshot(dt, steps, startup_control)


class PressureIncrementAuditContract(unittest.TestCase):
    def audit(self, work, raw, budget, matched, strict=False):
        args = ['--exe', 'unused', '--input', 'unused', '--work', work]
        if strict:
            args.append('--require-raw-startup-agreement')
        with ExitStack() as context:
            context.enter_context(patch('pressure_increment_audit.run', side_effect=mock_run))
            context.enter_context(patch('pressure_increment_audit.compare_pressures', side_effect=[raw, budget]))
            context.enter_context(patch('pressure_increment_audit.startup_defect', return_value={'residual_rms': 0.}))
            context.enter_context(patch('pressure_increment_audit.same_faces', return_value=matched))
            context.enter_context(redirect_stdout(io.StringIO()))
            main(args)

    def test_original_first_step_blocks_strict_mode_and_overall_status(self):
        raw = [2*PRESSURE_RMS_LIMIT, 0., 0., 0.]
        for strict in (False, True):
            with self.subTest(strict=strict), tempfile.TemporaryDirectory() as work:
                if strict:
                    with self.assertRaisesRegex(RuntimeError, 'original first-step pressure RMS'):
                        self.audit(work, raw, [0.]*4, [0.]*4, strict=True)
                else:
                    self.audit(work, raw, [0.]*4, [0.]*4)
                evidence = json.loads((Path(work)/'audit.json').read_text())
                self.assertEqual(evidence['status'], 'BLOCKED')
                self.assertEqual(evidence['default_gate'], 'PASS')
                self.assertEqual(evidence['raw_first_step_gate'], 'BLOCKED')
                self.assertEqual(evidence['raw_later_steps_gate'], 'PASS')
                self.assertEqual(evidence['unequal_startup_gate'], 'BLOCKED')
                self.assertEqual(evidence['discrete_pressure_time_gate'], 'PASS')
                self.assertEqual(evidence['physical_pressure_convergence'], 'NOT_TESTED')
                self.assertEqual(evidence['instantaneous_comparison_rms'], raw)

    def test_same_limit_is_inclusive_for_all_comparisons(self):
        result = [PRESSURE_RMS_LIMIT]*4
        with tempfile.TemporaryDirectory() as work:
            self.audit(work, result, result, result, strict=True)
            evidence = json.loads((Path(work)/'audit.json').read_text())
        self.assertEqual(evidence['status'], 'PASS')
        self.assertEqual(evidence['default_gate'], 'PASS')
        self.assertEqual(evidence['raw_first_step_gate'], 'PASS')

    def test_default_checks_later_unmodified_steps_budget_and_replay(self):
        for group, step, gate in [(0, 2, 'raw_later_steps_gate'), (1, 0, 'budget_controlled_gate'),
                                  (2, 0, 'same_faces_gate')]:
            with self.subTest(group=group), tempfile.TemporaryDirectory() as work:
                results = [[0.]*4 for _ in range(3)]
                results[group][step] = 2*PRESSURE_RMS_LIMIT
                with self.assertRaisesRegex(RuntimeError, 'independent budget or identical face multiplier'):
                    self.audit(work, *results)
                evidence = json.loads((Path(work)/'audit.json').read_text())
                self.assertEqual(evidence['status'], 'FAIL')
                self.assertEqual(evidence['default_gate'], 'BLOCKED')
                self.assertEqual(evidence[gate], 'BLOCKED')

    def test_failed_trajectory_does_not_leave_a_previous_pass(self):
        with tempfile.TemporaryDirectory() as work:
            summary = Path(work)/'audit.json'
            summary.write_text('{"status": "PASS"}')
            with patch('pressure_increment_audit.run', return_value={'status': 'FAIL'}):
                with self.assertRaisesRegex(RuntimeError, 'schema/status'):
                    main(['--exe', 'unused', '--input', 'unused', '--work', work])
            self.assertFalse(summary.exists())

    def test_comparisons_cannot_pass_with_missing_or_nonfinite_steps(self):
        zeros = [0.]*4
        with self.assertRaisesRegex(RuntimeError, 'incomplete pressure comparison'):
            pressure_comparison_gates(zeros, zeros[:-1], zeros)
        report = pressure_comparison_gates(zeros, [float('nan'), 0., 0., 0.], zeros)
        self.assertEqual(report['status'], 'FAIL')
        self.assertEqual(report['budget_controlled_gate'], 'BLOCKED')


if __name__ == '__main__':
    unittest.main()
