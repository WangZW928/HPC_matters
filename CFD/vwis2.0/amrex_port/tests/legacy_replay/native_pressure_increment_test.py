"""Manufactured stretched-cell tests for the independent VWiS pressure audit."""

from copy import deepcopy
import math
import unittest

import numpy as np

import native_pressure_increment as increment
from bump_channel_pressure import advancement_identities
from native_stage import compare_amrex
from native_time import validate_candidate
from native_time_test import paired_candidate_fixture


def stretched_channel():
    y = np.array([0.0, 0.25, 0.25 + 2.0**-20, 0.25 + 2.0**-19, 1.0])
    x = z = np.linspace(0.0, 1.0, 5)
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    nodes = np.stack((xx, yy, zz), axis=-1)
    cell_shape = (4, 4, 4)
    dy = np.diff(y)
    volume = np.broadcast_to(dy[None, :, None] / 16, cell_shape)
    values = np.array([1., 1., 1., -sum(dy[:3]) / dy[-1]])
    tail = np.array([0., 2.0**-54, -2.0**-54, 0.])
    high = np.broadcast_to(values[None, :, None], cell_shape).copy()
    low = np.broadcast_to(tail[None, :, None], cell_shape).copy()
    previous = -high
    pressure = low.copy()
    impulse = 0.125

    # Separable Cartesian pressure varying only along J. Each J face has
    # area 1/16 and the normal face basis is the centered node separation.
    distance = 0.5 * (y[2:] - y[:-2])
    difference = np.diff(values) + np.diff(tail)
    j_flux = np.pad(difference * (impulse / 16) / distance, 1)
    predictor = [np.zeros((4, 4, 5)), np.broadcast_to(j_flux[None, :, None], (4, 5, 4)).copy(),
                 np.zeros((5, 4, 4))]
    corrected = [np.zeros_like(f) for f in predictor]
    options = {"pressure_absolute_tolerance": 1e-12, "pressure_relative_tolerance": 1e-12}
    rhs = -np.diff(predictor[1], axis=1) / impulse
    rhs -= math.fsum(rhs.flat) / rhs.size
    target = max(options["pressure_absolute_tolerance"], options["pressure_relative_tolerance"] *
                 float(np.linalg.norm(rhs.ravel())))
    row = {"step": 2, "pressure_compensated_increment": True, "pressure_residual_l2": 0.0,
           "pressure_single_residual_l2": 1e-10, "pressure_residual_limit": target, "inlet_flux": 0.0}
    return row, options, high, low, previous, pressure, predictor, corrected, volume, increment.build_metrics(nodes), impulse


class PressureIncrementTest(unittest.TestCase):
    def test_twofold_increment_in_a_thin_layer(self):
        arguments = stretched_channel()
        evidence = increment.audit_increment(*arguments)
        self.assertGreater(evidence["low_linf"], 0)
        self.assertLess(evidence["serialized_residual_l2"], 1e-14)
        self.assertLess(max(evidence["flux_error_linf"]), 1e-16)
        # A component lost from the old-plus-new accumulation is observable
        # even if the nonoverlap condition leaves the rounded Phi unchanged.
        self.assertTrue(np.array_equal(arguments[2] + arguments[3], arguments[2]))
        self.assertTrue(np.array_equal(increment.exact_sum(arguments[4], arguments[2], arguments[3]), arguments[5]))

    def test_missing_or_malformed_metadata(self):
        row = stretched_channel()[0]
        self.assertTrue(increment.validate_metadata({**row, "phi_low": [0.]}, full=True, supported=True))
        self.assertTrue(increment.validate_metadata(row, full=False, supported=True))
        self.assertFalse(increment.validate_metadata({"step": 1}, full=True, supported=True))
        for key, value, message in (
            ("pressure_compensated_increment", 1, "unexpected compensated pressure fields"),
            ("pressure_residual_limit", float("inf"), "invalid compensated pressure residuals"),
            ("pressure_single_residual_l2", -1.0, "invalid compensated pressure residuals"),
            ("pressure_residual_l2", 1e-5, "invalid compensated pressure residuals"),
            ("pressure_residual_limit", 1.0, "invalid compensated pressure residuals"),
            ("step", 0, "requires an accepted full-mesh"),
            ("phi_low", [], "unexpected compensated pressure fields"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, message):
                increment.validate_metadata({**row, key: value}, full=False, supported=True)
        for key in increment.COMPENSATION_SCALARS:
            with self.subTest(missing=key), self.assertRaisesRegex(RuntimeError, "incomplete"):
                increment.validate_metadata({name: value for name, value in row.items() if name != key},
                                            full=False, supported=True)
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            increment.validate_metadata(row, full=True, supported=True)
        with self.assertRaisesRegex(RuntimeError, "requires an accepted full-mesh"):
            increment.validate_metadata(row, full=False, supported=False)

    def test_altered_increment_pressure_flux_and_gauge(self):
        arguments = list(stretched_channel())
        for name in ("overlap", "nonfinite", "lost pressure term", "lost gradient term", "shifted gauge",
                     "altered face", "forged limit", "forged residual"):
            with self.subTest(name=name):
                case = deepcopy(arguments)
                if name == "overlap":
                    case[3][0, 1, 0] = 1e-12
                    error = "overlapping compensated pressure"
                elif name == "nonfinite":
                    case[3][0, 1, 0] = float("nan")
                    error = "nonfinite or overlapping"
                elif name == "lost pressure term":
                    case[5] = case[4] + case[2]
                    error = "rounded P"
                elif name == "lost gradient term":
                    case[3].fill(0)
                    case[5].fill(0)
                    error = "does not reproduce corrected J flux"
                elif name == "shifted gauge":
                    case[2] += 0.125
                    case[5] = increment.exact_sum(case[4], case[2], case[3])
                    error = "nonzero volume gauge"
                elif name == "altered face":
                    case[7][0][1, 0, 1] += 1e-10
                    error = "does not reproduce corrected I flux"
                elif name == "forged limit":
                    case[0]["pressure_residual_limit"] *= 1.1
                    error = "changed the original residual limit"
                else:
                    case[0]["pressure_residual_l2"] = case[0]["pressure_residual_limit"] * 0.75
                    error = "serialized compensated pressure residual disagrees"
                with self.assertRaisesRegex(RuntimeError, error):
                    increment.audit_increment(*case)

    def test_residual_roundoff_bound_does_not_relax_the_original_limit(self):
        arguments = list(stretched_channel())
        row, options, _, _, _, _, predictor, corrected, _, _, impulse = arguments
        options["pressure_relative_tolerance"] = 0.0
        row["pressure_residual_limit"] = options["pressure_absolute_tolerance"]
        baseline = increment.audit_increment(*arguments)
        limit = row["pressure_residual_limit"]
        excess = baseline["serialized_residual_roundoff_bound"] / 8
        delta = (limit + excess) * impulse / math.sqrt(2.0)
        predictor[1][0, 2, 0] += delta
        corrected[1][0, 2, 0] = delta
        row["pressure_residual_l2"] = limit
        with self.assertRaisesRegex(RuntimeError, "serialized compensated pressure residual exceeds the original limit"):
            increment.audit_increment(*arguments)

    def test_shared_validator_limits_compact_to_scalars(self):
        config, data, _, _, report = paired_candidate_fixture()
        validate_candidate(report, config, data[2], compact=True)
        row = report["series"][1]
        row.update(pressure_compensated_increment=True, pressure_residual_limit=1e-13,
                   pressure_single_residual_l2=2e-12)
        validate_candidate(report, config, data[2], compact=True)
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            validate_candidate(report, config, data[2])
        row["phi_low"] = [0.] * data[2].size
        validate_candidate(report, config, data[2])
        with self.assertRaisesRegex(RuntimeError, "unexpected compensated pressure fields"):
            validate_candidate(report, config, data[2], compact=True)
        with self.assertRaisesRegex(RuntimeError, "requires an accepted full-mesh"):
            validate_candidate(report, {**config, "dataset": "buffered_nasa"}, data[2])

    def test_ordinary_stage_requires_the_full_twofold_audit(self):
        with self.assertRaisesRegex(RuntimeError, "native_time.py audit"):
            compare_amrex({"phi_low": [0.]}, None, None, None, None, None)
        with self.assertRaisesRegex(RuntimeError, "native_time.py audit"):
            advancement_identities({"phi_low": [0.]}, None, None, None, None, None, 1)


if __name__ == "__main__":
    unittest.main()
