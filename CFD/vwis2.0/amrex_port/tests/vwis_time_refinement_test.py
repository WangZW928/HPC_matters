#!/usr/bin/env python3
"""Rejection tests for the warped-channel temporal refinement audit."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from vwis_time_refinement import SOLVER_CONTROLS, check_report, read_fields, second_order


def trajectory(scheme):
    bdf2 = scheme == "vwis_bdf2"
    cn_clocks = [.0025, .0075, .0125, .0175, .0225, .0275, .0325, .0375]
    bdf2_clocks = [.0025, .01, .015, .02, .025, .03, .035, .04]
    clocks = bdf2_clocks if bdf2 else cn_clocks
    initial = {"energy": .001, "pressure_rms": 0., "pressure_mean": 0., "net_volume_flux": 0.,
               "max_divergence": 0., "max_wall_flux": 0., "max_wall_velocity": 0.}
    series = [
        {**initial, "energy": .0009, "pressure_rms": .002,
         "step": step, "time": .005*step, "pressure_time": stamp, "time_scheme": scheme if step > 1 else "vwis_cn",
         "time_coefficient": 1.5 if bdf2 and step > 1 else 1, "advance_status": "Converged",
         "iterations": 3, "pressure_iterations": 5, "linear_iterations": 4, "nonlinear_evaluations": 4,
         "rejected_steps": 0, "initial_residual_l2": 1e-4, "final_residual_l2": 1e-16, "momentum_defect": 1e-17,
         "fixed_point_error": 1e-17, "pressure_residual_l2": 1e-17, "solver_max_divergence": 0.,
         "solver_max_boundary_flux_error": 0., "min_spacing": .06, "cfl_dt": .5}
        for step, stamp in enumerate(clocks, 1)
    ]
    return {
        **SOLVER_CONTROLS,
        "schema": "avwis-general-flow-v2" if bdf2 else "avwis-general-flow-v1",
        "status": "COMPLETED", "initial_step": 0, "stop_after": 8, "steps": 8, "series": series,
        "time_scheme": scheme, "nonlinear_solver": "newton_gmres", "mapping": "warped_periodic_channel",
        "grid_fingerprint": "warped-periodic-channel-v1", "grid_blocks": [], "n_cell": [12]*3, "box_count": 8,
        "backend": "CPU", "ranks": 1, "dt": .005, "viscosity": .01, "st": 1,
        "energy_constraint": False, "local_conservation": False, "vwis_zero_padded_restart": False,
        "velocity_authority": "integrated_face_flux", "pressure_operator": "general_face",
        "pressure_preconditioner": "normal_ldlt", "relative_area_closure": 0., "cell_volume_range": .001,
        "max_cross_coefficient": .001, "initial": initial, "accepted_time": .04,
        "accepted_pressure_time": clocks[-1], "pressure_sample_time": .03,
        "pressure_sample_bracket": [.03, .03] if bdf2 else [.0275, .0325], "pressure_sample_ready": True,
    }


class NativeRefinementTest(unittest.TestCase):
    def test_distinct_native_pressure_times(self):
        for scheme in ("vwis_cn", "vwis_bdf2"):
            report = trajectory(scheme)
            check_report(report, scheme, 8, "cpu", 1, "normal_ldlt")
            wrong = deepcopy(report)
            wrong["pressure_sample_bracket"] = [.0275, .0325] if scheme == "vwis_bdf2" else [.03, .03]
            with self.subTest(scheme=scheme), self.assertRaisesRegex(RuntimeError, "pressure sample"):
                check_report(wrong, scheme, 8, "cpu", 1, "normal_ldlt")

    def test_reject_wrong_startup_and_endpoint_clocks(self):
        for index, mutation in ((0, {"time_coefficient": 1.5}), (0, {"pressure_time": .005}),
                                (1, {"pressure_time": .0075}), (1, {"time_scheme": "vwis_cn"})):
            report = trajectory("vwis_bdf2")
            report["series"][index].update(mutation)
            with self.subTest(index=index, mutation=mutation), self.assertRaisesRegex(RuntimeError, "clock"):
                check_report(report, "vwis_bdf2", 8, "cpu", 1, "normal_ldlt")

    def test_reject_options_incomplete_and_nonfinite_solver_records(self):
        for mutation, reason in (({"backend": "CUDA"}, "execution backend"),
                                 ({"initial_step": 1}, "incomplete run"),
                                 ({"pressure_preconditioner": "diagonal"}, "solver controls"),
                                 ({"divergence_tolerance": 1e-8}, "solver controls")):
            report = {**trajectory("vwis_cn"), **mutation}
            with self.subTest(mutation=mutation), self.assertRaisesRegex(RuntimeError, reason):
                check_report(report, "vwis_cn", 8, "cpu", 1, "normal_ldlt")
        for key, value in (("final_residual_l2", float("nan")), ("pressure_residual_l2", -1e-12),
                           ("solver_max_divergence", 2e-10)):
            report = trajectory("vwis_cn")
            report["series"][2][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "invalid residual"):
                check_report(report, "vwis_cn", 8, "cpu", 1, "normal_ldlt")

    def test_field_header_indices_continuity_and_pressure_gauge(self):
        grid = 4
        k, j, i = np.indices((grid, grid, grid)).reshape(3, -1)
        rows = np.column_stack((i, j, k, j, np.zeros_like(i), i, k, j, i,
                                i+2*j+3*k, i+j+k+2, np.zeros_like(i))).astype(float)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fields.csv"

            def write(a):
                np.savetxt(path, a, delimiter=",", comments="",
                           header="i,j,k,Fx,Fy,Fz,u,v,w,P_accepted,P_aligned,Fy_top")

            write(rows)
            fields, diagnostics = read_fields(path, "vwis_bdf2", grid)
            self.assertEqual(float(fields["P"].mean()), 0.)
            self.assertEqual(diagnostics["max_integrated_net_flux"], 0.)
            shifted = rows.copy()
            shifted[:, 10] += 16
            write(shifted)
            self.assertTrue(np.array_equal(fields["P"], read_fields(path, "vwis_bdf2", grid)[0]["P"]))
            with self.assertRaisesRegex(RuntimeError, "pressure time label"):
                read_fields(path, "vwis_cn", grid)
            write(rows[:-1])
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                read_fields(path, "vwis_bdf2", grid)
            divergent = rows.copy()
            divergent[0, 3] += .1
            write(divergent)
            with self.assertRaisesRegex(RuntimeError, "local continuity"):
                read_fields(path, "vwis_bdf2", grid)

    def test_second_order_required_for_all_fields(self):
        levels = (8, 16, 32)
        fields = [{name: np.array([1.+steps**-2, 2.+steps**-2]) for name in ("F", "Ucat", "P")}
                  for steps in levels]
        self.assertEqual(second_order(fields, levels)["P"]["observed_orders"], [2.])
        for field in ("F", "Ucat", "P"):
            first_order = [dict(values) for values in fields]
            for values, steps in zip(first_order, levels):
                values[field] = np.array([1.+steps**-1, 2.+steps**-1])
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, f"{field}: orders"):
                second_order(first_order, levels)
        stuck = [fields[0], fields[0], fields[0]]
        with self.assertRaisesRegex(RuntimeError, "unresolved"):
            second_order(stuck, levels)


if __name__ == "__main__":
    unittest.main()
