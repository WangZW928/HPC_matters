"""Regression tests for native time-scheme staging and pressure sampling."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from audit import require_cn_report
from build import patch_source
from full_native import native_printed_time_matches
from native_stage import stage_path
from native_time import compare_cfl, load_paired_candidate, pressure_residual_check, sampling_plan, timing, verify_rhs_projection
from taylor_green import write_native


def trajectory(scheme, dt=.125, advances=5):
    return {"time_scheme": scheme, "dt": dt, "advances": advances,
            "series": [{"pressure_time": timing(scheme, step, dt)[2]}
                       for step in range(1, advances + 1)]}



def paired_candidate_fixture():
    volume = np.ones((2, 2, 2))
    centers = np.moveaxis(np.indices(volume.shape), 0, -1)
    velocity = np.zeros((*volume.shape, 3))
    velocity[..., 2] = 1
    pressure = np.ones_like(volume)
    pressure[1] = 0
    flux = (np.zeros((2, 2, 3)), np.zeros((2, 3, 2)), np.full((3, 2, 2), 1.25))
    no_rate = tuple(np.zeros_like(face) for face in flux)
    state = velocity, pressure, flux, 0.0

    def read_stage(_directory, _shape, ti, field):
        if field == "phi":
            return pressure if ti == 0 else np.zeros_like(pressure)
        if field in ("dp-old", "rhs-old"):
            return no_rate
        return flux

    dt = 1e-5
    config = {"dataset": "full_nasa", "shape": [2, 2, 2], "dt": dt, "viscosity": 1e-6,
              "metric_fingerprint": "fixture", "time_scheme": "vwis_cn", "advances": 2,
              "zero_padded_restart": False, "zero_padded_outlet_corners": True,
              "series": [{"hypre": {"rhs_norm": 0.0}, "cfl_dt": 1.0} for _ in range(2)]}
    data = flux, velocity, volume, centers, 0, np.ones((2, 2, 2))
    options = {"relative_tolerance": 1e-13, "absolute_tolerance": 1e-15, "divergence_tolerance": 1e-9,
               "pressure_relative_tolerance": 1e-12, "pressure_absolute_tolerance": 1e-13, "max_iterations": 40,
               "pressure_preconditioner": "normal_ldlt", "pressure_max_iterations": 3000,
               "krylov_restart": 20, "max_linear_iterations": 200}
    series = []
    for step in (1, 2):
        row = {"step": step, "time_scheme": "vwis_cn", "time_coefficient": 1,
               "velocity_time": step * dt, "pressure_time": (step - .5) * dt, "advance_status": "Converged",
               "iterations": 1, "pressure_solves": 1, "pressure_iterations": 1, "pressure_residual_l2": 0,
               "pressure_preconditioner_builds": 1, "pressure_preconditioner_reuses": 0,
               "linear_iterations": 0, "nonlinear_evaluations": 1, "rejected_steps": 0,
               "initial_residual_l2": 0, "final_residual_l2": 0, "momentum_defect": 0,
               "predictor_momentum_residual_linf": 0, "cfl_dt": 1, "min_spacing": 1,
               "divergence": 0, "boundary_flux_error": 0, "wall_trace_linf": 0,
               "velocity": np.moveaxis(velocity, -1, 0).ravel().tolist(), "pressure": pressure.ravel().tolist(),
               "phi": read_stage(None, None, step - 1, "phi").ravel().tolist(),
               "inlet_flux": 5, "outlet_area": 1, "outlet_velocity_correction": 0}
        for label in ("outlet_flux_raw", "outlet_flux_clipped", "outlet_flux_corrected"):
            row[label] = flux[2][-1].ravel().tolist()
        for axis, faces, rate in zip("ijk", flux, no_rate):
            row[f"flux_{axis}"] = row[f"predictor_flux_{axis}"] = faces.ravel().tolist()
            row[f"old_pressure_gradient_flux_{axis}"] = row[f"old_momentum_rate_flux_{axis}"] = rate.ravel().tolist()
        series.append(row)
    report = {"shape": config["shape"], "dt": dt, "viscosity": config["viscosity"], "metric_fingerprint": "fixture",
              "discretization": "vwis", "pressure_scheme": "vwis_incremental", "vwis_incremental": True,
              "st": 1, "vwis_zero_padded_restart": False, "vwis_zero_padded_outlet_corners": True,
              "time_scheme": "vwis_cn", "nonlinear_solver": "newton_gmres", "status": "COMPLETED",
              "initial_step": 0, "steps": 2, "stop_after": 2, "series": series,
              "accepted_time": 2 * dt, "accepted_pressure_time": 1.5 * dt,
              "volume": volume.ravel().tolist(), "backend": "cpu", "nprocs": 1, "box_count": 1,
              "pressure_preconditioner": "normal_ldlt", "solver_options": options}
    return config, data, state, read_stage, report


class NativeTimeTest(unittest.TestCase):
    def test_actual_coefficients(self):
        self.assertEqual(timing("vwis_bdf2", 1, .125), ("vwis_cn", 1, .0625))
        self.assertEqual(timing("vwis_bdf2", 2, .125), ("vwis_bdf2", 1.5, .25))
        self.assertEqual(timing("vwis_cn", 2, .125), ("vwis_cn", 1, .1875))

    def test_pressure_uses_the_actual_sample_clock(self):
        self.assertEqual(sampling_plan(trajectory("vwis_cn"), .5),
                         (4, ((4, .4375, .5), (5, .5625, .5))))
        self.assertEqual(sampling_plan(trajectory("vwis_bdf2"), .5), (4, ((4, .5, 1),)))
        with self.assertRaisesRegex(RuntimeError, "pressure samples must bracket"):
            sampling_plan(trajectory("vwis_cn"), .625)
        with self.assertRaisesRegex(RuntimeError, "shared accepted velocity endpoint"):
            sampling_plan(trajectory("vwis_bdf2"), .55)

    def test_old_midpoint_gate_rejects_new_bdf2_reports(self):
        require_cn_report({"series": [{}]})
        require_cn_report({"time_scheme": "vwis_cn", "series": [{"time_coefficient": 1}]})
        for report in ({"time_scheme": "vwis_bdf2", "series": [{"time_scheme": "vwis_cn", "time_coefficient": 1}]},
                       {"series": [{"time_scheme": "vwis_bdf2"}]},
                       {"time_scheme": "vwis_cn", "series": [{"time_coefficient": 1.5}]}):
            with self.assertRaisesRegex(RuntimeError, "requires CN"):
                require_cn_report(report)

    def test_midpoint_gate_rejects_segmented_cn_reports(self):
        for report in ({"initial_step": 3}, {"status": "CHECKPOINTED"}):
            with self.assertRaisesRegex(RuntimeError, "requires an uninterrupted report"):
                require_cn_report({"time_scheme": "vwis_cn", **report})

    def test_only_bdf2_staging_sets_a_time_coefficient(self):
        original = Path(__file__).resolve().parents[3] / "vwis2.0" / "FlowSolver.C"
        source = original.read_text()
        cn = patch_source(original.name, source, trace=True, time_scheme="vwis_cn")
        bdf2 = patch_source(original.name, source, trace=True, time_scheme="vwis_bdf2")
        setter = "    d_data->setReplayTimeCoeff(ti == d_data->get_tistart() ? 1.0 : 1.5);\n"
        self.assertEqual(cn, bdf2.replace(setter, ""))
        self.assertEqual(bdf2.count(setter), 1)
        self.assertLess(bdf2.index(setter), bdf2.index("d_integrate->CalculateMinimumDt()"))

    def test_six_decimal_native_time_at_rounding_boundary(self):
        self.assertTrue(native_printed_time_matches("0.000533", 71, 7.5e-6))
        self.assertTrue(native_printed_time_matches("0.000532", 71, 7.5e-6))
        self.assertFalse(native_printed_time_matches("0.000534", 71, 7.5e-6))
        self.assertFalse(native_printed_time_matches("not-a-time", 71, 7.5e-6))
        self.assertFalse(native_printed_time_matches("nan", 71, 7.5e-6))

    def test_neumann_rhs_projection_validates_vectors_independently_of_hashes(self):
        raw = np.array([1, -1 + 2.0**-45])
        mean = float(np.mean(raw, dtype=np.longdouble))
        projected = raw - mean
        dt, coefficient = 5e-5, 1.5
        norm1 = float(np.sum(np.abs(raw)))
        bound = 64 * np.finfo(float).eps * (norm1 + 5 * coefficient / dt)
        projected_norm = float(np.linalg.norm(projected))
        observed = {"ti": 0, "count": 2, "raw_sum": float(raw.sum()), "raw_rhs_l2": float(np.linalg.norm(raw)),
                    "raw_rhs_l1": norm1, "compatibility_bound": bound, "removed_mean": mean,
                    "projected_sum": float(projected.sum()), "projected_rhs_l2": projected_norm,
                    "raw_true_residual": abs(mean) * np.sqrt(2), "projected_true_residual": 0}
        pressure = {"rhs_norm": projected_norm, "rhs_sum": float(projected.sum()), "true_residual": 0}
        with tempfile.TemporaryDirectory(prefix="avwis-rhs-test-") as temporary:
            directory = Path(temporary)
            raw_path = stage_path(directory, "pressure-rhs-raw", 0)
            projected_path = stage_path(directory, "pressure-rhs-projected", 0)
            write_native(raw_path, raw)
            write_native(projected_path, projected)
            result = verify_rhs_projection(directory, 0, 2, observed, pressure, dt, coefficient)
            self.assertNotEqual(result["raw_sha256"], result["projected_sha256"])
            write_native(raw_path, raw + 1)
            with self.assertRaisesRegex(RuntimeError, "Neumann RHS vector or compatibility trace differs"):
                verify_rhs_projection(directory, 0, 2, observed, pressure, dt, coefficient)

    def test_refinement_rechecks_raw_candidate_after_digest_is_updated(self):
        config, data, state, read_stage, baseline = paired_candidate_fixture()
        with tempfile.TemporaryDirectory(prefix="avwis-refinement-test-") as temporary:
            directory = Path(temporary)
            native_manifest = b"{}\n"
            (directory / "native.json").write_bytes(native_manifest)
            audit = {"passed": True, "problems": [], "amrex_run": {"returncode": 0, "timed_out": False},
                     "native_archive_sha256": hashlib.sha256(native_manifest).hexdigest(),
                     "amrex_executable_sha256": "a" * 64,
                     "amrex_execution": {key: baseline[key] for key in ("backend", "nprocs", "box_count", "solver_options")},
                     "series": [{"advance": 1}, {"advance": 2}]}

            def recheck(report):
                payload = json.dumps(report).encode()
                (directory / "amrex.json").write_bytes(payload)
                audit["amrex_report_sha256"] = hashlib.sha256(payload).hexdigest()
                (directory / "audit.json").write_text(json.dumps(audit))
                return load_paired_candidate(directory, directory, config, data)

            def corrupt(section, key, value):
                report = deepcopy(baseline)
                target = report
                if section == "options":
                    target = report["solver_options"]
                elif section == "step":
                    target = report["series"][1]
                if value is None:
                    del target[key]
                else:
                    target[key] = value
                return report

            with patch("native_time.archived_state", return_value=state), patch("native_time.read_stage", read_stage):
                report, execution, _, _ = recheck(baseline)
                self.assertEqual(report, baseline)
                self.assertEqual(execution, audit["amrex_execution"])
                for section, key, value, error in (
                    ("options", "absolute_tolerance", 5e-16, "solver or execution controls differ"),
                    (None, "vwis_zero_padded_outlet_corners", False, "scheme, setup or seed differs"),
                    ("step", "advance_status", "IterationLimit", "advance did not converge"),
                    ("step", "advance_status", None, "advance_status"),
                    ("step", "outlet_flux_raw", None, "outlet_flux_raw"),
                    ("step", "final_residual_l2", float("nan"), "invalid solver diagnostics"),
                    ("step", "velocity_time", 2.5e-5, "accepted velocity or pressure time differs"),
                    ("step", "pressure_residual_l2", 1e-4, "true pressure residual"),
                    ("step", "cfl_dt", 1.000000002, "relative CFL time step difference"),
                    ("step", "cfl_dt", 0, "invalid AMReX cfl_dt"),
                    ("step", "min_spacing", 1.01, "min_spacing changed on the fixed grid"),
                    ("step", "min_spacing", float("nan"), "invalid AMReX min_spacing"),
                ):
                    with self.subTest(key=key, value=value):
                        with self.assertRaisesRegex(RuntimeError, error):
                            recheck(corrupt(section, key, value))

    def test_cfl_normalizes_by_native_timestep(self):
        candidate = {"step": 7, "cfl_dt": 0.02 + 4e-11, "min_spacing": 0.001}
        problems = []
        result = compare_cfl({"cfl_dt": 0.02}, candidate, 0.001, problems)
        self.assertEqual((result["advance"], result["normalizer"]), (7, 0.02))
        self.assertAlmostEqual(result["value"], 2e-9, places=15)
        self.assertEqual(len(problems), 1)
        self.assertIn("advance 7: relative CFL time step difference", problems[0])
        for value in (0.0, -1.0, float("inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(RuntimeError, "invalid native cfl_dt"):
                    compare_cfl({"cfl_dt": value}, candidate, 0.001, [])

    def test_projection_residual_uses_bdf2_scale(self):
        predictor = [np.zeros((1, 1, 3)), np.zeros((1, 2, 2)), np.zeros((2, 1, 2))]
        predictor[0][0, 0, 1] = .125
        corrected = [np.zeros_like(face) for face in predictor]
        options = {"pressure_absolute_tolerance": 1e-13, "pressure_relative_tolerance": 1e-12}
        exact = pressure_residual_check({"pressure_residual_l2": 0}, options, predictor, corrected, .25, 1.5)
        self.assertTrue(exact["passed"])
        self.assertAlmostEqual(exact["candidate_rhs_l2"], .75 * np.sqrt(2))
        wrong = pressure_residual_check({"pressure_residual_l2": 0}, options, predictor, predictor, .25, 1.5)
        self.assertFalse(wrong["passed"])


if __name__ == "__main__":
    unittest.main()
