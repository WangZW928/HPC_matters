#!/usr/bin/env python3
"""Negative controls for the NASA time-series audit's method and acceptance gates."""

from argparse import Namespace
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from vwis_time_series_audit import (
    Geometry, check_clock, check_header, check_les_step, check_physics, check_solver,
    checksum, read_les_seed, validate_les_seed, vwis_reconstruction_geometry,
)
from vwis_les_seed import curl_seed


class TimeSeriesAuditTest(unittest.TestCase):
    def setUp(self):
        self.inputs = {"outlet": "type4", "solver_cells_ijk": [4, 20, 44]}
        self.args = Namespace(scheme="vwis_bdf2", solver="newton_gmres", dt=4e-5, steps=3,
                              ranks=1, backend="cpu", expect_zero_outlet_corners=True)
        self.options = {
            "relative_tolerance": 1e-12, "absolute_tolerance": 1e-15, "divergence_tolerance": 1e-9,
            "pressure_relative_tolerance": 1e-11, "pressure_absolute_tolerance": 1e-12,
            "max_iterations": 40, "pressure_max_iterations": 3000, "max_linear_iterations": 200,
            "krylov_restart": 20, "pressure_preconditioner": "diagonal",
        }
        self.report = {
            "status": "COMPLETED", "initial_step": 0, "steps": 3, "stop_after": 3, "series": [None]*4,
            "report_format": "compact-v2", "time_scheme": "vwis_bdf2", "nonlinear_solver": "newton_gmres",
            "vwis_incremental": True, "pressure_scheme": "vwis_incremental", "discretization": "vwis",
            "vwis_zero_padded_restart": False, "vwis_zero_padded_outlet_corners": True,
            "shape": [4, 20, 44], "metric_fingerprint": "example",
            "dt": 4e-5, "viscosity": 1e-6, "st": 1, "nprocs": 1, "box_count": 8, "backend": "cpu",
            "pressure_preconditioner": "diagonal", "solver_options": self.options, "audit_discrete_work": False,
        }
        self.row = {
            "step": 1, "velocity_time": 4e-5, "pressure_time": 2e-5,
            "time_scheme": "vwis_cn", "time_coefficient": 1, "advance_status": "Converged",
            "iterations": 4, "pressure_iterations": 50, "pressure_solves": 1, "pressure_status": "converged",
            "pressure_preconditioner_builds": 1, "pressure_preconditioner_reuses": 0,
            "pressure_preconditioner_setup_seconds": 0, "step_seconds": 1,
            "linear_iterations": 20, "nonlinear_evaluations": 5, "rejected_steps": 0,
            "initial_residual_l2": 1e-5, "final_residual_l2": 1e-16,
            "cfl_dt": 1e-3, "min_spacing": 1e-5, "divergence": 1e-11,
            "momentum_defect": 5e-17, "fixed_point_error": 5e-17,
        }

    def test_complete_identity(self):
        check_header(self.report, self.args, self.inputs, "example")

    def test_reject_partial_trajectory(self):
        cases = (
            {"initial_step": 1},
            {"status": "CHECKPOINTED", "stop_after": 2},
            {"series": self.report["series"][:-1]},
        )
        for change in cases:
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, "from step zero"):
                check_header({**self.report, **change}, self.args, self.inputs, "example")

    def test_reject_wrong_format_and_provenance(self):
        for change, message in (
            ({"report_format": "compact-v1"}, "unexpected report format"),
            ({"nonlinear_solver": "picard"}, "unexpected report format"),
            ({"vwis_zero_padded_outlet_corners": False}, "startup boundary treatment"),
            ({"metric_fingerprint": "different"}, "complete NASA mesh"),
            ({"nprocs": 2}, "rank count"),
            ({"backend": "cuda"}, "execution backend"),
            ({"audit_discrete_work": True}, "CN discrete work"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, message):
                check_header({**self.report, **change}, self.args, self.inputs, "example")

    def test_les_model_is_explicit(self):
        configuration = dict(model="dynamic", filter="ik", average="i", cs2=.01, max_cs2=.5, epsilon=1e-7)
        with self.assertRaisesRegex(RuntimeError, "unexpected LES data"):
            check_header({**self.report, "les": configuration}, self.args, self.inputs, "example")
        self.args.les_model = "dynamic"
        with self.assertRaisesRegex(RuntimeError, "expected LES model dynamic"):
            check_header(self.report, self.args, self.inputs, "example")
        report = {**self.report, "les": configuration}
        self.assertEqual(check_header(report, self.args, self.inputs, "example"), configuration)
        for change, reason in (
            ({"model": "smagorinsky"}, "expected LES model dynamic"),
            ({"epsilon": 0}, "invalid LES configuration"),
            ({"cs2": float("nan")}, "invalid LES configuration"),
            ({"max_cs2": -1}, "invalid LES configuration"),
            ({"average": "ij"}, "invalid LES configuration"),
            ({"cs2": .02}, "incompatible with the selected model"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, reason):
                check_header({**report, "les": {**configuration, **change}}, self.args, self.inputs, "example")
        with self.assertRaisesRegex(RuntimeError, "CN discrete work"):
            check_header({**report, "audit_discrete_work": True}, self.args, self.inputs, "example")

    def test_les_treatments_match_exactly(self):
        self.args.les_time = "frozen"
        with self.assertRaisesRegex(RuntimeError, "require an enabled --les-model"):
            check_header(self.report, self.args, self.inputs, "example")
        self.args.les_model = "smagorinsky"
        legacy = dict(model="smagorinsky", filter="full", average="local", cs2=.01, max_cs2=.5, epsilon=1e-7)
        self.assertEqual(check_header({**self.report, "les": legacy}, self.args, self.inputs, "example"), legacy)
        for time, wall in (("implicit", "none"), ("frozen", "mixing_length"), ("implicit", "mixing_length")):
            self.args.les_time, self.args.les_wall = time, wall
            active = {**legacy, "time_treatment": time, "wall_treatment": wall}
            self.assertEqual(check_header({**self.report, "les": active}, self.args, self.inputs, "example"),
                             active)
            for wrong in (legacy, {**legacy, "time_treatment": time}, {**active, "wall_treatment": "bad"}):
                with self.subTest(time=time, wall=wall, wrong=wrong):
                    with self.assertRaisesRegex(RuntimeError, "mismatched metadata"):
                        check_header({**self.report, "les": wrong}, self.args, self.inputs, "example")
        self.args.les_time, self.args.les_wall = "frozen", "none"
        with self.assertRaisesRegex(RuntimeError, "unexpected or mismatched metadata"):
            check_header({**self.report, "les": active}, self.args, self.inputs, "example")

    def test_les_old_clock_and_work(self):
        configuration = dict(model="dynamic", cs2=.01, max_cs2=.5)
        les = dict(time=0, cs2_min=0, cs2_max=.1, eddy_viscosity_min=0, eddy_viscosity_max=.02,
                   modeled_dissipation=.125, discrete_work=-.5, boundary_work=.25, interior_work=-.75,
                   outlet_work=.125, work_residual=0)
        row = {**self.row, "les": les}
        self.assertIs(check_les_step(row, configuration, 0), les)
        self.assertIsNone(check_les_step({"step": 0}, configuration, None))
        self.assertIsNone(check_les_step(self.row, None, 0))
        for model, old_time in ((None, 0), (configuration, None)):
            with self.assertRaisesRegex(RuntimeError, "unexpected LES data"):
                check_les_step(row, model, old_time)
        with self.assertRaisesRegex(RuntimeError, "missing.*statistics"):
            check_les_step(self.row, configuration, 0)
        for change, reason in (
            ({"time": self.row["velocity_time"]}, "incoming velocity endpoint"),
            ({"cs2_max": .50001}, "coefficient exceeds its bound"),
            ({"cs2_max": 0}, "zero LES coefficient"),
            ({"cs2_min": .2}, "invalid LES extrema"),
            ({"eddy_viscosity_min": .2}, "invalid LES extrema"),
            ({"modeled_dissipation": -.1}, "invalid LES extrema"),
            ({"outlet_work": float("inf")}, "nonfinite compact LES"),
            ({"interior_work": True}, "nonfinite compact LES"),
            ({"discrete_work": -.625}, "work do not close"),
            ({"work_residual": 1e-7}, "work do not close"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, reason):
                check_les_step({**row, "les": {**les, **change}}, configuration, 0)
        constant = {**configuration, "model": "smagorinsky", "cs2": .1}
        check_les_step({**row, "les": {**les, "cs2_min": .1}}, constant, 0)
        with self.assertRaisesRegex(RuntimeError, "constant Smagorinsky coefficient"):
            check_les_step(row, constant, 0)

    def test_seed_keeps_boundary_and_integrated_fluxes(self):
        z, y, x = np.meshgrid(np.linspace(-1, 4, 9), np.linspace(0, 1, 5), np.linspace(-2.5, 2.5, 9),
                              indexing="ij")
        geometry = Geometry.from_nodes(np.stack((x, y, z), axis=-1))
        base = [np.zeros(a.shape[:3]) for a in geometry.areas]
        base[2] = geometry.areas[2][..., 2].copy()
        seed = curl_seed(geometry.nodes, base)
        summary = validate_les_seed(seed, base, geometry)
        self.assertLess(summary["section_flux_linf_error"], 1e-13)
        self.assertGreater(min(summary["span_velocity_variation"]), 1e-3)
        for d, index, message in (
            (0, (0, 0, -1), "periodic face copies"),
            (1, (0, 0, 0), "physical boundary"),
            (2, (1, 0, 0), "section flux and cell continuity"),
        ):
            changed = [field.copy() for field in seed]
            changed[d][index] += .001
            with self.subTest(direction=d), self.assertRaisesRegex(RuntimeError, message):
                validate_les_seed(changed, base, geometry)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "faces.dat"
            with path.open("w") as output:
                for field in seed:
                    np.savetxt(output, field.reshape(-1, field.shape[-1]), fmt="%.17g")
            fields, sha = read_les_seed(path, geometry)
            self.assertEqual(sha, checksum(path))
            for field, expected in zip(fields, seed):
                np.testing.assert_array_equal(field, expected)
            with path.open("a") as output:
                output.write("nan\n")
            with self.assertRaisesRegex(RuntimeError, "invalid LES seed"):
                read_les_seed(path, geometry)

    def test_vwis_four_point_areas_match_warped_conservative_geometry(self):
        z, y, x = np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 4), np.linspace(0, 1, 5),
                              indexing="ij")
        geometry = Geometry.from_nodes(np.stack((x, y+.2*x*z, z), axis=-1))
        recovered, differences = vwis_reconstruction_geometry(geometry)
        self.assertIs(recovered.volume, geometry.volume)
        self.assertEqual(set(differences), set("ijk"))
        for d, (actual, expected) in enumerate(zip(recovered.areas, geometry.areas)):
            with self.subTest(axis=d):
                np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-14)

    def test_pressure_clocks(self):
        check_clock(self.row, 1, self.args.dt, self.args.scheme)
        second = {**self.row, "step": 2, "velocity_time": 8e-5, "pressure_time": 8e-5,
                  "time_scheme": "vwis_bdf2", "time_coefficient": 1.5}
        check_clock(second, 2, self.args.dt, self.args.scheme)
        with self.assertRaisesRegex(RuntimeError, "incorrect absolute velocity or pressure time"):
            check_clock({**second, "pressure_time": 6e-5}, 2, self.args.dt, self.args.scheme)
        with self.assertRaisesRegex(RuntimeError, "wrong active time method"):
            check_clock({**self.row, "time_coefficient": 1.5}, 1, self.args.dt, self.args.scheme)

    def test_pressure_ledger_and_true_nonlinear_residual(self):
        check_solver(self.row, self.options, "newton_gmres", True, 0)
        for change, message in (
            ({"pressure_solves": 4}, "pressure or nonlinear solve"),
            ({"pressure_status": "failed"}, "pressure or nonlinear solve"),
            ({"pressure_preconditioner_builds": 0, "pressure_preconditioner_reuses": 1}, "pressure work ledger"),
            ({"final_residual_l2": 9e-14}, "true Newton residual"),
            ({"nonlinear_evaluations": 1}, "Newton and GMRES work counts"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, message):
                check_solver({**self.row, **change}, self.options, "newton_gmres", True, 0)
        check_solver({**self.row, "pressure_solves": 4, "linear_iterations": 0, "nonlinear_evaluations": 4},
                     self.options, "anderson", False, 0)

    def test_compact_pressure_compensation_requires_native_accepted_scalars(self):
        row = {**self.row, "pressure_compensated_increment": True, "pressure_residual_l2": 1e-13,
               "pressure_single_residual_l2": 3e-12, "pressure_residual_limit": 2e-12}
        check_solver(row, self.options, "newton_gmres", True, 0)
        cases = (
            ({"pressure_compensated_increment": False}, "invalid compensated pressure metadata"),
            ({"pressure_single_residual_l2": float("nan")}, "invalid compensated pressure residuals"),
            ({"pressure_single_residual_l2": 1e-12}, "invalid compensated pressure residuals"),
            ({"pressure_residual_l2": 3e-12}, "invalid compensated pressure residuals"),
            ({"pressure_residual_limit": 1e-14}, "invalid compensated pressure residuals"),
            ({"phi_low": [0.]}, "only to a full pressure snapshot"),
            ({"phi": [0.]}, "only to a full pressure snapshot"),
        )
        for change, reason in cases:
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, reason):
                check_solver({**row, **change}, self.options, "newton_gmres", True, 0)
        for change, native in (({"step": 0}, True), ({}, False)):
            with self.assertRaisesRegex(RuntimeError, "requires an accepted native increment"):
                check_solver({**row, **change}, self.options, "newton_gmres", native, 0)
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            check_solver({k: v for k, v in row.items() if k != "pressure_residual_limit"},
                         self.options, "newton_gmres", True, 0)
        with self.assertRaisesRegex(RuntimeError, "unexpected phi_low"):
            check_solver({**self.row, "phi_low": [0.]}, self.options, "newton_gmres", True, 0)

    def test_p0_mass_and_wall_limits(self):
        row = deepcopy(self.row)
        row.update(section_flux=[5, 5, 5], boundary_flux_error=0, wall_trace_linf=0, max_speed=1,
                   pressure_residual_l2=1e-12, pressure_compatibility_defect=0, outlet_backflow_flux=0,
                   inlet_flux=5, outlet_flux=5, mass_imbalance=0, max_section_flux_error=0,
                   inlet_pressure=1, outlet_pressure=0, pressure_min=0, pressure_max=1, pressure_drop=1,
                   kinetic_energy=1, velocity_min=[0, 0, 0], velocity_max=[0, 0, 1], wall_area=[1, 1],
                   wall_viscous_force=[[0]*3]*2, wall_shear_force=[[0]*3]*2)
        check_physics(row, 3, True)
        for change, message in (
            ({"section_flux": [5, 5+2e-8, 5]}, "section_flux"),
            ({"divergence": 2e-9}, "divergence"), ({"wall_trace_linf": 2e-12}, "wall_trace"),
            ({"outlet_backflow_flux": -2e-8}, "outlet backflow"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, message):
                check_physics({**row, **change}, 3, True)


if __name__ == "__main__":
    unittest.main()
