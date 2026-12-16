#!/usr/bin/env python3
"""Negative controls for the NASA time-series audit's method and acceptance gates."""

from argparse import Namespace
from copy import deepcopy
import unittest

from vwis_time_series_audit import check_clock, check_header, check_physics, check_solver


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
