#!/usr/bin/env python3
"""Rejection tests for the warped-channel temporal refinement audit."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from vwis_time_refinement import (
    LES_LEVEL_STEPS, LES_RELATIVE_RMS_FLOOR, PRESSURE_CONTROLS, SOLVER_CONTROLS,
    check_report, checksum, les_first_order, main, read_fields, refinement_steps, run_case, second_order,
)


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


def quadratic_les_fields():
    # Use the physical flux scale and the last difference from the long LES run.
    coefficient = 1.46e-14 * 2048**2 / (3 * 1.65e-4)
    return [{field: scale*np.array([1 + coefficient/steps**2, -1 + coefficient/steps**2])
             for field, scale in (("F", 1.65e-4), ("Ucat", .05), ("P", .03))}
            for steps in LES_LEVEL_STEPS]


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

    def test_report_validates_requested_nonlinear_atol_and_each_step(self):
        for scheme in ("vwis_cn", "vwis_bdf2"):
            with self.subTest(scheme=scheme):
                report = trajectory(scheme)
                with self.assertRaisesRegex(RuntimeError, "solver controls"):
                    check_report(report, scheme, 8, "cpu", 1, "normal_ldlt", nonlinear_atol=1e-17)
                report["absolute_tolerance"] = 1e-17
                for row in report["series"]:
                    row["final_residual_l2"] = 1.5e-17
                check_report(report, scheme, 8, "cpu", 1, "normal_ldlt", nonlinear_atol=1e-17)
                with self.assertRaisesRegex(RuntimeError, "solver controls"):
                    check_report(report, scheme, 8, "cpu", 1, "normal_ldlt")
                report["series"][6]["final_residual_l2"] = 2.1e-17
                with self.assertRaisesRegex(RuntimeError, "step 7: invalid residual"):
                    check_report(report, scheme, 8, "cpu", 1, "normal_ldlt", nonlinear_atol=1e-17)

    def test_case_passes_nonlinear_atol_without_changing_pressure_controls(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            executable = work/"mocked"
            executable.write_bytes(b"fixture")
            args = SimpleNamespace(exe=executable, work=work, mpi_exec=None, ranks=1, preconditioner="normal_ldlt",
                                   backend="cpu", timeout=1, nonlinear_atol=1e-17)

            def fake_solver(command, cwd, **kwargs):
                report = trajectory("vwis_cn")
                report["absolute_tolerance"] = 1e-17
                for row in report["series"]:
                    row["final_residual_l2"] = 1.5e-17
                (cwd/"run.json").write_text(json.dumps(report))
                (cwd/"fields.csv").write_text("mocked")
                self.assertEqual(command.count("avwis.absolute_tolerance=1e-17"), 1)
                for key, value in PRESSURE_CONTROLS.items():
                    self.assertIn(f"avwis.{key}={value}", command)
                return SimpleNamespace(returncode=0)

            with mock.patch("vwis_time_refinement.subprocess.run", side_effect=fake_solver), \
                 mock.patch("vwis_time_refinement.read_fields", return_value=({}, {})):
                run_case(args, work, "vwis_cn", 8, checksum(executable))
            command = json.loads((work/"vwis_cn-8"/"command.json").read_text())
            self.assertIn("avwis.absolute_tolerance=1e-17", command)
            self.assertEqual(SOLVER_CONTROLS["absolute_tolerance"], 1e-15)

    def test_cli_rejects_invalid_or_looser_nonlinear_atol(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)/"not-created"
            for value in ("nan", "inf", "-inf", "0", "-1e-17", "1.01e-15"):
                args = ["vwis_time_refinement.py", "--exe", "mocked", "--work", str(work),
                        f"--nonlinear-atol={value}"]
                diagnostics = StringIO()
                with self.subTest(value=value), mock.patch("sys.argv", args), redirect_stderr(diagnostics), \
                     mock.patch("vwis_time_refinement.run_case") as run, self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("--nonlinear-atol must be finite, positive, and at most 1e-15", diagnostics.getvalue())
                run.assert_not_called()
                self.assertFalse(work.exists())

    def test_les_requires_explicit_consistent_configuration(self):
        for model in ("smagorinsky", "dynamic"):
            report = trajectory("vwis_bdf2")
            report["les"] = dict(model=model, filter="full", average="local", cs2=.01, max_cs2=.5, epsilon=1e-7)
            old_time = 0
            for row in report["series"]:
                row["les"] = dict(time=old_time, cs2_min=.01, cs2_max=.01, eddy_viscosity_min=.005,
                                  eddy_viscosity_max=.006, modeled_dissipation=.125 + row["step"]*.001,
                                  discrete_work=-.5, boundary_work=0, interior_work=-.5,
                                  outlet_work=0, work_residual=0)
                old_time = row["time"]

            def checked(other, requested=model):
                return check_report(other, "vwis_bdf2", 8, "cpu", 1, "normal_ldlt", requested)

            with self.assertRaisesRegex(RuntimeError, "unexpected LES data"):
                checked(report, "none")
            with self.assertRaisesRegex(RuntimeError, "expected LES model"):
                checked(trajectory("vwis_bdf2"))
            self.assertEqual(checked(report)["les"]["configuration"], report["les"])
            implicit = deepcopy(report)
            implicit["les"].update(time_treatment="implicit", wall_treatment="none")
            with self.assertRaisesRegex(RuntimeError, "mismatched metadata"):
                checked(implicit)
            measures = check_report(implicit, "vwis_bdf2", 8, "cpu", 1, "normal_ldlt", model, time="implicit")
            self.assertEqual(measures["les"]["configuration"], implicit["les"])
            with self.assertRaisesRegex(RuntimeError, "mismatched metadata"):
                check_report(implicit, "vwis_bdf2", 8, "cpu", 1, "normal_ldlt", model,
                             time="implicit", wall="mixing_length")
            for mutation, reason in (
                (lambda r: r["series"][3].pop("les"), "missing.*statistics"),
                (lambda r: r["series"][1]["les"].update(time=.01), "incoming velocity endpoint"),
                (lambda r: r["series"][7]["les"].update(modeled_dissipation=-1), "invalid LES extrema"),
                (lambda r: r["series"][4]["les"].update(work_residual=.001), "work do not close"),
                (lambda r: r["series"][4]["les"].update(outlet_work=.001), "closed channel"),
            ):
                other = deepcopy(report)
                mutation(other)
                with self.subTest(model=model, reason=reason), self.assertRaisesRegex(RuntimeError, reason):
                    checked(other)
            stagnant = deepcopy(report)
            for row in stagnant["series"]:
                row["les"]["modeled_dissipation"] = .125
            with self.assertRaisesRegex(RuntimeError, "nontrivial evolving dissipation"):
                checked(stagnant)
        without_les = trajectory("vwis_bdf2")
        without_les["series"][0]["les"] = None
        with self.assertRaisesRegex(RuntimeError, "unexpected LES data"):
            check_report(without_les, "vwis_bdf2", 8, "cpu", 1, "normal_ldlt")

    def test_les_levels_are_fixed(self):
        self.assertEqual(refinement_steps("none", None), (8, 16, 32, 64, 128))
        self.assertEqual(refinement_steps("none", 3), (8, 16, 32))
        for model in ("dynamic", "smagorinsky"):
            self.assertEqual(refinement_steps(model, None), LES_LEVEL_STEPS)
            self.assertEqual(refinement_steps(model, 9), LES_LEVEL_STEPS)
            with self.assertRaisesRegex(RuntimeError, "all nine fixed levels"):
                refinement_steps(model, 5)
        with self.assertRaisesRegex(RuntimeError, "3 or 5 levels"):
            refinement_steps("none", 9)
        with self.assertRaisesRegex(RuntimeError, "require an enabled --les-model"):
            refinement_steps("none", 3, time="frozen")
        self.assertEqual(refinement_steps("smagorinsky", 3, time="implicit"), (8, 16, 32))
        self.assertEqual(refinement_steps("dynamic", None, time="implicit", wall="mixing_length"),
                         (8, 16, 32, 64, 128))
        self.assertEqual(refinement_steps("dynamic", 9, wall="mixing_length"), LES_LEVEL_STEPS)
        for model in ("dynamic", "smagorinsky"):
            for wall in ("none", "mixing_length"):
                with self.subTest(model=model, wall=wall):
                    self.assertEqual(refinement_steps(model, None, time="implicit", wall=wall),
                                     (8, 16, 32, 64, 128))
                    self.assertEqual(refinement_steps(model, 5, time="implicit", wall=wall),
                                     (8, 16, 32, 64, 128))
                    self.assertEqual(refinement_steps(model, 9, time="implicit", wall=wall), LES_LEVEL_STEPS)

    def test_les_refinement_uses_the_finest_triplet_and_field_scale(self):
        fields = []
        for steps in LES_LEVEL_STEPS:
            # The early levels are dominated by a quadratic term. Only the
            # finest triplet is used to test the asymptotic linear signal.
            error = 1e-6*(1/steps + 48/steps**2)
            fields.append({key: np.array([scale*(1+error), scale*(2+error)])
                           for key, scale in (("F", 1e-4), ("Ucat", 1), ("P", .1))})
        result = les_first_order(fields, LES_LEVEL_STEPS)
        self.assertLess(result["F"]["successive_differences_rms"][-1], 1e-13)
        self.assertGreater(result["F"]["observed_orders"][0], 1.2)
        self.assertEqual(result["F"]["triples"][-1]["steps"], [512, 1024, 2048])

        with self.assertRaisesRegex(RuntimeError, "all nine fixed levels"):
            les_first_order(fields[:-1], LES_LEVEL_STEPS[:-1])
        unresolved = deepcopy(fields)
        unresolved[-1]["F"] = unresolved[-2]["F"].copy()
        with self.assertRaisesRegex(RuntimeError, "F:.*unresolved"):
            les_first_order(unresolved, LES_LEVEL_STEPS)
        out_of_order = deepcopy(fields)
        out_of_order[1]["Ucat"], out_of_order[2]["Ucat"] = out_of_order[2]["Ucat"], out_of_order[1]["Ucat"]
        with self.assertRaisesRegex(RuntimeError, "Ucat:.*must decrease"):
            les_first_order(out_of_order, LES_LEVEL_STEPS)
        quadratic = deepcopy(fields)
        for row, steps in zip(quadratic, LES_LEVEL_STEPS):
            row["P"] = np.array([1.+steps**-2, 2.+steps**-2])
        with self.assertRaisesRegex(RuntimeError, "P:.*finest LES order"):
            les_first_order(quadratic, LES_LEVEL_STEPS)

    def test_nine_level_implicit_resolves_small_flux_differences(self):
        fields = quadratic_les_fields()
        result = second_order(fields, LES_LEVEL_STEPS, les_field_floor=True)
        expected_triples = [list(LES_LEVEL_STEPS[n:n+3]) for n in range(7)]
        for field in ("F", "Ucat", "P"):
            with self.subTest(field=field):
                data = result[field]
                self.assertEqual(len(data["successive_differences_rms"]), 8)
                self.assertEqual([item["steps"] for item in data["triples"]], expected_triples)
                np.testing.assert_allclose(data["observed_orders"], 2, rtol=0, atol=1e-5)
                expected_floor = LES_RELATIVE_RMS_FLOOR*np.sqrt(np.mean(fields[0][field]**2))
                self.assertEqual(data["signal_floor_rms"], expected_floor)
                self.assertGreater(min(data["successive_differences_rms"]), expected_floor)
        flux_jump = result["F"]["successive_differences_rms"][-1]
        self.assertTrue(np.isclose(flux_jump, 1.46e-14, rtol=1e-5, atol=0))
        with self.assertRaisesRegex(RuntimeError, "F:.*unresolved"):
            second_order(fields, LES_LEVEL_STEPS)

    def test_nine_level_implicit_requires_second_order_at_every_triplet(self):
        for triplet in range(7):
            for field in ("F", "Ucat", "P"):
                fields = quadratic_les_fields()
                # Keep every difference resolved and decreasing. Set just
                # the selected ratio to 2 while all other ratios remain 4.
                jumps = [1e-8]
                for n in range(7):
                    jumps.append(jumps[-1] / (2 if n == triplet else 4))
                values = np.r_[np.cumsum(jumps[::-1])[::-1], 0]
                for sample, value in zip(fields, values):
                    sample[field] = np.array([.03+value, -.03+value])
                with self.subTest(triplet=triplet, field=field), self.assertRaisesRegex(
                    RuntimeError, f"{field}: orders"
                ):
                    second_order(fields, LES_LEVEL_STEPS, les_field_floor=True)

    def test_nine_level_implicit_rejects_invalid_or_unresolved_differences(self):
        fields = quadratic_les_fields()
        unresolved = deepcopy(fields)
        prior = unresolved[-2]["F"]
        unresolved[-1]["F"] = np.nextafter(prior, np.inf)
        self.assertTrue(np.all(unresolved[-1]["F"] > prior))
        with self.assertRaisesRegex(RuntimeError, "F:.*unresolved"):
            second_order(unresolved, LES_LEVEL_STEPS, les_field_floor=True)
        with self.assertRaisesRegex(RuntimeError, "all nine fixed levels"):
            second_order(fields[:-1], LES_LEVEL_STEPS[:-1], les_field_floor=True)

        out_of_order = deepcopy(fields)
        out_of_order[3]["Ucat"] = out_of_order[1]["Ucat"].copy()
        with self.assertRaisesRegex(RuntimeError, "Ucat:.*must decrease"):
            second_order(out_of_order, LES_LEVEL_STEPS, les_field_floor=True)

        for level in range(9):
            invalid = deepcopy(fields)
            invalid[level]["P"][0] = np.nan
            with self.subTest(level=level), self.assertRaisesRegex(RuntimeError, "P:.*unresolved"):
                second_order(invalid, LES_LEVEL_STEPS, les_field_floor=True)

    def test_cli_applies_les_signal_floor_only_to_explicit_nine_level_implicit(self):
        fields = dict(zip(LES_LEVEL_STEPS, quadratic_les_fields()))

        def fake_case(args, work, scheme, steps, digest):
            return fields[steps], {"steps": steps}

        for model in ("smagorinsky", "dynamic"):
            for requested in (None, 3, 5, 9):
                with self.subTest(model=model, requested=requested), tempfile.TemporaryDirectory() as temp:
                    work = Path(temp)
                    args = ["vwis_time_refinement.py", "--exe", "mocked", "--work", temp,
                            "--les-model", model, "--les-time", "implicit"]
                    if requested is not None:
                        args.extend(["--levels", str(requested)])
                    explicit_atol = model == "dynamic" and requested == 9
                    if explicit_atol:
                        args.extend(["--nonlinear-atol", "1e-17"])
                    with mock.patch("sys.argv", args), mock.patch("vwis_time_refinement.checksum", return_value="test"), \
                         mock.patch("vwis_time_refinement.run_case", side_effect=fake_case), redirect_stdout(StringIO()):
                        self.assertEqual(main(), 0)
                    report = json.loads(next(work.glob("*/audit.json")).read_text())
                    self.assertEqual(report["status"], "PASS")
                    if explicit_atol:
                        self.assertEqual(report["nonlinear_atol"], 1e-17)
                    else:
                        self.assertNotIn("nonlinear_atol", report)
                    self.assertEqual(set(report["methods"]), {"vwis_cn", "vwis_bdf2"})
                    for method in report["methods"].values():
                        levels = LES_LEVEL_STEPS[:requested or 5]
                        self.assertEqual([run["steps"] for run in method["runs"]], list(levels))
                        flux = method["fields"]["F"]
                        self.assertEqual("signal_floor_rms" in flux, requested == 9)
                        if requested == 9:
                            self.assertLess(flux["successive_differences_rms"][-1], 1e-13)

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
