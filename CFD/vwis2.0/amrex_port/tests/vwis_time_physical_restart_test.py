#!/usr/bin/env python3
"""Contract and failure-reporting tests for the complete-mesh restart comparator."""

from argparse import Namespace
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from vwis_les_restart import les_field_sizes, restart_les_configuration
from vwis_time_physical_restart import (
    Launch, OPTIONS, check_les_checkpoint, check_report, compare_reports, field_sizes, reuse_continuous, save,
)
from vwis_time_restart_audit import CHANNEL_RESTART_FIELDS
from vwis_time_series_audit import checksum, les_runtime_controls


def step(n):
    return {"step": n, "velocity_time": n*.125, "pressure_time": (n-.5)*.125,
            **{name: [1.] for name in CHANNEL_RESTART_FIELDS}}


class PhysicalRestartTest(unittest.TestCase):
    def setUp(self):
        self.direct = {"time_scheme": "vwis_cn", "series": [step(n) for n in range(1, 4)]}
        self.resumed = {"series": deepcopy(self.direct["series"][1:])}

    def test_full_mesh_dimensions(self):
        for shape in ((4, 20, 44), (8, 40, 88)):
            nx, ny, nz = shape
            sizes = field_sizes(shape)
            self.assertEqual(set(sizes), set(CHANNEL_RESTART_FIELDS))
            self.assertEqual(sizes["velocity"], 3*nx*ny*nz)
            self.assertEqual(sizes["phi"], nx*ny*nz)
            self.assertEqual(sizes["old_pressure_gradient_flux_k"], nx*ny*(nz+1))
            self.assertEqual(sizes["outlet_flux_raw"], nx*ny)

    def test_unmodified_old_cross_layout_pressure_and_flux_gates(self):
        row = self.resumed["series"][0]
        row["old_pressure_gradient_flux_i"] = [1+2e-8]
        row["velocity"] = [1+2e-8]
        cross, failures = compare_reports(self.direct, self.resumed, 1, same_layout=False)
        self.assertEqual(cross["old_pressure_gradient_flux_i"]["tolerance"], 1e-6)
        self.assertEqual(cross["velocity"]["tolerance"], 1e-9)
        self.assertEqual(cross["velocity"]["failed_steps"], [2])
        self.assertEqual(len(failures), 1)
        same, failures = compare_reports(self.direct, self.resumed, 1, same_layout=True)
        self.assertEqual(same["old_pressure_gradient_flux_i"]["tolerance"], 1e-12)
        self.assertEqual(same["old_pressure_gradient_flux_i"]["failed_steps"], [2])
        self.assertEqual(len(failures), 2)

    def test_maxima_preserve_reference_scale_and_step(self):
        field = "outlet_flux_raw"
        self.direct["series"][1][field] = [0.]
        self.direct["series"][2][field] = [10.]
        self.resumed["series"][0][field] = [3e-13]
        self.resumed["series"][1][field] = [10.+5e-10]
        fields, _ = compare_reports(self.direct, self.resumed, 1, same_layout=False)
        worst = fields[field]["worst_relative"]
        self.assertEqual(worst["step"], 2)
        self.assertEqual(worst["reference_l2"], 0)
        self.assertEqual(worst["denominator"], 1e-4)
        self.assertEqual(fields[field]["worst_absolute"]["step"], 3)

    def test_reject_truncation_bad_time_and_missing_field(self):
        for change, reason in (
            (lambda report: report["series"].pop(), "incomplete step coverage"),
            (lambda report: report["series"][0].update(pressure_time=0), "different accepted clocks"),
            (lambda report: report["series"][0].pop("phi"), "missing field"),
            (lambda report: report["series"][0].update(phi=[float("nan")]), "nonfinite data"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(RuntimeError, reason):
                candidate = deepcopy(self.resumed)
                change(candidate)
                compare_reports(self.direct, candidate, 1, same_layout=True)

    @staticmethod
    def report_fixture():
        class Fixture:
            volume = np.ones((2, 2, 2))

            def fingerprint(self):
                return "test-geometry"

            def diagnostics(self, volume):
                return {"reported_volume_max_relative_difference": 0}

        args = Namespace(dt=.125, steps=3, scheme="vwis_cn", preconditioner="diagonal")
        launch = Launch(Path("cpu"), "sha", (), 1, 2, preconditioner="diagonal")
        row = dict(step(1), time_scheme="vwis_cn", time_coefficient=1, advance_status="Converged",
                   min_spacing=1, cfl_dt=1, final_residual_l2=1e-16, initial_residual_l2=1e-5,
                   linear_iterations=1, nonlinear_evaluations=2, pressure_iterations=1,
                   pressure_residual_l2=1e-13, pressure_solves=1, iterations=1, divergence=0.,
                   wall_trace_linf=0., boundary_flux_error=0., momentum_defect=1e-18)
        for field, count in field_sizes((2, 2, 2)).items():
            row[field] = [1.]*count
        header = {"backend": "cpu", "nprocs": 1, "box_count": 1, "shape": [2]*3,
                  "metric_fingerprint": "test-geometry", "dt": .125, "steps": 3, "viscosity": 1e-6,
                  "discretization": "vwis", "pressure_scheme": "vwis_incremental", "vwis_incremental": True,
                  "vwis_zero_padded_restart": False, "vwis_zero_padded_outlet_corners": True,
                  "pressure_preconditioner": "diagonal", "solver_options": {**OPTIONS, "pressure_preconditioner": "diagonal"},
                  "time_scheme": "vwis_cn", "nonlinear_solver": "newton_gmres", "st": 1, "initial_step": 0,
                  "stop_after": 1, "status": "CHECKPOINTED", "series": [row], "accepted_time": .125,
                  "accepted_pressure_time": .0625, "volume": [1.]*8}
        return header, args, Fixture(), launch

    def test_reject_truncated_field_on_both_sides(self):
        header, args, fixture, launch = self.report_fixture()
        check_report(deepcopy(header), args, fixture, launch, "writer", 0, 1)
        header["series"][0]["phi"].pop()
        with self.assertRaisesRegex(RuntimeError, "incomplete or nonfinite field phi"):
            check_report(header, args, fixture, launch, "writer", 0, 1)

    def test_compensated_increment_metadata_and_low_part(self):
        header, args, fixture, cpu = self.report_fixture()
        row = header["series"][0]
        row.update(pressure_compensated_increment=True, pressure_single_residual_l2=9e-13,
                   pressure_residual_limit=2e-13, phi_low=[np.finfo(float).eps / 4]*len(row["phi"]))
        check_report(deepcopy(header), args, fixture, cpu, "writer", 0, 1)
        for mutate, reason in (
            (lambda r: r.pop("phi_low"), "missing compensated phi or phi_low"),
            (lambda r: r.pop("phi"), "missing compensated phi or phi_low"),
            (lambda r: r.pop("pressure_residual_limit"), "incomplete or invalid compensated"),
            (lambda r: r.update(pressure_compensated_increment=False), "incomplete or invalid compensated"),
            (lambda r: r.update(pressure_residual_l2=3e-13), "invalid compensated pressure residuals"),
            (lambda r: r.update(pressure_single_residual_l2=2e-13), "invalid compensated pressure residuals"),
            (lambda r: r.update(pressure_residual_limit=5e-14, pressure_residual_l2=1e-14),
             "invalid compensated pressure residuals"),
            (lambda r: r["phi_low"].pop(), "incomplete or nonfinite compensated"),
            (lambda r: r["phi_low"].__setitem__(0, float("nan")), "incomplete or nonfinite compensated"),
            (lambda r: r["phi_low"].__setitem__(0, .01), "phi and phi_low overlap"),
        ):
            altered = deepcopy(header)
            mutate(altered["series"][0])
            with self.subTest(reason=reason), self.assertRaisesRegex(RuntimeError, reason):
                check_report(altered, args, fixture, cpu, "writer", 0, 1)
        ordinary, args, fixture, cpu = self.report_fixture()
        ordinary["series"][0]["phi_low"] = [0.]
        with self.assertRaisesRegex(RuntimeError, "unexpected phi_low"):
            check_report(ordinary, args, fixture, cpu, "writer", 0, 1)

    def test_compensated_and_ordinary_compare_the_combined_pressure_increment(self):
        ordinary, _, _, _ = self.report_fixture()
        compensated = deepcopy(ordinary)
        trial = compensated["series"][0]
        low = np.finfo(float).eps / 4
        trial.update(pressure_compensated_increment=True, pressure_single_residual_l2=9e-13,
                     pressure_residual_limit=2e-13, phi_low=[low]*len(trial["phi"]))
        for direct, resumed in ((ordinary, compensated), (compensated, ordinary)):
            fields, failures = compare_reports(direct, resumed, 0, same_layout=False)
            self.assertFalse(failures)
            self.assertGreater(fields["phi"]["worst_absolute"]["l2_difference"], 0)
            self.assertEqual(fields["phi"]["worst_absolute"]["l2_difference"], np.sqrt(len(trial["phi"]))*low)
            self.assertEqual(fields["phi"]["tolerance"], 1e-6)
        fields, failures = compare_reports(compensated, compensated, 0, same_layout=True)
        self.assertFalse(failures)
        self.assertEqual(fields["phi"]["worst_absolute"]["l2_difference"], 0)
        for limit in (0, -1, float("inf"), float("nan")):
            altered = deepcopy(compensated)
            altered["series"][0].update(pressure_residual_limit=limit, pressure_residual_l2=0)
            with self.subTest(limit=limit), self.assertRaisesRegex(RuntimeError, "invalid compensated pressure residuals"):
                compare_reports(ordinary, altered, 0, same_layout=False)

    def test_reject_any_les_in_no_les_restart_audit(self):
        header, args, fixture, launch = self.report_fixture()
        for location in ("header", "step"):
            report = deepcopy(header)
            selected = report if location == "header" else report["series"][0]
            selected["les"] = {}
            with self.subTest(location=location), self.assertRaisesRegex(RuntimeError, "unexpected LES data"):
                check_report(report, args, fixture, launch, "reader", 0, 1)

    def les_report_fixture(self, model):
        report, args, geometry, launch = self.report_fixture()
        args.les_model = model
        report["les"] = restart_les_configuration(args)
        row = report["series"][0]
        sizes = les_field_sizes(report["shape"], report["les"])
        fields = {key: np.zeros(size) for key, size in sizes.items()}
        fields["cs2"][:] = .01
        fields["eddy_viscosity"][:] = .03
        fields["strain_magnitude"][:] = 2
        fields["stress"].reshape(6, -1)[0] = .12/np.sqrt(2)
        fields["traction_k"].reshape(3, 3, 2, 2)[0, -1] = .25
        velocity = np.full(3*geometry.volume.size, .5)
        row["les"] = dict(time=0, cs2_min=.01, cs2_max=.01, eddy_viscosity_min=.03, eddy_viscosity_max=.03,
                          modeled_dissipation=.96, discrete_work=.5, boundary_work=0,
                          interior_work=.5, outlet_work=0, work_residual=0,
                          **{key: field.tolist() for key, field in fields.items()})
        return report, args, geometry, launch, velocity

    def test_full_restart_les_uses_old_velocity_and_all_fields(self):
        for model in ("smagorinsky", "dynamic"):
            report, args, geometry, launch, velocity = self.les_report_fixture(model)
            check_report(deepcopy(report), args, geometry, launch, "writer", 0, 1, old_velocity=velocity)
            for mutate, message in (
                (lambda d: d["les"].pop("traction_k"), "missing or unexpected full LES fields"),
                (lambda d: d["les"]["stress"].pop(), "incomplete or nonfinite LES field stress"),
                (lambda d: d["les"].update(time=.125), "incoming velocity endpoint"),
                (lambda d: d["les"].update(modeled_dissipation=.95), "modeled dissipation"),
                (lambda d: d["les"].update(work_residual=.01), "SGS interior and boundary work"),
                (lambda d: d["les"]["cs2"].__setitem__(0, .6), "cs2 disagrees"),
                (lambda d: d["les"]["traction_i"].__setitem__(0, .1), "periodic SGS traction copies"),
            ):
                altered = deepcopy(report)
                mutate(altered["series"][0])
                with self.subTest(model=model, message=message), self.assertRaisesRegex(RuntimeError, message):
                    check_report(altered, args, geometry, launch, "writer", 0, 1, old_velocity=velocity)
            with self.assertRaisesRegex(RuntimeError, "old velocity"):
                check_report(report, args, geometry, launch, "writer", 0, 1, old_velocity=np.zeros_like(velocity))

    def test_compare_les_fields_and_scalars(self):
        report, _, _, _, _ = self.les_report_fixture("dynamic")
        resumed = deepcopy(report)
        first = resumed["series"][0]["les"]
        first["mm"][0] = .001
        first["eddy_viscosity_max"] += .002
        metrics, failures = compare_reports(report, resumed, 0, False, "dynamic")
        self.assertEqual({item["field"] for item in failures}, {"les.mm", "les.eddy_viscosity_max"})
        self.assertEqual(metrics["les.discrete_work"]["worst_relative"]["denominator"], .5)
        self.assertEqual(metrics["les.traction_j"]["tolerance"], 1e-9)
        with self.assertRaisesRegex(RuntimeError, "unexpected LES data"):
            compare_reports(report, resumed, 0, False)
        first["time"] = .125
        with self.assertRaisesRegex(RuntimeError, "different LES evaluation clocks"):
            compare_reports(report, resumed, 0, False, "dynamic")

    def test_les_controls_and_seed_in_reuse_contract(self):
        config = restart_les_configuration(Namespace(les_model="dynamic", les_filter="ik", les_average="i",
                                                     les_time="implicit", les_wall="mixing_length"))
        self.assertEqual((config["filter"], config["average"], config["cs2"]), ("ik", "i", .01))
        for args in (Namespace(les_model="smagorinsky", les_filter="ik"),
                     Namespace(les_model="dynamic", les_cs2=.02),
                     Namespace(les_model="none", les_epsilon=1e-7)):
            with self.subTest(args=args), self.assertRaisesRegex(RuntimeError, "LES"):
                restart_les_configuration(args)
        launch = Launch(Path("cpu"), "sha", (), 1, 16)
        contract = {"grid_sha256": "grid", "initial_faces_sha256": "curl", "les": config}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            path = folder / "report.json"
            save(path, {})
            save(folder / "run-status.json", {"role": "continuous", "returncode": 0, "run_contract": contract,
                                             "launch": launch.identity(), "report_sha256": checksum(path)})
            self.assertTrue(reuse_continuous(path, launch, contract)["reused"])
            for new_contract in ({**contract, "initial_faces_sha256": "different"},
                                 {**contract, "les": {**config, "average": "local"}},
                                 {**contract, "les": {**config, "time_treatment": "frozen"}},
                                 {**contract, "les": {**config, "wall_treatment": "none"}},
                                 {"grid_sha256": "grid", "initial_faces_sha256": "curl"}):
                with self.subTest(contract=new_contract), self.assertRaisesRegex(RuntimeError, "provenance"):
                    reuse_continuous(path, launch, new_contract)

    def test_treatments_in_launch_and_checkpoint(self):
        active = restart_les_configuration(Namespace(les_model="smagorinsky", les_wall="mixing_length"))
        flags = les_runtime_controls(active)
        self.assertIn("les_time=frozen", flags)
        self.assertIn("les_wall=mixing_length", flags)
        legacy = restart_les_configuration(Namespace(les_model="smagorinsky", les_time="frozen", les_wall="none"))
        self.assertEqual(les_runtime_controls(legacy), [flag for flag in flags
                                                        if not flag.startswith(("les_time=", "les_wall="))])
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            header = folder / "Header"
            header.write_text("avwis-general-checkpoint-v3\nvwis_bdf2 1 1 0 0 1\nLES parameters\n")
            check_les_checkpoint(folder, legacy)
            with self.assertRaisesRegex(RuntimeError, "missing LES treatment checkpoint contract"):
                check_les_checkpoint(folder, active)
            header.write_text("avwis-general-checkpoint-v4\nvwis_bdf2 1 1 0 0 1\nLES parameters\nfrozen mixing_length\n")
            check_les_checkpoint(folder, active)
            with self.assertRaisesRegex(RuntimeError, "treatments do not match"):
                check_les_checkpoint(folder, {**active, "wall_treatment": "none"})
            with self.assertRaisesRegex(RuntimeError, "missing LES checkpoint contract"):
                check_les_checkpoint(folder, legacy)

    def test_cuda_and_cpu_report_identity(self):
        header, args, fixture, cpu = self.report_fixture()
        cuda = replace(cpu, ranks=2, box_size=1, backend="cuda", preconditioner="geometric_mg")
        self.assertNotEqual(cpu.comparison_configuration(), replace(cpu, backend="cuda").comparison_configuration())
        self.assertNotEqual(cpu.comparison_configuration(), replace(cpu, preconditioner="geometric_mg").comparison_configuration())
        check_report(deepcopy(header), args, fixture, cpu, "writer", 0, 1)
        header.update(backend="cuda", nprocs=2, box_count=8, pressure_preconditioner="geometric_mg",
                      solver_options={**OPTIONS, "pressure_preconditioner": "geometric_mg"})
        check_report(deepcopy(header), args, fixture, cuda, "reader", 0, 1)
        for change, message in (
            ({"backend": "cpu"}, "expected cuda backend"),
            ({"pressure_preconditioner": "diagonal"}, "expected geometric_mg pressure preconditioner"),
            ({"solver_options": {**OPTIONS, "pressure_preconditioner": "normal_ldlt"}},
             "expected geometric_mg pressure preconditioner"),
            ({"box_count": 1}, "expected 2 ranks and 8 boxes"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, message):
                check_report({**deepcopy(header), **change}, args, fixture, cuda, "reader", 0, 1)

    def test_reject_nonfinite_and_negative_residuals(self):
        header, args, fixture, launch = self.report_fixture()
        for key, value in (("final_residual_l2", float("nan")), ("initial_residual_l2", float("inf")),
                           ("final_residual_l2", -1e-16), ("pressure_residual_l2", -1e-13)):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(RuntimeError, key):
                report = deepcopy(header)
                report["series"][0][key] = value
                check_report(report, args, fixture, launch, "writer", 0, 1)

    def test_reuse_original_cpu_receipt(self):
        launch = Launch(Path("cpu"), "sha", (), 1, 16)
        contract = {"pressure_preconditioner": launch.preconditioner}
        original_launch = launch.identity()
        del original_launch["backend"], original_launch["pressure_preconditioner"]
        with tempfile.TemporaryDirectory() as path:
            path = Path(path)
            report = path / "report.json"
            save(report, {})
            save(path / "run-status.json", {"role": "continuous", "returncode": 0,
                                           "run_contract": contract, "launch": original_launch,
                                           "report_sha256": checksum(report)})
            self.assertTrue(reuse_continuous(report, launch, contract)["reused"])
            with self.assertRaisesRegex(RuntimeError, "provenance"):
                reuse_continuous(report, replace(launch, backend="cuda"), contract)

    def test_reuse_rejects_changed_report_or_seed(self):
        launch = Launch(Path("cpu"), "sha", (), 1, 16)
        contract = {"grid_sha256": "grid", "initial_faces_sha256": "seed"}
        with tempfile.TemporaryDirectory() as path:
            path = Path(path)
            report = path / "report.json"
            save(report, {})
            save(path / "run-status.json", {"role": "continuous", "returncode": 0,
                                          "run_contract": contract, "launch": launch.identity(),
                                          "report_sha256": checksum(report)})
            self.assertTrue(reuse_continuous(report, launch, contract)["reused"])
            for changed in (replace(launch, backend="cuda"), replace(launch, preconditioner="geometric_mg")):
                with self.assertRaisesRegex(RuntimeError, "provenance"):
                    reuse_continuous(report, changed, contract)
            with self.assertRaisesRegex(RuntimeError, "provenance"):
                reuse_continuous(report, launch, {**contract, "initial_faces_sha256": "different"})
            save(report, {"wrong": True})
            with self.assertRaisesRegex(RuntimeError, "provenance"):
                reuse_continuous(report, launch, contract)


if __name__ == "__main__":
    unittest.main()
