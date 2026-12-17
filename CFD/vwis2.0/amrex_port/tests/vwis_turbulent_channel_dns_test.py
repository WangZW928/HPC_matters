#!/usr/bin/env python3
"""Exercise native CN/BDF2 clocks, SGS work and dual-volume momentum audits offline."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import turbulent_channel_dns as shared
import vwis_turbulent_channel_dns as native
from turbulent_channel_dns_test import synthetic_data, write_dns_fixture


def make_native(scheme, *, steps=128, sample_interval=2):
    color, old_rows = synthetic_data()
    seed = old_rows[0]
    ny = color["ny"]
    y = np.asarray(color["y_center"])
    dy = np.asarray(color["dy"])
    dual = np.r_[y[1]-y[0], (y[2:]-y[:-2])/2, y[-1]-y[-2]]
    height = dual.sum()
    dt = color["dt"]
    nu = color["nu"]
    base = np.asarray(seed["center"]["u"])
    shear = 2*nu*base[[0, -1]]/dy[[0, -1]]*[1, -1]
    base_dual_bulk = shared.weighted(base, dual)
    coefficient = (shear[0]-shear[-1])/height/base_dual_bulk
    variation = np.asarray(seed["center"]["uu"])-base**2
    metadata = {
        "schema": native.NATIVE_SCHEMA, "status": "COMPLETED", "backend": "offline_native_fixture",
        "shape": [color["nx"], ny, color["nz"]], "lx": color["lx"], "lz": color["lz"],
        "stretch": color["stretch"], "retau": color["retau"], "viscosity": nu,
        "streamwise_acceleration": 1, "dt": dt, "steps": steps, "sample_interval": sample_interval,
        "time_scheme": scheme, "nonlinear_solver": "newton_gmres", "pressure_preconditioner": "geometric_mg",
        "wall_gradient_method": "native_reflected_wall_face", "y_faces": color["y_face"],
        "y_centers": color["y_center"], "native_dual_dy": dual.tolist(), "native_dual_height": float(height),
        "solver_options": dict(relative_tolerance=1e-10, absolute_tolerance=1e-13, divergence_tolerance=1e-9,
                               max_iterations=40, pressure_relative_tolerance=1e-12,
                               pressure_absolute_tolerance=1e-13, pressure_max_iterations=100),
        "les": dict(model="smagorinsky", filter="full", average="local", cs2=0.01, max_cs2=0.5,
                    epsilon=1e-7, time_treatment="implicit", wall_treatment="mixing_length"),
    }
    rows = []
    velocity = 0.986/coefficient
    before = velocity
    for step in range(metadata["steps"]+1):
        bdf2 = scheme == "vwis_bdf2" and step > 1
        if step:
            if bdf2:
                new = (2*velocity-0.5*before+dt)/(1.5+dt*coefficient)
                derivative = (1.5*new-2*velocity+0.5*before)/dt
                wall_rate = -coefficient*new
            else:
                new = ((1-0.5*dt*coefficient)*velocity+dt)/(1+0.5*dt*coefficient)
                derivative = (new-velocity)/dt
                wall_rate = -coefficient*(velocity+new)/2
            before, velocity = velocity, new
        u = velocity/base_dual_bulk*base
        tau = list(velocity/base_dual_bulk*shear)
        center = dict(seed["center"], u=u.tolist(), uu=(u**2+variation).tolist())
        row = {
            "step": step, "time": step*dt,
            "pressure_time": (step if bdf2 or step == 0 else step-0.5)*dt,
            "pressure_linf": 0, "max_divergence": 0,
            "center": center, "bulk_velocity": shared.weighted(u, dy),
            "kinetic_energy": 0.5*shared.weighted(np.asarray(center["uu"])+np.asarray(center["vv"])
                                                 +np.asarray(center["ww"]), dy),
            "fluctuation_kinetic_energy": seed["fluctuation_kinetic_energy"],
            "wall_shear_lower": tau[0], "wall_shear_upper": tau[1],
            "wall_gradient_lower": tau[0]/nu, "wall_gradient_upper": tau[1]/nu,
            "native_dual_bulk_velocity": velocity,
        }
        if step:
            row.update({
                "advance_status": "Converged", "time_scheme": "vwis_bdf2" if bdf2 else "vwis_cn",
                "time_coefficient": 1.5 if bdf2 else 1, "pressure_residual_l2": 1e-15,
                "max_boundary_flux_error": 0, "iterations": 2, "pressure_iterations": 3,
                "linear_iterations": 4, "nonlinear_evaluations": 2, "rejected_steps": 0,
                "initial_residual_l2": 1e-4, "final_residual_l2": 1e-15, "min_spacing": float(dy.min()),
                "cfl_dt": 0.1,
                "native_momentum": dict(storage_rate=derivative, body_acceleration=1, wall_rate=wall_rate,
                                        residual=derivative-1-wall_rate),
                "les": dict(time=(step-1)*dt, cs2_min=0.01, cs2_max=0.01, eddy_viscosity_min=0,
                            eddy_viscosity_max=0.003, modeled_dissipation=2, boundary_work=0,
                            outlet_work=0, discrete_work=-2, interior_work=-2, work_residual=0),
            })
        rows.append(row)
    metadata["initial_checkpoint"] = {
        "run_id": "offline_source_fixture", "step": 60, "time": 60*dt, "dt": dt,
        "mac_max_divergence": 1e-14, "mac_bulk_velocity": rows[0]["bulk_velocity"],
        "mac_kinetic_energy": rows[0]["kinetic_energy"], "plane_moment_max_scaled_error": 1e-15,
        "wall_shear_max_scaled_error": 2e-15,
    }
    return metadata, rows


def write(path, metadata, rows, start=0, end=None):
    if end is None:
        end = metadata["steps"]
    series = [dict(row) for row in rows[start:end+1]]
    for row in series:
        step = row["step"]
        if step not in (start, end) and step % metadata["sample_interval"]:
            row.pop("center", None)
    path.write_text(json.dumps(dict(metadata, initial_step=start, stop_after=end, series=series,
                                    status="COMPLETED" if end == metadata["steps"] else "CHECKPOINTED",
                                    run_id="native_fixture",
                                    initialization="native_checkpoint" if start else "mac_checkpoint"),
                               allow_nan=False))
    return path


class NativeChannelTest(unittest.TestCase):
    dns_dir = None

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        if self.dns_dir is None:
            self.dns_dir = self.work/"fixture_dns"
            patch = mock.patch.object(shared, "DNS_FILES", write_dns_fixture(self.dns_dir))
            patch.start()
            self.addCleanup(patch.stop)

    def test_native_momentum_and_split_equivalence(self):
        for method in ("vwis_cn", "vwis_bdf2"):
            metadata, rows = make_native(method)
            full_path = write(self.work/"full.json", metadata, rows)
            first = write(self.work/"first.json", metadata, rows, end=43)
            second = write(self.work/"second.json", metadata, rows, start=43)
            full, profiles = native.analyze([full_path], self.dns_dir)
            continued, continued_profiles = native.analyze([first, second], self.dns_dir)
            self.assertEqual(full["statistics"], continued["statistics"])
            self.assertEqual(profiles, continued_profiles)
            self.assertTrue(full["guard"]["passed"])
            self.assertFalse(full["production_readiness"]["passed"])  # 8 profiles per block
            self.assertTrue(full["momentum_balance"]["discrete_vwis"]["available"])
            self.assertFalse(full["momentum_balance"]["finite_window_face_integral"]["applicable"])
            self.assertLess(full["momentum_balance"]["discrete_vwis"]["max_abs_residual"], 1e-12)
            self.assertNotEqual(full["momentum_balance"]["physical_volume_estimate"]["defect"], 0)
            self.assertTrue(full["dns_comparison"]["available"])
            self.assertEqual(len(full["sampling"]["blocks"]), 8)
            self.assertFalse(any(row["location"] == "face" for row in profiles))
            with self.assertRaisesRegex(shared.AuditError, "missing, overlapping"):
                native.analyze([second], self.dns_dir)

    def test_v2_preserves_wall_damping_through_restart_and_cli(self):
        metadata, rows = make_native("vwis_bdf2")
        v1, v1_profiles = native.analyze(
            [write(self.work/"v1.json", metadata, rows)], self.dns_dir
        )
        # Reuse the same accepted series to isolate the metadata path.
        damping = {"wall_damping": "van_driest", "wall_damping_a_plus": 26}
        v2_metadata = dict(metadata, schema="avwis-vwis-turbulent-channel-v2", **damping)
        v2, v2_profiles = native.analyze(
            [write(self.work/"v2.json", v2_metadata, rows)], self.dns_dir
        )
        first = write(self.work/"first-v2.json", v2_metadata, rows, end=43)
        resumed = write(self.work/"resumed-v2.json", v2_metadata, rows, start=43)
        continued, continued_profiles = native.analyze([first, resumed], self.dns_dir)

        self.assertEqual(v2["configuration"], dict(v1["configuration"], **damping))
        self.assertEqual(continued["configuration"], v2["configuration"])
        for key in ("statistics", "sampling", "momentum_balance", "native_step_diagnostics",
                    "guard", "production_readiness", "dns_agreement", "dns_comparison"):
            self.assertEqual(v1[key], v2[key])
            self.assertEqual(v2[key], continued[key])
        self.assertEqual(v1_profiles, v2_profiles)
        self.assertEqual(v2_profiles, continued_profiles)

        output = self.work/"v2-audit.json"
        table = self.work/"v2-profiles.csv"
        cli = ["vwis_turbulent_channel_dns.py", "--segment", str(first), "--segment", str(resumed),
               "--dns-dir", str(self.dns_dir), "--output", str(output), "--profiles", str(table)]
        with mock.patch.object(sys, "argv", cli):
            self.assertEqual(native.main(), 0)
        report = json.loads(output.read_text())
        self.assertEqual(report["configuration"], v2["configuration"])
        self.assertEqual(report["profile_table"]["sha256"], shared.hash_file(table))

    def test_wall_damping_schema_rejects_malformed_metadata(self):
        metadata, _ = make_native("vwis_cn")
        v2 = dict(metadata, schema="avwis-vwis-turbulent-channel-v2")
        for fields in ({"wall_damping": "van_driest"}, {"wall_damping_a_plus": 26},
                       {"wall_damping": "van_driest", "wall_damping_a_plus": 26}):
            with self.subTest(v1_fields=fields):
                with self.assertRaisesRegex(shared.AuditError, "v1 report contains v2 wall damping"):
                    native.physical_setup(dict(metadata, **fields))

        for fields in ({}, {"wall_damping": "van_driest"}, {"wall_damping_a_plus": 26},
                       {"wall_damping": "none", "wall_damping_a_plus": 26},
                       {"wall_damping": "van_driest", "wall_damping_a_plus": 25},
                       {"wall_damping": "van_driest", "wall_damping_a_plus": "26"},
                       {"wall_damping": "van_driest", "wall_damping_a_plus": True},
                       {"wall_damping": "van_driest", "wall_damping_a_plus": 10**1000},
                       {"wall_damping": "van_driest", "wall_damping_a_plus": float("inf")}):
            with self.subTest(v2_fields=fields):
                with self.assertRaisesRegex(shared.AuditError, "native v2 requires wall_damping=van_driest"):
                    native.physical_setup(dict(v2, **fields))

        unknown = dict(v2, schema="avwis-vwis-turbulent-channel-v3",
                       wall_damping="van_driest", wall_damping_a_plus=26)
        with self.assertRaisesRegex(shared.AuditError, "unsupported or incomplete"):
            native.physical_setup(unknown)
        nested = dict(metadata, les=dict(metadata["les"], wall_damping="van_driest"))
        with self.assertRaisesRegex(shared.AuditError, "top level"):
            native.physical_setup(nested)

    def test_restart_rejects_mixed_schemas_and_invalid_v2_continuation(self):
        metadata, rows = make_native("vwis_bdf2")
        v2 = dict(metadata, schema="avwis-vwis-turbulent-channel-v2",
                  wall_damping="van_driest", wall_damping_a_plus=26)
        for start, continuation in ((metadata, v2), (v2, metadata)):
            with self.subTest(start=start["schema"], continuation=continuation["schema"]):
                first = write(self.work/"first.json", start, rows, end=43)
                resumed = write(self.work/"resumed.json", continuation, rows, start=43)
                with self.assertRaisesRegex(shared.AuditError, "incompatible native restart configuration"):
                    native.analyze([first, resumed], self.dns_dir)

        first = write(self.work/"first.json", v2, rows, end=43)
        resumed = write(self.work/"resumed.json", dict(v2, wall_damping_a_plus=27), rows, start=43)
        with self.assertRaisesRegex(shared.AuditError, "wall_damping_a_plus=26"):
            native.analyze([first, resumed], self.dns_dir)

    def test_legacy_only_physical_budget(self):
        metadata, rows = make_native("vwis_bdf2")
        del metadata["native_dual_dy"], metadata["native_dual_height"]
        for row in rows:
            row.pop("native_dual_bulk_velocity")
            row.pop("native_momentum", None)
        report, _ = native.analyze([write(self.work/"legacy.json", metadata, rows)], self.dns_dir)
        self.assertFalse(report["momentum_balance"]["discrete_vwis"]["available"])
        self.assertFalse(report["production_readiness"]["passed"])

    def test_fail_closed(self):
        metadata, good = make_native("vwis_bdf2")
        for step, key, value, reason in (
            (2, "pressure_time", 0.3, "pressure clock"),
            (3, "advance_status", "IterationLimit", "advance status"),
            (4, "max_divergence", 0.1, "divergence"),
            (5, "final_residual_l2", 1e-4, "Newton residual"),
            (6, "wall_shear_lower", -1, "signed native wall"),
        ):
            rows = copy.deepcopy(good)
            rows[step][key] = value
            with self.assertRaisesRegex(shared.AuditError, reason):
                native.analyze([write(self.work/"bad.json", metadata, rows)], self.dns_dir)
        rows = copy.deepcopy(good)
        rows[7]["les"]["time"] += metadata["dt"]
        with self.assertRaisesRegex(shared.AuditError, "old-endpoint"):
            native.analyze([write(self.work/"bad.json", metadata, rows)], self.dns_dir)
        rows = copy.deepcopy(good)
        rows[7]["les"]["interior_work"] *= -1
        with self.assertRaisesRegex(shared.AuditError, "work budget"):
            native.analyze([write(self.work/"bad.json", metadata, rows)], self.dns_dir)
        rows = copy.deepcopy(good)
        rows[7]["native_momentum"]["wall_rate"] += 0.2
        with self.assertRaisesRegex(shared.AuditError, "dual momentum wall_rate"):
            native.analyze([write(self.work/"bad.json", metadata, rows)], self.dns_dir)
        rows = copy.deepcopy(good)
        rows[8].pop("center")
        with self.assertRaisesRegex(shared.AuditError, "missing native profile"):
            native.analyze([write(self.work/"bad.json", metadata, rows)], self.dns_dir)

    def test_native_production_uses_verified_native_spinup_and_block_counts(self):
        metadata, rows = make_native("vwis_bdf2", steps=184, sample_interval=1)
        first = write(self.work/"production-first.json", metadata, rows, end=43)
        latest = write(self.work/"production-restart.json", metadata, rows, start=43)
        paths = [first, latest]

        # With dt=0.2, the averaging anchor at step 50 has 10 native outer
        # times before it. The source MAC trajectory separately has 12.
        accepted, _ = native.analyze(paths, self.dns_dir, start_step=50)
        self.assertTrue(accepted["production_readiness"]["passed"])
        self.assertTrue(accepted["mac_source_import"]["verified"])
        self.assertEqual(accepted["sampling"]["native_spinup_steps"], 50)
        self.assertEqual(accepted["sampling"]["native_spinup_outer_times"], 10)
        self.assertEqual(accepted["sampling"]["source_mac_outer_times"], 12)
        self.assertGreaterEqual(min(block["samples"] for block in accepted["sampling"]["blocks"]), 16)
        self.assertTrue(accepted["momentum_balance"]["discrete_vwis"]["available"])

        too_early, _ = native.analyze(paths, self.dns_dir, start_step=49)
        self.assertTrue(too_early["guard"]["passed"])
        self.assertFalse(too_early["production_readiness"]["passed"])
        self.assertEqual({name for name, passed in too_early["production_readiness"]["checks"].items()
                          if not passed}, {"native_spinup_outer_time"})
        self.assertAlmostEqual(too_early["sampling"]["native_spinup_outer_times"], 9.8)
        self.assertEqual(too_early["sampling"]["source_mac_outer_times"], 12)

    def test_legacy_missing_mac_import_fields_remain_diagnostic(self):
        metadata, rows = make_native("vwis_cn", steps=184, sample_interval=1)
        for field in ("mac_max_divergence", "mac_kinetic_energy", "plane_moment_max_scaled_error",
                      "wall_shear_max_scaled_error"):
            with self.subTest(field=field):
                incomplete = copy.deepcopy(metadata)
                del incomplete["initial_checkpoint"][field]
                path = write(self.work/"legacy-mac-source.json", incomplete, rows)
                audit, profiles = native.analyze([path], self.dns_dir, start_step=50)
                self.assertTrue(audit["guard"]["passed"])
                self.assertTrue(audit["dns_comparison"]["available"])
                self.assertTrue(profiles)
                self.assertEqual(audit["mac_source_import"], {"verified": False, "missing_fields": [field]})
                self.assertFalse(audit["production_readiness"]["passed"])
                self.assertEqual({key for key, ok in audit["production_readiness"]["checks"].items()
                                  if not ok}, {"verified_mac_source_import"})

    def test_invalid_mac_sources_cannot_qualify(self):
        metadata, rows = make_native("vwis_bdf2", steps=184, sample_interval=1)
        for field, value, reason in (
            ("plane_moment_max_scaled_error", 6e-12, "invalid MAC import diagnostic plane_moment"),
            ("wall_shear_max_scaled_error", 6e-12, "invalid MAC import diagnostic wall_shear"),
            ("mac_max_divergence", 1e-4, "source MAC divergence exceeds"),
            ("mac_max_divergence", -1e-14, "invalid MAC source identity"),
            ("mac_kinetic_energy", -1.0, "invalid MAC source identity"),
            ("mac_kinetic_energy", rows[0]["kinetic_energy"]+0.01, "kinetic_energy disagrees"),
            ("mac_bulk_velocity", rows[0]["bulk_velocity"]+0.01, "bulk_velocity disagrees"),
        ):
            with self.subTest(field=field, value=value):
                invalid = copy.deepcopy(metadata)
                invalid["initial_checkpoint"][field] = value
                path = write(self.work/"invalid-mac-source.json", invalid, rows)
                with self.assertRaisesRegex(shared.AuditError, reason):
                    native.analyze([path], self.dns_dir, start_step=50)

    def test_native_production_status_is_independent_of_dns_availability(self):
        metadata, rows = make_native("vwis_cn", steps=184, sample_interval=1)
        path = write(self.work/"production.json", metadata, rows)
        verified, _ = native.analyze([path], self.dns_dir, start_step=50)
        self.assertTrue(verified["production_readiness"]["passed"])
        self.assertTrue(verified["dns_comparison"]["available"])

        output = self.work/"audit.json"
        table = self.work/"profiles.csv"
        cli = ["vwis_turbulent_channel_dns.py", "--segment", str(path), "--start-step", "50",
               "--dns-dir", str(self.work/"missing_dns"), "--output", str(output), "--profiles", str(table)]
        for acceptance, expected_status in (("--require-production", 0), ("--require-agreement", 1)):
            with self.subTest(acceptance=acceptance), mock.patch.object(sys, "argv", [*cli, acceptance]):
                self.assertEqual(native.main(), expected_status)
                report = json.loads(output.read_text())
                self.assertEqual(report["guard"], verified["guard"])
                self.assertEqual(report["production_readiness"], verified["production_readiness"])
                self.assertFalse(report["dns_comparison"]["available"])
                self.assertFalse(report["dns_agreement"]["passed"])
                self.assertEqual(report["dns_agreement"]["numerical_targets_passed"],
                                 {"drive": False, "measured": False})
                self.assertIsNone(report["profile_table"])
                self.assertFalse(table.exists())

    def test_cli_profiles_and_output_collision(self):
        metadata, rows = make_native("vwis_cn", steps=8)
        path = write(self.work/"segment.json", metadata, rows)
        output = self.work/"audit.json"
        table = self.work/"profiles.csv"
        cli = ["vwis_turbulent_channel_dns.py", "--segment", str(path), "--dns-dir", str(self.dns_dir)]
        with mock.patch.object(sys, "argv", [*cli, "--output", str(output), "--profiles", str(table)]):
            self.assertEqual(native.main(), 0)
        report = json.loads(output.read_text())
        self.assertTrue(report["guard"]["passed"])
        self.assertFalse(report["production_readiness"]["passed"])
        self.assertEqual(report["profile_table"]["sha256"], shared.hash_file(table))
        before = path.read_bytes()
        with mock.patch.object(sys, "argv", [*cli, "--output", str(path)]):
            self.assertEqual(native.main(), 1)
        self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    NativeChannelTest.dns_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    unittest.main(argv=[sys.argv[0]])
