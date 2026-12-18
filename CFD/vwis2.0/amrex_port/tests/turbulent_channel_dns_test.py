#!/usr/bin/env python3
"""Exercise DNS and channel records with a manufactured, nonstationary momentum budget."""

import contextlib
import copy
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import turbulent_channel_dns as audit
from turbulent_channel_dns_refinement import refinement
from turbulent_channel_dns import (
    AuditError, DNS_FILES, DNS_RETAU, analyze, fold_face, hash_file, pool, read_dns, statistics,
)


def json_text(data):
    return json.dumps(data, allow_nan=False)


def profile(uv, viscous, sgs):
    return {"uv": uv.tolist(), "viscous": viscous.tolist(), "sgs": sgs.tolist(),
            "total": (viscous+sgs-uv).tolist()}


def synthetic_data(laminar=False, retau=DNS_RETAU, n=24):
    yf = 1+np.tanh(1.8*np.linspace(-1, 1, n+1))/np.tanh(1.8)
    yc = 0.5*(yf[:-1]+yf[1:])
    dy = np.diff(yf)
    nu = 1/retau
    metadata = dict(schema_version=1, run_id=f"synthetic-storage-test-{n}", nx=32, ny=n, nz=16,
                    lx=2*math.pi, lz=math.pi, stretch=1.8, retau=retau, nu=nu, cs=0.12, dt=0.2,
                    spinup=100, sample_interval=1, seed=42, perturbation=0 if laminar else 1, laminar=laminar,
                    integrate_budget=True, acceleration=1, density=1, half_height=1, cfl_limit=1,
                    diffusion_limit=0.5, divergence_limit=1e-8, backend="synthetic",
                    y_face=yf.tolist(), y_center=yc.tolist(), dy=dy.tolist(), guard_passed=True)
    envelope = np.sin(0.5*math.pi*yc)
    base = np.tanh(10*yc*(2-yc))
    base *= dy[0]/(2*nu*base[0])
    var = np.stack((2*envelope, 0.7*envelope, envelope))*int(not laminar)
    covariance = -0.35*envelope*np.cos(0.5*math.pi*yc)*int(not laminar)

    def gradient(u):
        return np.r_[2*u[0]/dy[0], np.diff(u)/np.diff(yc), -2*u[-1]/dy[-1]]

    accepted = []
    previous_u = None
    for i in range(129):
        u = base + 0.03*math.sin(2*math.pi*i/16)*envelope
        mean = np.stack((u, np.zeros(n), np.zeros(n)))
        raw = mean**2+var
        stress = nu*gradient(u)
        instantaneous = profile(-0.1*np.sin(math.pi*yf), stress, 0.02*np.sin(math.pi*yf))
        step = metadata["spinup"]+i
        friction = math.sqrt(0.5*(stress[0]-stress[-1]))
        if i:
            storage = (u-previous_u)/metadata["dt"]
            tau_lower = 1-0.5*(storage@dy)
            total = np.r_[tau_lower, tau_lower+np.cumsum(dy*(storage-1))]
            viscous = 0.5*nu*gradient(u+previous_u)
            viscous[[0, -1]] = total[[0, -1]]
            sgs = 0.04*np.sin(math.pi*yf)
            budget = profile(viscous+sgs-total, viscous, sgs)
        else:
            budget = None
        kinetic = 0.25*float(np.sum(raw@dy))
        row = dict(schema_version=1, run_id=metadata["run_id"], step=step, time=step*metadata["dt"],
                   kind="sample" if i else "anchor", sample_index=i,
                   window_start_step=step-1 if i else step, window_steps=int(i > 0),
                   bulk_velocity=0.5*float(u@dy), kinetic_energy=kinetic, mac_kinetic_energy=kinetic,
                   fluctuation_kinetic_energy=0.25*float(np.sum(var@dy)),
                   wall_shear_lower=stress[0], wall_shear_upper=stress[-1],
                   wall_gradient_lower=stress[0]/nu, wall_gradient_upper=stress[-1]/nu,
                   friction_velocity=friction, retau_measured=friction/nu,
                   max_abs_divergence=0, l2_divergence=0, max_abs_wall_normal_velocity=0,
                   max_abs_wall_tangential_velocity=0, max_eddy_viscosity=0.003,
                   cfl=0.4, diffusive_cfl=0.3,
                   face=instantaneous, budget=budget,
                   center=dict(zip(("u", "v", "w", "uu", "vv", "ww", "uv"),
                                   [*mean.tolist(), *raw.tolist(), covariance.tolist()])))
        accepted.append(row)
        previous_u = u
    return metadata, accepted


def write_segment(directory, name, metadata, rows, start, final, initial=None):
    report = directory/f"{name}.json"
    samples = directory/f"{name}.jsonl"
    initial = dict(rows[0] if initial is None else initial, kind="initial",
                   step=start, time=start*metadata["dt"])
    document = dict(metadata, start_step=start, step=final["step"], time=final["time"],
                    sample_index=final["sample_index"], sample_step=final["step"],
                    initial=initial, final=dict(final, kind="final"))
    report.write_text(json_text(document)+"\n", encoding="utf-8")
    samples.write_text("".join(json_text(row)+"\n" for row in rows), encoding="utf-8")
    return report, samples


def write_dns_fixture(directory):
    """Generate unit-only DNS-format tables under fixture-specific pinned hashes."""
    directory.mkdir()
    y = np.linspace(0, 0.99, 96)
    yp = DNS_RETAU*y
    molecular = (1-y)*np.exp(-50*y)
    uv = molecular-(1-y)
    var = np.stack((3*y, 2*y, y))
    zeros = np.zeros_like(y)
    mean = np.stack((y, yp, 15*np.tanh(15*y), molecular, zeros, zeros))
    stress = np.stack((y, yp, *var, uv, zeros, zeros, 0.5*var.sum(axis=0)))
    files = []
    for (name, _, columns), table in zip(DNS_FILES, (mean, stress)):
        path = directory/name
        np.savetxt(path, table.T, fmt="%.17g", header="manufactured unit-test data", comments="% ")
        files.append((name, hash_file(path), columns))
    return tuple(files)

class ChannelDNSTest(unittest.TestCase):
    dns_dir = None
    artifacts = None

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.cfg, self.rows = synthetic_data()
        if self.dns_dir is None:
            self.dns_dir = self.work/"fixture_dns"
            patch = mock.patch.object(audit, "DNS_FILES", write_dns_fixture(self.dns_dir))
            patch.start()
            self.addCleanup(patch.stop)

    def run_audit(self, rows=None, options=None):
        rows = self.rows if rows is None else rows
        options = self.cfg if options is None else options
        segment = write_segment(self.work, "single", options, rows, 0, self.rows[-1])
        return analyze([segment], self.dns_dir)

    def test_pinned_dns(self):
        y, profiles = read_dns(self.dns_dir)
        self.assertEqual(len(y), 96)
        self.assertEqual(y[0], 0)
        self.assertLess(y[-1], 1)
        self.assertGreater(profiles["minus_uv_plus"].max(), 0.6)
        corrupted = self.work / "wrong"
        corrupted.mkdir()
        for name, _, _ in DNS_FILES:
            (corrupted/name).write_bytes((self.dns_dir/name).read_bytes()+b"\n")
        with self.assertRaisesRegex(AuditError, "SHA256"):
            read_dns(corrupted)

    def test_near_wall_errors_select_centers_and_full_layer_widths(self):
        faces = np.array([0.0, 0.3, 0.7, 0.8, 1.0])
        y = (faces[:-1]+faces[1:])/2
        dy = np.diff(faces)
        dns_y = np.array([0.0, 0.2, 0.6, 1.0])
        dns = {key: i+1+dns_y for i, key in enumerate(audit.PROFILE)}
        dns["v_rms_plus"] = np.zeros_like(dns_y)
        perturbation = np.array([1.0, -2.0, 50.0, 100.0])
        profiles = {key: np.interp(y, dns_y, reference)+perturbation for key, reference in dns.items()}
        diagnostic = audit.near_wall_profile_errors(y, dy, 100*y, profiles, dns_y, dns)
        self.assertTrue(diagnostic["available"])
        self.assertFalse(diagnostic["used_in_acceptance"])
        self.assertEqual(diagnostic["point_count"], 2)
        self.assertAlmostEqual(diagnostic["covered_width"], 0.7)
        self.assertEqual(diagnostic["y_over_delta_range"], [0.15, 0.5])
        self.assertEqual(diagnostic["y_plus_range"], [15.0, 50.0])
        for key, reference in dns.items():
            values = diagnostic["profiles"][key]
            if key == "v_rms_plus":
                self.assertFalse(values["available"])
                self.assertIsNone(values["dy_weighted_relative_l2"])
                self.assertIn("Zero DNS", values["reason"])
            else:
                expected = math.sqrt(
                    (dy[:2] @ perturbation[:2]**2) / (dy[:2] @ np.interp(y[:2], dns_y, reference)**2)
                )
                self.assertTrue(values["available"])
                self.assertAlmostEqual(values["dy_weighted_relative_l2"], expected)
            self.assertNotIn("dns_peak", values)

        no_centers = audit.near_wall_profile_errors(y, dy, 400*y, profiles, dns_y, dns)
        self.assertFalse(no_centers["available"])
        self.assertEqual(no_centers["point_count"], 0)
        self.assertEqual(no_centers["covered_width"], 0)
        self.assertIsNone(no_centers["y_over_delta_range"])
        self.assertIsNone(no_centers["y_plus_range"])
        self.assertTrue(all(not value["available"] and value["dy_weighted_relative_l2"] is None
                            and "No original center" in value["reason"]
                            for value in no_centers["profiles"].values()))
        audit.strict_json(json_text(no_centers))

    def test_manufactured_window_and_restart(self):
        full, profiles = self.run_audit()
        self.assertTrue(full["guard"]["passed"])
        self.assertTrue(full["production_readiness"]["passed"])
        self.assertTrue(full["dns_comparison"]["available"])
        self.assertLess(full["momentum_balance"]["max_plane_window_defect"], 2e-13)
        self.assertEqual(full["sampling"]["blocks"][0]["samples"], 16)
        self.assertEqual(full["sampling"]["blocks"][-1]["samples"], 16)
        self.assertTrue(any(row["y_over_delta"] == 1 and row["dns_value_plus"] is None for row in profiles))
        self.assertTrue(any(row["quantity"] == "sgs_plus" for row in profiles))
        diagnostic = full["dns_comparison"]["drive"]["near_wall_profile_errors"]
        rows = [row for row in profiles if row["quantity"] == "v_rms_plus" and row["normalization"] == "drive"
                and row["y_plus"] <= 50 and row["dns_value_plus"] is not None]
        expected = math.sqrt(
            math.fsum(row["dy"]*(row["value_plus"]-row["dns_value_plus"])**2 for row in rows)
            / math.fsum(row["dy"]*row["dns_value_plus"]**2 for row in rows)
        )
        self.assertEqual(diagnostic["point_count"], len(rows))
        self.assertAlmostEqual(diagnostic["profiles"]["v_rms_plus"]["dy_weighted_relative_l2"], expected)
        self.assertNotIn("near_wall_profile_errors", full["dns_comparison"]["measured"])
        n = 44
        first = write_segment(self.work, "first", self.cfg, self.rows[:n], 0, self.rows[n-1])
        second = write_segment(self.work, "second", self.cfg, self.rows[n:], self.rows[n-1]["step"],
                               self.rows[-1], self.rows[n-1])
        stitched, stitched_profiles = analyze([first, second], self.dns_dir)
        self.assertEqual(full["statistics"], stitched["statistics"])
        self.assertEqual(profiles, stitched_profiles)
        shared = self.work/"single.jsonl"
        appended, _ = analyze([(first[0], shared), (second[0], shared)], self.dns_dir)
        self.assertEqual(full["statistics"], appended["statistics"])
        wrong_initial = write_segment(self.work, "wrong_initial", self.cfg, self.rows[n:],
                                      self.rows[n-1]["step"], self.rows[-1], self.rows[n-2])
        with self.assertRaisesRegex(AuditError, "restart state"):
            analyze([first, wrong_initial], self.dns_dir)
        with self.assertRaisesRegex(AuditError, "incomplete restart chain"):
            analyze([first, write_segment(self.work, "gap", self.cfg, self.rows[n:],
                                          self.rows[n]["step"], self.rows[-1])], self.dns_dir)
        with self.assertRaisesRegex(AuditError, "incompatible restart"):
            analyze([first, write_segment(self.work, "wrong", dict(self.cfg, seed=0), self.rows[n:],
                                          self.rows[n-1]["step"], self.rows[-1])], self.dns_dir)

    def test_fold_and_pool_before_subtraction(self):
        old = np.array([[2, 2, 4, 4], [1, 1, -1, -1], [0]*4,
                        [5, 5, 17, 17], [2]*4, [1]*4, [1.8, 1.8, -3.8, -3.8]])
        new = np.array([[4, 4, 8, 8], [2, 2, -2, -2], [0]*4,
                        [17, 17, 65, 65], [5]*4, [1]*4, [7.8, 7.8, -15.8, -15.8]])
        flux = np.zeros((4, 5))
        flux[1, [0, -1]] = [1, -1]
        flux[3] = flux[1]
        setup = dict(self.cfg, dy=[0.5]*4, y_center=[0.25, 0.75, 1.25, 1.75], y_face=[0, 0.5, 1, 1.5, 2], ny=4)
        records = [(0, old, flux, None, 0), (1, new, flux, flux, 0)]
        result = pool(setup, records, 0, setup["dt"])
        summary, fields, native = statistics(setup, result)
        self.assertAlmostEqual(summary["bulk_velocity"], 4.5)
        np.testing.assert_allclose(fields["u_rms_plus"], math.sqrt(26-4.5**2), equal_nan=False)
        np.testing.assert_allclose(fields["minus_uv_plus"], -(7.3-4.5*1.5))
        np.testing.assert_allclose(native["native_total_plus"], fold_face(flux[3]))

    def test_physical_face_integral_with_asymmetric_linear_acceleration(self):
        half, drive, seconds = 1.3, 1.4, 2.5
        rate_at_wall, slope = 0.2, 0.1
        for faces in ([0, 0.2, 1, 1.8, 2], [0, 0.2, 0.6, 1.4, 1.8, 2]):
            with self.subTest(ny=len(faces)-1):
                y = half*np.asarray(faces)
                dy = np.diff(y)
                yc = 0.5*(y[1:]+y[:-1])
                n = len(dy)
                setup = dict(ny=n, half_height=half, acceleration=drive, dy=dy, y_face=y,
                             y_center=yc)
                full_widths = dy.copy()
                _, folded_widths = audit.folded_center_mesh(setup)
                self.assertAlmostEqual(folded_widths.sum(), half)
                np.testing.assert_array_equal(setup["dy"], full_widths)
                u0 = 1+np.sin(yc)
                u1 = u0+seconds*(rate_at_wall+slope*yc)
                # The physical shear is a quadratic with an arbitrary,
                # asymmetric integration constant. The endpoint velocity
                # increment is its exact layer-average acceleration.
                shear = 1.6+(rate_at_wall-drive)*y+0.5*slope*y**2
                bulk, info, reconstructed, storage = audit.finite_window_face_integral(
                    setup, u0, u1, seconds, shear
                )
                lower_faces = y[:n//2+1]
                expected_bulk = rate_at_wall+slope*half
                np.testing.assert_allclose(storage, expected_bulk*(half-lower_faces), atol=2e-14)
                np.testing.assert_allclose(reconstructed, (drive-expected_bulk)*(half-lower_faces),
                                           atol=2e-14)
                self.assertAlmostEqual(bulk, expected_bulk)
                self.assertAlmostEqual(info["wall_integrated_storage_plus"], expected_bulk/drive)
                self.assertLess(info["peak_abs_folded_closure_plus"], 1e-13)
                self.assertLess(info["peak_abs_signed_closure_plus"], 1e-13)
                self.assertEqual(len(reconstructed), len(lower_faces))

                # An even-in-y face error cancels in the folded stress.
                # The full-height closure must still detect it.
                wrong_shear = shear.copy()
                wrong_shear[[1, -2]] += 0.02*drive*half
                _, wrong_info, _, _ = audit.finite_window_face_integral(
                    setup, u0, u1, seconds, wrong_shear
                )
                self.assertLess(wrong_info["peak_abs_folded_closure_plus"], 1e-13)
                self.assertAlmostEqual(wrong_info["peak_abs_signed_closure_plus"], 0.02)

    def test_finite_window_retains_raw_dns_error_on_odd_and_even_grids(self):
        for ny in (24, 25):
            with self.subTest(ny=ny):
                cfg, all_rows = synthetic_data(n=ny)
                rows = all_rows[:123]
                segment = write_segment(self.work, f"window-{ny}", cfg, rows, 0, rows[-1])
                report, profiles = analyze([segment], self.dns_dir)
                momentum = report["momentum_balance"]
                info = momentum["finite_window_face_integral"]
                self.assertTrue(info["available"])
                self.assertGreater(abs(momentum["bulk_storage"]), 1e-6)
                self.assertAlmostEqual(info["wall_integrated_storage_plus"], momentum["bulk_storage"])
                self.assertLess(info["peak_abs_folded_closure_plus"], 2e-13)
                self.assertLess(info["peak_abs_signed_closure_plus"], 2e-13)
                drive = report["dns_comparison"]["drive"]
                decomposition = drive["finite_window_face_integral"]
                raw_rows = [row for row in profiles if row["normalization"] == "drive"
                            and row["quantity"] == "native_total_plus"]
                common = [row for row in raw_rows if row["dns_value_plus"] is not None]
                expected_raw = math.sqrt(
                    math.fsum(row["dy"]*(row["value_plus"]-row["dns_value_plus"])**2 for row in common)
                    / math.fsum(row["dy"]*row["dns_value_plus"]**2 for row in common)
                )
                self.assertEqual(len(raw_rows), ny//2+1)
                self.assertAlmostEqual(raw_rows[-1]["y_over_delta"], cfg["y_face"][ny//2])
                self.assertAlmostEqual(drive["profiles"]["native_total_plus"]["dy_weighted_relative_l2"],
                                       expected_raw)
                self.assertAlmostEqual(decomposition["raw_total_vs_dns_relative_l2"], expected_raw)
                self.assertNotIn("storage_adjusted_total_plus", drive["profiles"])
                self.assertGreater(decomposition["integrated_storage_relative_l2"], 1e-6)
                if ny % 2:
                    self.assertIsNone(report["statistics"]["unfolded_midplane_total_shear_plus_drive"])
                    self.assertLess(raw_rows[-1]["y_over_delta"], 1)
                else:
                    self.assertAlmostEqual(raw_rows[-1]["y_over_delta"], 1)

    def test_short_zero_drag_cli_diagnostic_is_finite(self):
        cfg, all_rows = synthetic_data(laminar=True)
        rows = all_rows[:2]
        dy = np.asarray(cfg["dy"])
        yc = np.asarray(cfg["y_center"])
        n = cfg["ny"]
        zeros = np.zeros(n+1)
        rate = np.ones(n)
        rate[[0, -1]] = 0
        rate *= 2/(rate @ dy)
        for i, row in enumerate(rows):
            u = i*cfg["dt"]*rate
            viscous = cfg["nu"]*np.r_[0, np.diff(u)/np.diff(yc), 0]
            mean_square = u**2
            row["center"] = dict(u=u.tolist(), uu=mean_square.tolist(),
                                 **{key: [0.0]*n for key in ("v", "w", "vv", "ww", "uv")})
            row["face"] = profile(zeros, viscous, zeros)
            energy = 0.25*float(mean_square @ dy)
            row.update(bulk_velocity=0.5*float(u @ dy), kinetic_energy=energy, mac_kinetic_energy=energy,
                       fluctuation_kinetic_energy=0.0, wall_shear_lower=0.0, wall_shear_upper=0.0,
                       wall_gradient_lower=0.0, wall_gradient_upper=0.0,
                       friction_velocity=0.0, retau_measured=0.0)
        total = np.r_[0, np.cumsum(dy*(rate-1))]
        total[-1] = 0
        viscous = 0.5*np.asarray(rows[-1]["face"]["viscous"])
        rows[-1]["budget"] = profile(viscous-total, viscous, zeros)
        segment = write_segment(self.work, "zero-drag", cfg, rows, 0, rows[-1])
        output = self.work/"zero-drag-audit.json"
        table = self.work/"zero-drag-profiles.csv"
        args = ["turbulent_channel_dns.py", "--segment", *map(str, segment), "--dns-dir", str(self.dns_dir),
                "--output", str(output), "--profiles", str(table)]
        with mock.patch.object(sys, "argv", args):
            self.assertEqual(audit.main(), 1)
        report = audit.strict_json(output.read_text())
        self.assertFalse(report["guard"]["passed"])
        self.assertFalse(report["production_readiness"]["passed"])
        self.assertIsNone(report["statistics"]["re_tau_measured"])
        self.assertIsNone(report["dns_comparison"]["measured"])
        self.assertTrue(report["dns_comparison"]["available"])
        self.assertTrue(table.is_file())
        self.assertAlmostEqual(report["momentum_balance"]["bulk_storage"], 1)
        self.assertLess(report["momentum_balance"]["finite_window_face_integral"]
                        ["peak_abs_signed_closure_plus"], 2e-13)

    def test_reject_missing_repeated_wrong_wall_and_budget(self):
        with self.assertRaisesRegex(AuditError, "missing, repeated"):
            self.run_audit(self.rows[:8]+self.rows[9:])
        with self.assertRaisesRegex(AuditError, "missing, repeated"):
            self.run_audit(self.rows[:8]+self.rows[7:])
        with self.assertRaisesRegex(AuditError, "missing accepted data"):
            self.run_audit(self.rows[:-1])
        with self.assertRaisesRegex(AuditError, "missing, repeated"):
            self.run_audit(self.rows[1:])
        bad = copy.deepcopy(self.rows)
        bad[3]["face"]["viscous"][-1] *= -1
        bad[3]["face"]["total"][-1] *= -1
        with self.assertRaisesRegex(AuditError, "signed wall shear"):
            self.run_audit(bad)
        bad = copy.deepcopy(self.rows)
        bad[5]["budget"]["uv"][3] += 0.01
        bad[5]["budget"]["total"][3] -= 0.01
        with self.assertRaisesRegex(AuditError, "momentum budget"):
            self.run_audit(bad)
        bad = copy.deepcopy(self.rows)
        bad[7]["time"] += 0.010
        with self.assertRaisesRegex(AuditError, "sample clock"):
            self.run_audit(bad)

    def test_laminar_and_dns_failure_are_distinct(self):
        cfg, rows = synthetic_data(laminar=True)
        segment = write_segment(self.work, "laminar", cfg, rows, 0, rows[-1])
        report, _ = analyze([segment], self.dns_dir)
        self.assertFalse(report["guard"]["passed"])
        self.assertFalse(report["guard"]["checks"]["transverse_fluctuations"])
        self.assertTrue(report["dns_comparison"]["available"])
        segment = write_segment(self.work, "ok", self.cfg, self.rows, 0, self.rows[-1])
        report, rows = analyze([segment], self.work/"missing_dns")
        self.assertTrue(report["guard"]["passed"])
        self.assertFalse(report["dns_comparison"]["available"])
        self.assertEqual(rows, [])

    def test_different_reynolds_number_is_not_a_dns_comparison(self):
        cfg, rows = synthetic_data(retau=180)
        segment = write_segment(self.work, "different_retau", cfg, rows, 0, rows[-1])
        report, profiles = analyze([segment], self.dns_dir)
        self.assertTrue(report["production_readiness"]["passed"])
        self.assertFalse(report["dns_comparison"]["available"])
        self.assertFalse(report["dns_agreement"]["passed"])
        self.assertIn("outside the Lee", report["dns_comparison"]["error"])
        self.assertEqual(profiles, [])

    def test_cli_agreement_and_stale_profiles(self):
        segment = write_segment(self.work, "fixture", self.cfg, self.rows, 0, self.rows[-1])
        output = self.work/"audit.json"
        profiles = self.work/"profiles.csv"

        def run(dns_dir, *extra, dest=output):
            argv = ["turbulent_channel_dns.py", "--segment", *map(str, segment),
                    "--dns-dir", str(dns_dir), "--output", str(dest), *map(str, extra)]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
                return audit.main()

        self.assertEqual(run(self.dns_dir, "--profiles", profiles, "--require-production"), 0)
        self.assertEqual(run(self.dns_dir, "--require-agreement"), 1)
        rejected = json.loads(output.read_text())
        self.assertTrue(rejected["production_readiness"]["passed"])
        self.assertFalse(rejected["dns_agreement"]["passed"])
        old_csv = profiles.read_bytes()
        self.assertEqual(run(self.work/"absent", "--profiles", profiles), 1)
        self.assertIsNone(json.loads(output.read_text())["profile_table"])
        self.assertEqual(old_csv, profiles.read_bytes())
        self.assertEqual(run(self.work/"absent", "--require-production"), 0)

        before = segment[1].read_bytes()
        output_alias = self.work/"hardlink-to-samples.json"
        os.link(segment[1], output_alias)
        self.assertEqual(run(self.dns_dir, dest=output_alias), 1)
        self.assertEqual(segment[1].read_bytes(), before)
        before = output.read_bytes()
        self.assertEqual(run(self.dns_dir, "--profiles", output), 1)
        self.assertEqual(output.read_bytes(), before)

    def test_agreement_requires_both_numerical_normalizations_and_production(self):
        production = write_segment(self.work, "known_ready", self.cfg, self.rows, 0, self.rows[-1])
        short = write_segment(self.work, "short", self.cfg, self.rows[:17], 0, self.rows[16])
        # Supply controlled numerical outcomes to cover the conjunction
        # independently of the synthetic channel's physical resemblance to DNS.
        accepted_reference = {"reference_targets": {"U_plus": {"within_target": True}}}
        rejected_reference = {"reference_targets": {"U_plus": {"within_target": False}}}
        with mock.patch.object(audit, "comparisons",
                               return_value=(dict(drive=accepted_reference, measured=accepted_reference), [])):
            both_match, _ = analyze([production], self.dns_dir)
            self.assertTrue(both_match["dns_agreement"]["passed"])
            undersampled, _ = analyze([short], self.dns_dir)
            self.assertFalse(undersampled["dns_agreement"]["passed"])
        with mock.patch.object(audit, "comparisons",
                               return_value=(dict(drive=accepted_reference, measured=rejected_reference), [])):
            one_matches, _ = analyze([production], self.dns_dir)
            self.assertTrue(one_matches["production_readiness"]["passed"])
            self.assertFalse(one_matches["dns_agreement"]["passed"])

    def test_refinement_common_support(self):
        coarse = self.run_audit()
        cfg, rows = synthetic_data(n=36)
        segment = write_segment(self.work, "fine", cfg, rows, 0, rows[-1])
        fine = analyze([segment], self.dns_dir)
        refined = refinement(coarse, fine, self.dns_dir)
        self.assertEqual(refined["fine"]["grid"], [32, 36, 16])
        self.assertEqual(refined["coarse"]["grid"], [32, 24, 16])
        shear = refined["common_support_errors"]["drive"]["native_total_plus"]
        self.assertEqual(shear["fine"]["covered_width"], shear["coarse"]["covered_width"])
        self.assertLess(shear["support"]["y_over_delta"][-1], 1)
        with self.assertRaisesRegex(AuditError, "must refine"):
            refinement(fine, coarse, self.dns_dir)

    def test_cli_and_artifacts(self):
        segment = write_segment(self.work, "synthetic", self.cfg, self.rows, 0, self.rows[-1])
        output = self.work/"audit.json"
        profiles = self.work/"profiles.csv"
        args = ["turbulent_channel_dns.py", "--segment",
                *map(str, segment), "--dns-dir", str(self.dns_dir), "--output", str(output),
                "--profiles", str(profiles), "--require-production"]
        with mock.patch.object(sys, "argv", args):
            self.assertEqual(audit.main(), 0)
        self.assertTrue(json.loads(output.read_text())["production_readiness"]["passed"])
        self.assertIn("dns_value_plus", profiles.read_text().splitlines()[0])
        if self.artifacts:
            import shutil
            for artifact in (*segment, output, profiles):
                shutil.copy2(artifact, self.artifacts/artifact.name)


if __name__ == "__main__":
    if len(sys.argv) > 3:
        raise SystemExit(f"usage: {sys.argv[0]} [DNS_DIR [ARTIFACT_DIR]]")
    ChannelDNSTest.dns_dir = Path(sys.argv[1]) if len(sys.argv) >= 2 else None
    ChannelDNSTest.artifacts = Path(sys.argv[2]) if len(sys.argv) == 3 else None
    unittest.main(argv=[sys.argv[0]])
