"""Regression tests for pairing compact physical snapshots by accepted advance."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import native_time as nt
from native_time_snapshots import audit_snapshots, compare_trajectory, scalar_differences


def fixture(scheme="vwis_bdf2"):
    volume = np.ones((2, 2, 2))
    velocity = np.zeros((*volume.shape, 3))
    velocity[..., 2] = 1.0
    centers = np.moveaxis(np.indices(volume.shape), 0, -1)
    section_areas = np.ones((2, 2, 2))
    flux = (np.zeros((2, 2, 3)), np.zeros((2, 3, 2)), np.full((3, 2, 2), 1.25))
    dt = 0.125
    sampled = [0, 1, 4, 5]
    steps = 5
    trace, rows, snapshots = [], [], []

    def native_state(step):
        p = np.empty_like(volume)
        p[0] = float(step)
        p[1] = 0.5 * step
        return velocity, p, flux, 0.0

    for step in range(steps + 1):
        row = {"step": step, "velocity_time": step * dt, "pressure_time": None, "wall_trace_linf": 0.0}
        if step:
            active, coefficient, pressure_time = nt.timing(scheme, step, dt)
            row.update(time_scheme=active, time_coefficient=coefficient, pressure_time=pressure_time,
                       kinetic_energy=4.0, max_speed=1.0, section_flux=[5.0, 5.0, 5.0],
                       pressure_drop=0.5 * step, cfl_dt=0.02, min_spacing=0.001)
            trace.append({"advance": step, "ti": step - 1, "time_scheme": active, "coefficient": coefficient,
                          "velocity_time": step * dt, "pressure_time": pressure_time, "cfl_dt": 0.02})
        rows.append(row)
        if step in sampled:
            _, p, _, _ = native_state(step)
            if step:
                p += 20.0  # The same drop in a different pressure gauge.
            snapshot = {**row, "velocity": np.moveaxis(velocity, -1, 0).ravel().tolist(),
                        "pressure": p.ravel().tolist()}
            snapshot.update({f"flux_{d}": f.ravel().tolist() for d, f in zip("ijk", flux)})
            snapshots.append(snapshot)
    config = {"advances": steps, "time_scheme": scheme, "dt": dt, "series": trace}
    data = flux, velocity, volume, centers, 0, section_areas
    report = {"series": rows, "snapshots": snapshots}
    return config, data, report, sampled, native_state


class NativeTimeSnapshotsTest(unittest.TestCase):
    def test_compact_audit_requires_full_replay_for_an_les_archive(self):
        with patch("native_time_snapshots.nt.sha256", return_value="hash"), \
                patch("native_time_snapshots.nt.load_archive", return_value=({"les": {"model": "dynamic"}}, None)):
            with self.assertRaisesRegex(RuntimeError, "native_time.py audit with complete fields"):
                audit_snapshots(SimpleNamespace(work=Path("with-les")))

    def test_initial_and_snapshot_les_payloads_cannot_pass_compact_comparison(self):
        for collection, index in (("series", 0), ("snapshots", 0), ("snapshots", 1)):
            with self.subTest(collection=collection, index=index):
                config, data, report, sampled, _ = fixture()
                report[collection][index]["les"] = {"model": "dynamic"}
                with self.assertRaisesRegex(RuntimeError, "unexpected LES data"):
                    compare_trajectory(Path("native"), config, data, report, sampled)

    def test_sparse_snapshots_include_startup_and_preserve_clocks(self):
        for scheme in nt.SCHEMES:
            with self.subTest(scheme=scheme):
                config, data, report, sampled, native_state = fixture(scheme)
                directory = Path("native")
                with patch("native_time_snapshots.nt.archived_state", side_effect=lambda *a: native_state(a[-1])) as read:
                    pairs, scalar_maxima, problems = compare_trajectory(directory, config, data, report, sampled)
                self.assertEqual(problems, [])
                self.assertEqual([call.args[-1] for call in read.call_args_list], [1, 2, 3, 4, 5])
                self.assertTrue(all(result["value"] == 0 for result in scalar_maxima.values()))
                self.assertEqual([pair["native_ti"] for pair in pairs], [0, 3, 4])
                self.assertEqual(pairs[0]["time_scheme"], "vwis_cn")
                self.assertEqual(pairs[0]["amrex_pressure_time"], 0.0625)
                self.assertEqual(pairs[1]["native_pressure_time"], 0.5 if scheme == "vwis_bdf2" else 0.4375)
                self.assertTrue(all(pair["difference"]["pressure_relative_l2_after_gauge"] == 0 for pair in pairs))

    def test_scalar_peak_can_fall_between_snapshots(self):
        config, data, report, sampled, native_state = fixture()
        report["series"][2]["pressure_drop"] += 5e-7
        with patch("native_time_snapshots.nt.archived_state", side_effect=lambda *a: native_state(a[-1])):
            pairs, maxima, problems = compare_trajectory(Path("native"), config, data, report, sampled)
        self.assertEqual(problems, [])
        self.assertNotIn(2, [pair["advance"] for pair in pairs])
        peak = maxima["pressure_drop_relative_error"]
        self.assertEqual(peak["advance"], 2)
        self.assertAlmostEqual(peak["value"], 5e-7)

    def test_unsampled_section_flow_still_has_to_pass_its_gate(self):
        config, data, report, sampled, native_state = fixture()
        report["series"][2]["section_flux"][1] += 7.5e-9
        with patch("native_time_snapshots.nt.archived_state", side_effect=lambda *a: native_state(a[-1])):
            _, maxima, problems = compare_trajectory(Path("native"), config, data, report, sampled)
        peak = maxima["section_flux_relative_linf"]
        self.assertEqual((peak["advance"], peak["section_k"], peak["normalizer"]), (2, 1, 5))
        self.assertAlmostEqual(peak["value"], 1.5e-9)
        self.assertEqual(len(problems), 1)
        self.assertIn("advance 2: scalar section_flux_relative_linf", problems[0])

    def test_cfl_and_spacing_are_checked_between_snapshots(self):
        config, data, report, sampled, native_state = fixture()
        report["series"][2]["cfl_dt"] += 4e-11
        report["series"][3]["min_spacing"] = 0.0011
        with patch("native_time_snapshots.nt.archived_state", side_effect=lambda *a: native_state(a[-1])):
            pairs, maxima, problems = compare_trajectory(Path("native"), config, data, report, sampled)
        self.assertNotIn(2, [pair["advance"] for pair in pairs])
        peak = maxima["cfl_dt_relative_error"]
        self.assertEqual(peak["advance"], 2)
        self.assertAlmostEqual(peak["value"], 2e-9, places=15)
        self.assertEqual(len(problems), 2)
        self.assertIn("advance 2: relative CFL time step difference", problems[0])
        self.assertIn("advance 3: AMReX min_spacing changed on the fixed grid", problems[1])

    def test_scalars_use_actual_volume_and_end_face_areas(self):
        volume = np.array([[[1., 2.]], [[3., 4.]]])
        velocity = np.zeros((*volume.shape, 3))
        velocity[..., 2] = [[[2., 3.]], [[4., 5.]]]
        pressure = np.array([[[1., 5.]], [[2., 4.]]])
        areas = np.array([[[1., 3.]], [[3., 1.]]])
        flux = (None, None, np.array([[[2., 3.]], [[1., 4.]], [[1., 4.]]]))
        row = {"step": 7, "kinetic_energy": 85.0, "max_speed": 5.0,
               "section_flux": [5.0, 5.0, 5.0], "pressure_drop": 1.5}
        errors = scalar_differences((velocity, pressure, flux, 0.0), row, volume, areas)
        self.assertTrue(all(error["value"] == 0 for error in errors.values()))

    def test_missing_and_duplicate_snapshots_fail(self):
        for replacement in (lambda s: s[:-1], lambda s: [*s, s[-1]]):
            config, data, report, sampled, _ = fixture()
            report["snapshots"] = replacement(report["snapshots"])
            with self.assertRaisesRegex(RuntimeError, "snapshot coverage differs"):
                compare_trajectory(Path("native"), config, data, report, sampled)

    def test_wrong_pressure_layer_is_rejected_before_reading_native_fields(self):
        config, data, report, sampled, _ = fixture()
        report["series"][1]["pressure_time"] = report["snapshots"][1]["pressure_time"] = 0.125
        with self.assertRaisesRegex(RuntimeError, "accepted times or time scheme differ"):
            compare_trajectory(Path("native"), config, data, report, sampled)

    def test_sampled_velocity_uses_existing_full_field_gate(self):
        config, data, report, sampled, native_state = fixture()
        report["snapshots"][2]["velocity"][0] += 1e-5
        with patch("native_time_snapshots.nt.archived_state", side_effect=lambda *a: native_state(a[-1])):
            pairs, _, problems = compare_trajectory(Path("native"), config, data, report, sampled)
        self.assertGreater(pairs[1]["difference"]["velocity_relative_l2"], nt.FIELD_LIMITS["velocity_relative_l2"])
        self.assertEqual(len(problems), 1)
        self.assertIn("snapshot 4: velocity_relative_l2", problems[0])


if __name__ == "__main__":
    unittest.main()
