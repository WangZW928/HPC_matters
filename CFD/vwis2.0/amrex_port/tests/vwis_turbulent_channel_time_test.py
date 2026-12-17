#!/usr/bin/env python3
"""Offline contracts for the native turbulent-channel time-refinement audit."""

from contextlib import redirect_stdout
import io
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from vwis_turbulent_channel_audit import MAC_TRANSFER_ERRORS, check_mac_restart_source, mac_source_identity
from vwis_turbulent_channel_time import (
    FAB_DESCRIPTOR, NODAL, align_pressure, channel_refinement_orders, endpoint_fields, main,
    order_from_differences, physical_rms, read_fab, refinement_orders,
)


def fixture_fab(directory, name, mesh, field, descriptor=FAB_DESCRIPTOR):
    nodal = NODAL[name]
    nx, ny, nz = (n+added for n, added in zip(mesh, nodal))
    components = 3 if name == "Ucat" else 1
    box = f"((0,0,0) ({nx-1},{ny-1},{nz-1}) ({','.join(map(str,nodal))}))"
    data_name = f"{name}_D_00000"
    (directory/f"{name}_H").write_text(f"1\n1\n{components}\n0\n(1 0\n{box}\n)\n1\nFabOnDisk: {data_name} 0\n")
    path = directory/data_name
    path.write_bytes(f"FAB {descriptor}{box} {components}\n".encode() + np.asarray(field, dtype="<f8").tobytes())
    return path


class MacSourceTest(unittest.TestCase):
    def setUp(self):
        self.source = {
            "run_id": "8721905820549049840",
            "step": 120000,
            "time": 60,
            "dt": .0005,
            "mac_max_divergence": 5.99904446871619e-14,
            "mac_bulk_velocity": 15.270883163907598,
            "mac_kinetic_energy": 124.02397036264296,
            "plane_moment_max_scaled_error": 1.0280529518179574e-15,
            "wall_shear_max_scaled_error": 1.7319720668875807e-14,
        }

    def test_independent_imports_preserve_distinct_valid_diagnostics(self):
        another = {**self.source, "plane_moment_max_scaled_error": 1.0753095617239117e-15,
                   "wall_shear_max_scaled_error": 1.75e-14}
        self.assertEqual(mac_source_identity(self.source), mac_source_identity(another))
        self.assertNotEqual(self.source, another)
        self.assertEqual(another["plane_moment_max_scaled_error"], 1.0753095617239117e-15)
        self.assertEqual(another["wall_shear_max_scaled_error"], 1.75e-14)

    def test_diagnostics_must_be_finite_nonnegative_and_small(self):
        for key in MAC_TRANSFER_ERRORS:
            for value in (None, False, math.nan, math.inf, -math.inf, -1e-20, 5.000001e-12):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(RuntimeError, key):
                    mac_source_identity({**self.source, key: value})

    def test_source_fields_and_physical_identity_are_strict(self):
        identity = mac_source_identity(self.source)
        for key in ("mac_bulk_velocity", "mac_kinetic_energy", "mac_max_divergence"):
            changed = {**self.source, key: math.nextafter(self.source[key], math.inf)}
            with self.subTest(key=key):
                self.assertNotEqual(identity, mac_source_identity(changed))
        self.assertNotEqual(identity, mac_source_identity({**self.source, "run_id": "different-run"}))
        self.assertNotEqual(identity, mac_source_identity({**self.source, "dt": .00025, "time": 30}))
        for source in ({**self.source, "unknown": 0}, {key: value for key, value in self.source.items() if key != "dt"}):
            with self.assertRaisesRegex(RuntimeError, "metadata fields"):
                mac_source_identity(source)

    def test_restart_keeps_diagnostics_exact(self):
        check_mac_restart_source(self.source, dict(self.source))
        changed = {**self.source, "plane_moment_max_scaled_error": 1.0753095617239117e-15}
        with self.assertRaisesRegex(RuntimeError, "changed its saved MAC provenance"):
            check_mac_restart_source(self.source, changed)


class TurbulentTimeTest(unittest.TestCase):
    def test_read_orders_components_and_coords(self):
        mesh = (4, 3, 2)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            expected = np.arange(72).reshape((3, 2, 3, 4))
            path = fixture_fab(directory, "Ucat", mesh, expected)
            np.testing.assert_array_equal(read_fab(directory, "Ucat", mesh), expected)
            saved = path.read_bytes()
            path.write_bytes(saved[:-1])
            with self.assertRaisesRegex(RuntimeError, "payload length"):
                read_fab(directory, "Ucat", mesh)
            path.write_bytes(saved.replace(b"8 7 6 5 4 3 2 1", b"1 2 3 4 5 6 7 8", 1))
            with self.assertRaisesRegex(RuntimeError, "descriptor"):
                read_fab(directory, "Ucat", mesh)
            path.write_bytes(saved)
            with self.assertRaisesRegex(RuntimeError, "cell shape"):
                read_fab(directory, "Ucat", mesh[:2])
            header = directory/"Ucat_H"
            header.write_text(header.read_text().replace("(1 0", "(2 0"))
            with self.assertRaisesRegex(RuntimeError, "single-box"):
                read_fab(directory, "Ucat", mesh)

    def test_unique_flux_wall_continuity_and_reconstruction(self):
        mesh = (3, 2, 4)
        widths = np.array([.75, 1.25])
        fx = np.broadcast_to(2*widths[None, :, None], (4, 2, 4)).copy()
        fy = np.zeros((4, 3, 3))
        fz = np.broadcast_to(-3*widths[None, :, None], (5, 2, 3)).copy()
        u = np.empty((3, 4, 2, 3))
        u[0], u[1], u[2] = 2, 0, -3
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for name, array in zip(("Ucat", "Fx", "Fy", "Fz"), (u, fx, fy, fz)):
                fixture_fab(directory, name, mesh, array)
            data, divergence = endpoint_fields(directory, mesh, 3, 4, widths, 1e-9)
            self.assertEqual(divergence, 0)
            np.testing.assert_array_equal(data["Ucat"], u)
            self.assertEqual(data["F"].size, 24+36+24)
            fx[0, 0, -1] += 1
            fixture_fab(directory, "Fx", mesh, fx)
            with self.assertRaisesRegex(RuntimeError, "periodic duplicate"):
                endpoint_fields(directory, mesh, 3, 4, widths, 1e-9)

    def test_volume_weighted_pressure_alignment_and_norm(self):
        widths = np.array([1., 3.])
        lower = np.array([1., 3.]).reshape((1, 1, 2, 1))
        upper = np.array([4., 8.]).reshape((1, 1, 2, 1))
        aligned = align_pressure(lower+100, upper-50, widths, 1., .5, 1.5)
        np.testing.assert_array_equal(aligned.ravel(), [-2.25, .75])
        self.assertAlmostEqual(physical_rms(aligned, widths), math.sqrt(1.6875))
        np.testing.assert_array_equal(align_pressure(upper+100, None, widths, 1., 1., 1.).ravel(), [-3., 1.])
        with self.assertRaisesRegex(RuntimeError, "bracket"):
            align_pressure(lower, upper, widths, 2., .5, 1.5)

    def test_three_rms_jumps_and_two_orders(self):
        steps = (8, 16, 32, 64)
        widths = np.array([.5, 1.5])
        samples = [{"Ucat": np.full((3, 2, 2, 2), 1+n**-2),
                    "P": np.full((1, 2, 2, 2), 1+n**-1),
                    "F": np.ones(12)} for n in steps]
        order = refinement_orders(samples, steps, widths)
        self.assertEqual(len(order["Ucat"]["successive_differences_rms"]), 3)
        self.assertEqual([t["observed_order"] for t in order["Ucat"]["triples"]], [2., 2.])
        self.assertEqual([t["observed_order"] for t in order["P"]["triples"]], [1., 1.])
        self.assertTrue(all(t["observed_order"] is None and not t["second_order"] for t in order["F"]["triples"]))


class NearWallTimeTest(unittest.TestCase):
    def fixture(self, retau=200):
        steps = (8, 16, 32, 64)
        faces = np.array([0, .125, .375, 1., 1.5, 2.])
        widths = np.diff(faces)
        centers = .5*(faces[:-1]+faces[1:])
        nu = 1/retau
        pressure_profile = np.arange(5, dtype=float)
        pressure_profile -= np.average(pressure_profile, weights=widths)
        pattern = np.array([[1., -1.], [-1., 1.]])
        velocity_pattern = pattern[:, None, :]*np.arange(1, 6)[None, :, None]
        samples, runs = [], []
        for count in steps:
            velocity = np.zeros((3, 2, 5, 2))
            velocity[0] = 1 + velocity_pattern/count**2
            pressure = np.broadcast_to(pressure_profile[None, None, :, None]*(1 + count**-2), (1, 2, 5, 2)).copy()
            samples.append({"Ucat": velocity, "P": pressure, "F": np.full(3, 1 + count**-2)})
            runs.append({"shape": [2, 5, 2], "y_faces": faces.tolist(), "y_centers": centers.tolist(),
                         "retau": retau, "viscosity": nu, "wall_shear_lower": float(2*nu/widths[0]),
                         "wall_shear_upper": float(-2*nu/widths[-1])})
        return samples, steps, widths, runs

    def test_whole_slabs_global_pressure_gauge_and_pointwise_wall_shear(self):
        samples, steps, widths, runs = self.fixture()
        global_orders, near = channel_refinement_orders(samples, steps, widths, runs)
        self.assertEqual(global_orders, refinement_orders(samples, steps, widths))
        self.assertEqual(near["selected_cell_indices"], [0, 1, 4])
        self.assertEqual(near["selected_wall_normal_width"], .875)
        self.assertTrue(near["all_orders_second_order"])
        selected = near["selected_cell_indices"]
        delta = samples[0]["P"]-samples[1]["P"]
        expected_p = physical_rms(delta[:, :, selected, :], widths[selected])
        self.assertAlmostEqual(near["fields"]["P"]["successive_differences_rms"][0], expected_p)
        np.testing.assert_allclose([entry["lower"] for entry in near["wall_shear_means"]], runs[0]["wall_shear_lower"])
        np.testing.assert_allclose([entry["upper"] for entry in near["wall_shear_means"]], runs[0]["wall_shear_upper"])
        # The plane means stay fixed while equal-area pointwise differences are nonzero.
        factors = 2*runs[0]["viscosity"]/widths[[0, -1]]
        expected_shear = (steps[0]**-2-steps[1]**-2)*math.hypot(factors[0], 5*factors[1])/math.sqrt(2)
        self.assertAlmostEqual(near["fields"]["wall_shear"]["successive_differences_rms"][0], expected_shear)
        for field in near["fields"].values():
            for triple in field["triples"]:
                self.assertAlmostEqual(triple["observed_order"], 2)

    def test_empty_cell_support_still_measures_wall_shear(self):
        _, near = channel_refinement_orders(*self.fixture(retau=1000))
        self.assertEqual(near["selected_cell_indices"], [])
        self.assertEqual(near["selected_wall_normal_width"], 0)
        self.assertEqual(near["fields"]["Ucat"]["status"], "unavailable")
        self.assertEqual(near["fields"]["P"]["status"], "unavailable")
        self.assertEqual(near["fields"]["wall_shear"]["status"], "available")
        self.assertFalse(near["all_orders_second_order"])

    def test_reject_invalid_geometry_wall_means_and_derived_values(self):
        for changes, message in (
            ({"y_centers": [0, .25, .6875, 1.25, 1.75]}, "wall-normal geometry"),
            ({"y_centers": [.0625, .26, .6875, 1.25, 1.75]}, "cell midpoints"),
            ({"y_faces": [0, .125, float("nan"), 1., 1.5, 2.]}, "near-wall mesh"),
            ({"retau": 0}, "near-wall mesh"),
            ({"viscosity": .01}, "Re_tau and viscosity disagree"),
            ({"wall_shear_lower": float("nan")}, "lower wall shear"),
            ({"wall_shear_upper": -.5}, "upper wall shear"),
        ):
            samples, steps, widths, runs = self.fixture()
            runs[0].update(changes)
            with self.subTest(changes=changes), self.assertRaisesRegex(RuntimeError, message):
                channel_refinement_orders(samples, steps, widths, runs)
        samples, steps, widths, runs = self.fixture()
        samples[1]["P"][0, 0, 0, 0] = np.inf
        with self.assertRaisesRegex(RuntimeError, "nonfinite refinement signal"):
            channel_refinement_orders(samples, steps, widths, runs)

    def test_unresolved_and_nonconverging_near_wall_orders(self):
        samples, steps, widths, runs = self.fixture()
        for i, fields in enumerate(samples):
            fields["P"] = samples[0]["P"]*(1 + i**2)
            fields["Ucat"][0, :, 0, :] = samples[0]["Ucat"][0, :, 0, :]
            fields["Ucat"][0, :, -1, :] = samples[0]["Ucat"][0, :, -1, :]
        _, near = channel_refinement_orders(samples, steps, widths, runs)
        self.assertFalse(near["all_orders_second_order"])
        self.assertLess(near["fields"]["P"]["triples"][0]["observed_order"], 0)
        self.assertIsNone(near["fields"]["wall_shear"]["triples"][0]["observed_order"])
        self.assertFalse(near["fields"]["wall_shear"]["triples"][0]["second_order"])

    def test_extreme_ratios_are_unresolved(self):
        for jumps in ((1e308, 1e-308), (1e-308, 1e308)):
            values = order_from_differences(jumps, 0., (8, 16, 32), "synthetic")
            self.assertIsNone(values["triples"][0]["ratio"])
            self.assertIsNone(values["triples"][0]["observed_order"])
            self.assertFalse(values["triples"][0]["second_order"])

    def test_near_wall_cli_gate_is_independent_of_full_domain_gate(self):
        samples, steps, widths, runs = self.fixture(retau=1000)
        source = {"run_id": "1", "step": 2, "time": .002, "dt": .001, "mac_max_divergence": 0.,
                  "mac_bulk_velocity": 1., "mac_kinetic_energy": .5,
                  "plane_moment_max_scaled_error": 0., "wall_shear_max_scaled_error": 0.}

        def level(_args, _work, _seed, _method, count):
            index = steps.index(count)
            metadata = {**runs[index], "lx": 1., "lz": 1., "stretch": 1., "streamwise_acceleration": 1.,
                        "les": {"model": "smagorinsky"}, "mac_source": source}
            return samples[index], widths, metadata

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            seed, executable = directory/"seed", directory/"exe"
            seed.touch()
            executable.touch()
            argv = ["audit", "--initial-checkpoint", str(seed), "--exe", str(executable), "--work", str(directory)]
            gates = ("--require-second-order", "--require-near-wall-second-order")
            for options, status in (((), 0), (gates[:1], 0), (gates[1:], 1), (gates, 1)):
                with self.subTest(options=options), patch("sys.argv", argv+list(options)), \
                        patch("vwis_turbulent_channel_time.run_level", side_effect=level), redirect_stdout(io.StringIO()):
                    self.assertEqual(main(), status)


if __name__ == "__main__":
    unittest.main()
