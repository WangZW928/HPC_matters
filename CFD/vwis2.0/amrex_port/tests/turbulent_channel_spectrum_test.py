#!/usr/bin/env python3
"""Offline checks for MAC checkpoint geometry, modal energy and snapshot provenance."""

import contextlib
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import turbulent_channel_spectrum as spectrum
from turbulent_channel_dns import AuditError
from turbulent_channel_dns_test import synthetic_data, write_segment


def append_checksum(data):
    # Independent modular arithmetic for the test fixture's FNV-1a trailer.
    checksum = 14695981039346656037
    for byte in data:
        checksum = ((checksum ^ byte)*1099511628211) % (2**64)
    return data+struct.pack("<Q", checksum)


def checkpoint_bytes(velocity):
    _, padded_z, padded_y, padded_x = velocity.shape
    nx, ny, nz = padded_x-2, padded_y-2, padded_z-2
    header = struct.pack("<8sI", b"AVWCHAN1", 0x01020304)
    header += struct.pack("<3i", nx, ny, nz)
    header += struct.pack("<7d", 8*math.pi, 3*math.pi, 1.0, 182.088, 0.1, 0.0005, 1.0)
    budget_count = 3*nx*(ny+1)*nz
    header += struct.pack("<QiiIQiiiQQ", 42, 4, 2, 2, 12345678, 12, 12, 4,
                          velocity.size, budget_count)
    return append_checksum(header+velocity.astype("<f8").tobytes()+bytes(8*budget_count))


def face_velocity(nx, ny, nz):
    # Put different means and modal powers on every y layer, including
    # unequal levels at the two walls. Other components contain sentinels.
    velocity = np.full((3, nz+2, ny+2, nx+2), 47.0)
    phase_x = 2*math.pi*(np.arange(nx+2)-1)/nx
    phase_z = 4*math.pi*(np.arange(nz+2)-1)/nz
    for j in range(ny):
        layer = 5+0.25*j+(1+0.1*j)*np.cos(phase_x)+(0.4+0.03*j)*np.cos(phase_z[:, None])
        layer[:, 0] = layer[:, -2]
        layer[:, -1] = layer[:, 1]
        velocity[0, :, j+1, :] = layer
    return velocity


class SpectrumTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)

    def test_checkpoint_face_average_and_independent_wall_means(self):
        self.assertEqual(spectrum.CHECKPOINT_HEADER.size, 136)
        for nx, ny, nz in ((10, 26, 7), (9, 25, 8)):
            with self.subTest(shape=(nx, ny, nz)):
                data = checkpoint_bytes(face_velocity(nx, ny, nz))
                path = self.work/"checkpoint.chk"
                path.write_bytes(data)
                # Samples require NumPy alone, even if h5py is blocked.
                with mock.patch.dict(sys.modules, {"h5py": None}):
                    sample = spectrum.sample_checkpoint(path)
                self.assertEqual(sample["step"], 12)
                self.assertEqual(sample["run_id"], "12345678")
                self.assertEqual(sample["checkpoint"]["sha256"], hashlib.sha256(data).hexdigest())
                expected_checksum = f"{struct.unpack('<Q', data[-8:])[0]:016x}"
                self.assertEqual(sample["checkpoint"]["fnv1a64"], expected_checksum)
                faces = 1+np.tanh(np.linspace(-1, 1, ny+1))/np.tanh(1.0)
                yc = 0.5*(faces[:-1]+faces[1:])
                lower = int(np.argmin(np.abs(yc[:ny//2]*182.088-15)))
                self.assertGreater(lower, 0)
                expected_power = {"x": np.zeros(nx//2+1), "z": np.zeros(nz//2+1)}
                for layer, j in zip(sample["layers"], (lower, ny-1-lower)):
                    self.assertEqual(layer["j"], j)
                    self.assertAlmostEqual(layer["y"], yc[j], places=14)
                    vx = 0.5*((1+0.1*j)*math.cos(math.pi/nx))**2
                    vz = 0.5*(0.4+0.03*j)**2
                    mean = 5+0.25*j
                    self.assertAlmostEqual(layer["u"], mean, places=13)
                    self.assertAlmostEqual(layer["uu"], mean**2+vx+vz, places=12)
                    self.assertAlmostEqual(layer["variance"], vx+vz, places=13)
                    self.assertLess(max(layer["parseval_abs_error"].values()), 1e-13)
                    # Each directional DC retains the transverse wave.
                    expected_power["x"][[0, 1]] += 0.5*np.array([vz, vx])
                    expected_power["z"][[0, 2]] += 0.5*np.array([vx, vz])
                for axis, power in expected_power.items():
                    np.testing.assert_allclose(
                        sample["mode_variance"][axis], power, atol=2e-14, rtol=2e-14
                    )

    def test_odd_last_mode_and_even_nyquist_parseval(self):
        for nx, nz in ((8, 9), (9, 8)):
            mx, mz = nx//2, nz//2
            u = (2+2*np.cos(2*math.pi*mx*np.arange(nx)/nx)
                 +3*np.cos(2*math.pi*mz*np.arange(nz)[:, None]/nz))
            moments, powers = spectrum.plane_spectra(u)
            vx = 4.0 if nx % 2 == 0 else 2.0
            vz = 9.0 if nz % 2 == 0 else 4.5
            self.assertAlmostEqual(moments["variance"], vx+vz)
            self.assertAlmostEqual(powers["x"][0], vz)
            self.assertAlmostEqual(powers["x"][mx], vx)
            self.assertAlmostEqual(powers["z"][0], vx)
            self.assertAlmostEqual(powers["z"][mz], vz)
            self.assertLess(max(moments["parseval_abs_error"].values()), 1e-13)

    def test_checkpoint_tampering_and_read_consistency(self):
        velocity = face_velocity(10, 26, 7)
        data = checkpoint_bytes(velocity)
        path = self.work/"corrupt.chk"
        damaged = bytearray(data)
        damaged[136] ^= 1
        wrong_marker = data[:8]+bytes(4)+data[12:]
        for payload, reason in ((damaged, "FNV-1a"), (data[:-8], "byte count"),
                                (wrong_marker, "little-endian")):
            with self.subTest(reason=reason):
                path.write_bytes(payload)
                with self.assertRaisesRegex(AuditError, reason):
                    spectrum.sample_checkpoint(path)

        # A valid checksum is insufficient if the decoded fields disagree.
        _, centers = spectrum.wall_mesh(26, 1.0)
        j = spectrum.layer_indices(centers, 182.088)[0]
        velocity[0, 1, j+1, -1] += 0.125
        path.write_bytes(checkpoint_bytes(velocity))
        with self.assertRaisesRegex(AuditError, "periodic copies"):
            spectrum.sample_checkpoint(path)
        velocity[1, 0, 0, 0] = math.nan
        path.write_bytes(checkpoint_bytes(velocity))
        with self.assertRaisesRegex(AuditError, "nonfinite MAC checkpoint payload"):
            spectrum.sample_checkpoint(path)

    def trajectory(self, offsets=(0, 4, 8)):
        metadata, all_rows = synthetic_data(n=25)
        metadata.update(lx=8*math.pi, lz=3*math.pi)
        rows = all_rows[:9]
        report, samples = write_segment(self.work, "trajectory", metadata, rows, 0, rows[-1])
        setup, accepted, _ = spectrum.read_segments([(report, samples)])
        config, geometry = spectrum.spectrum_setup(setup)
        snapshots = []
        for index, offset in enumerate(offsets):
            row = rows[offset]
            step = row["step"]
            layers = []
            for location in geometry:
                j = location["j"]
                u, uu = (row["center"][key][j] for key in ("u", "uu"))
                layers.append(dict(location, u=u, uu=uu, variance=uu-u*u))
            mode_sum = 0.5*sum(layer["variance"] for layer in layers)
            fraction = (0.1, 0.6, 0.9)[index]
            powers = {}
            for direction in ("x", "z"):
                vector = np.zeros(config[f"n{direction}"]//2+1)
                vector[0] = (1-fraction)*mode_sum
                vector[1 if direction == "x" else 2] = fraction*mode_sum
                powers[direction] = vector.tolist()
            nv, nb = spectrum.checkpoint_payload_counts(config["nx"], config["ny"], config["nz"], True)
            document = {
                "schema": spectrum.SAMPLE_SCHEMA, "configuration": config, "run_id": setup["run_id"],
                "step": step, "time": row["time"], "sample_step": step,
                "sample_index": row["sample_index"], "target_y_plus": 15,
                "checkpoint": {
                    "path": str(self.work/"released.chk"), "bytes": 136+8*(nv+nb+1),
                    "sha256": hashlib.sha256(str(step).encode()).hexdigest(), "fnv1a64": "0"*16,
                },
                "layers": layers, "mode_variance": powers,
            }
            path = self.work/f"snapshot-{step}.json"
            path.write_text(json.dumps(document, allow_nan=False))
            snapshots.append(path)
        return report, samples, snapshots, setup, accepted, config, geometry

    def test_compare_cli_uses_endpoint_weights_without_archived_checkpoints(self):
        report, samples, snapshots, _, _, config, _ = self.trajectory()
        output = self.work/"comparison.json"
        reference = {axis: (np.arange(30)*(2*math.pi/config[f"l{axis}"]), np.full(30, 0.01))
                     for axis in ("x", "z")}
        arguments = ["turbulent_channel_spectrum.py", "compare", "--report", str(report),
                     "--samples", str(samples), "--dns-dir", str(self.work), "--output", str(output)]
        for path in snapshots:
            arguments += ["--snapshot", str(path)]
        with mock.patch.object(sys, "argv", arguments), \
             mock.patch.object(spectrum, "read_dns_spectra", return_value=(reference, {})):
            self.assertEqual(spectrum.main(), 0)

        result = json.loads(output.read_text())
        first, middle, final = [json.loads(path.read_text()) for path in snapshots]
        self.assertEqual(result["sampling"]["stride_steps"], 4)
        self.assertEqual(result["sampling"]["start_step"], first["step"])
        self.assertEqual(result["sampling"]["end_step"], final["step"])
        self.assertEqual(result["sampling"]["snapshot_count"], 3)
        power = result["spectra"]["x"]["common_modes"]["les_variance_plus"][0]
        expected = (0.5*first["mode_variance"]["x"][1]+middle["mode_variance"]["x"][1]
                    +0.5*final["mode_variance"]["x"][1])/2
        self.assertAlmostEqual(power, expected)
        self.assertFalse((self.work/"released.chk").exists())

        # Destination aliases are rejected before reading the trajectory.
        alias = self.work/"same-inode.json"
        os.link(snapshots[0], alias)
        before = snapshots[0].read_bytes()
        arguments[arguments.index("--output")+1] = str(alias)
        with mock.patch.object(sys, "argv", arguments), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(spectrum.main(), 1)
        self.assertEqual(snapshots[0].read_bytes(), before)

        malformed = self.work/"malformed.jsonl"
        malformed.write_text("[]\n")
        rejected = self.work/"rejected.json"
        arguments[arguments.index("--samples")+1] = str(malformed)
        arguments[arguments.index("--output")+1] = str(rejected)
        with mock.patch.object(sys, "argv", arguments):
            with contextlib.redirect_stderr(io.StringIO()) as error:
                self.assertEqual(spectrum.main(), 1)
        self.assertIn("Channel spectrum rejected input", error.getvalue())
        self.assertFalse(rejected.exists())

    def test_snapshot_clocks_geometry_and_integrity_are_checked(self):
        _, _, paths, setup, accepted, config, geometry = self.trajectory()
        for order, reason in ((paths[1:], "sampling anchor"), (paths[:-1], "final trajectory"),
                              ([paths[0], paths[1], paths[1], paths[2]], "duplicate"),
                              ([paths[0], paths[2], paths[1]], "out-of-order")):
            with self.subTest(order=order):
                with self.assertRaisesRegex(AuditError, reason):
                    spectrum.average_snapshots(order, setup, accepted, config, geometry)
        _, _, irregular, *_ = self.trajectory(offsets=(0, 3, 8))
        with self.assertRaisesRegex(AuditError, "equally spaced"):
            spectrum.average_snapshots(irregular, setup, accepted, config, geometry)

        middle = json.loads(paths[1].read_text())
        first = json.loads(paths[0].read_text())
        for tree, value, reason in (
            (("time",), middle["time"]+0.0001, "clock"),
            (("sample_index",), middle["sample_index"]+1, "clock"),
            (("run_id",), "different run", "configuration or run ID"),
            (("configuration", "nx"), config["nx"]+1, "configuration or run ID"),
            (("layers", 0, "y_plus"), 13.0, "geometry"),
            (("layers", 1, "u"), 999.0, "u/uu disagree"),
            (("layers", 0, "uu"), 999.0, "u/uu disagree"),
            (("checkpoint", "sha256"), first["checkpoint"]["sha256"], "repeated.*SHA"),
            (("mode_variance", "x", 0), 999.0, "Parseval"),
        ):
            with self.subTest(tree=tree):
                altered = copy.deepcopy(middle)
                parent = altered
                for key in tree[:-1]:
                    parent = parent[key]
                parent[tree[-1]] = value
                path = self.work/"altered-snapshot.json"
                path.write_text(json.dumps(altered))
                with self.assertRaisesRegex(AuditError, reason):
                    spectrum.average_snapshots(
                        [paths[0], path, paths[2]], setup, accepted, config, geometry
                    )

    def test_common_modes_bands_and_cutoff_accounting(self):
        # The lengths below distinguish an even Nyquist from the highest
        # positive mode of an odd grid.
        ref = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        k = 2*math.pi*np.arange(len(ref))
        for n, power in ((6, [0.1, 0.2, 0.3, 0.4]), (5, [0.1, 0.2, 0.3])):
            result = spectrum.compare_direction(np.asarray(power), ref, k, n, 1.0, 400.0)
            self.assertEqual(result["common_modes"]["mode"], [1, 2])
            self.assertAlmostEqual(result["normalized_l1_error"], 0.8/1.3)
            self.assertEqual(result["dc_variance_plus"], {"les":0.1, "dns":0.5})
            if n == 6:
                self.assertEqual(result["at_les_nyquist"]["les_variance_plus"], 0.4)
                self.assertEqual(result["at_les_nyquist"]["dns_variance_plus"], 0.8)
                self.assertAlmostEqual(result["dns_high_frequency_tail_variance_plus"], 1.9)
            else:
                self.assertIsNone(result["at_les_nyquist"])
                self.assertAlmostEqual(result["dns_high_frequency_tail_variance_plus"], 2.7)
        ref = np.ones(9)
        bands = spectrum.compare_direction(np.ones(8), ref, np.arange(9), 14, 1.0, 400.0)["bands"]
        self.assertEqual([value["mode_count"] for value in bands.values()], [2, 3, 1])

    def test_reference_dependency_and_pins_are_local_to_compare(self):
        with mock.patch.dict(sys.modules, {"h5py": None}):
            with self.assertRaisesRegex(ValueError, "spectrum comparison needs h5py"):
                spectrum.read_dns_spectra(self.work, {}, [])
        path = self.work/spectrum.DNS_SPECTRA_FILE
        path.write_bytes(b"corrupt local DNS fixture")
        with mock.patch.dict(sys.modules, {"h5py": object()}):
            with self.assertRaisesRegex(AuditError, "DNS spectra SHA256 mismatch"):
                spectrum.read_dns_spectra(self.work, {}, [])


if __name__ == "__main__":
    unittest.main()
