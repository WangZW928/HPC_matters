"""Exercise LES replay with small synthetic PETSc vectors and a full candidate report."""

from argparse import Namespace
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import native_les_fields as les_fields
from audit import PHYSICAL
from native_stage import read_stage, stage_path
from native_time import compare_series, refine, timing, validate_candidate
from native_time_test import paired_candidate_fixture
from taylor_green import write_native
from full_native_long import SEED_FILES


class NativeLESTest(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory(prefix="avwis-les-test-")
        self.addCleanup(scratch.cleanup)
        self.work = Path(scratch.name)
        self.directory = self.work / "native"
        self.directory.mkdir()
        self.config, self.data, self.state, self.read_time_stage, self.report = paired_candidate_fixture()
        self.volume = self.data[2]
        self.padded = tuple(n + 2 for n in self.volume.shape)
        self.model = {"model": "dynamic", "cs2": 0.01, "filter": "full", "average": "i",
                      "max_cs2": 0.5, "epsilon": 0.25}
        self.report["les"] = self.model.copy()
        self.config["les"] = {**self.model, "seed": "channel_streamfunction"}
        write_native(self.directory / les_fields.CS_RESTART, np.full(self.padded, 0.004))
        self.write_stage("les-cs-restart", 0, np.full(self.padded, 0.004))
        self.write_stage("les-inverse-jacobian", 0, np.ones(self.padded))
        for d, axis in enumerate("ijk"):
            self.write_stage(f"les-center-area-{axis}", 0, np.broadcast_to(np.eye(3)[d], (*self.padded, 3)))
            self.write_stage(f"les-face-inverse-jacobian-{axis}", 0, np.ones(self.padded))
        for ti, row in enumerate(self.report["series"]):
            self.write_model_step(ti, row)
        self.baseline = deepcopy(self.report)

    def write_stage(self, field, ti, values):
        write_native(stage_path(self.directory, field, ti), values)

    def cell_stage(self, field, ti, values):
        padded = np.zeros((*self.padded, *values.shape[3:]))
        padded[PHYSICAL] = values
        self.write_stage(field, ti, padded)
        return padded

    def write_model_step(self, ti, row):
        i = np.indices(self.volume.shape)[2]
        factor = ti + 1
        lm = (0.2 + 0.1 * i) * factor
        mm = np.ones_like(self.volume) * 2.0
        cs2 = np.full_like(self.volume, 0.5 * 0.25 * factor / 2.25)
        strain_components = np.arange(1.0, 7.0) * factor
        magnitude = np.sqrt(2.0 * np.dot(strain_components**2, [1, 2, 2, 1, 2, 1]))
        strain = np.full_like(self.volume, magnitude)
        nu_t = cs2 * strain
        stress = 2.0 * nu_t[..., None] * strain_components
        persisted = self.cell_stage("les-cs2", ti, cs2)
        write_native(self.directory / f"cs{ti:06d}_0.dat", persisted)
        for label, data in (("eddy-viscosity", nu_t), ("strain", strain), ("lm", lm), ("mm", mm),
                            ("stress-first", stress[..., :3]), ("stress-last", stress[..., 3:])):
            self.cell_stage(f"les-{label}", ti, data)
        velocity = np.array([1.0, 2.0, 3.0])
        self.write_stage("velocity-local-old", ti, np.broadcast_to(velocity, (*self.padded, 3)))

        # I has the same physical seam at both ends, with a deliberately
        # different padded low slot in the saved PETSc arrays.
        scale = 0.01 * factor
        vector = np.arange(1.0, 10.0).reshape(3, 3)
        packed_rate = np.zeros((*self.padded, 3))
        diagnostics = {
            "time": ti * self.config["dt"],
            "cs2": cs2.ravel().tolist(), "eddy_viscosity": nu_t.ravel().tolist(),
            "strain_magnitude": strain.ravel().tolist(), "lm": lm.ravel().tolist(), "mm": mm.ravel().tolist(),
            "stress": np.moveaxis(stress, -1, 0).ravel().tolist(),
            "cs2_min": float(cs2.min()), "cs2_max": float(cs2.max()),
            "eddy_viscosity_min": float(nu_t.min()), "eddy_viscosity_max": float(nu_t.max()),
            "modeled_dissipation": float(np.sum(nu_t * strain**2)),
            "discrete_work": float(8.0 * scale * np.dot(velocity, vector[1] + vector[2])),
            "boundary_work": float(8.0 * scale * np.dot(velocity, vector[1] + vector[2])),
            "interior_work": 0.0, "outlet_work": float(8.0 * scale * np.dot(velocity, vector[2])),
            "work_residual": 0.0,
        }
        for d, axis in enumerate("ijk"):
            normal = 2 - d
            selection = [slice(1, -1)] * 3
            selection[normal] = slice(0, -1)
            face_shape = list(self.volume.shape)
            face_shape[normal] += 1
            coordinate = np.indices(face_shape)[normal]
            if d == 0:
                coordinate %= 2
            traction = scale * coordinate[..., None] * vector[d]
            diagnostics[f"traction_{axis}"] = np.moveaxis(traction, -1, 0).ravel().tolist()
            padded = np.zeros((*self.padded, 3))
            padded[tuple(selection)] = traction
            if d == 0:
                padded[1:-1, 1:-1, 0] = 7.0
            for kind, multiplier in (("traction", 1.0), ("advection", 2.0), ("viscous", 3.0)):
                self.write_stage(f"les-{kind}-{axis}", ti, multiplier * padded)
            old_rate = np.zeros(face_shape)
            center = [slice(None)] * 3
            center[normal] = 1
            inside = 5.0 * scale * (vector[1, d] + vector[2, d])
            if d == 0:
                old_rate[..., 1:] = inside
            else:
                old_rate[tuple(center)] = inside + 5.0 * scale * (1 - 2 * i[0]) * vector[0, d]
            packed_rate[(*selection, d)] = old_rate
            row[f"old_momentum_rate_flux_{axis}"] = old_rate.ravel().tolist()
        self.write_stage("rhs-old", ti, packed_rate)
        row["les"] = diagnostics
        runtime = {"ti": ti, "model": 2, "ik": 0, "average_i": 1, "average_j": 0, "average_k": 0,
                   "cs2_constant": 0.01, "max_cs2": 0.5, "epsilon": 0.25, "filter_size": 0, "wallfunction": 0}
        self.config["series"][ti]["les"] = self.native_diagnostics(ti, runtime)

    def native_diagnostics(self, ti, runtime):
        return les_fields.native_diagnostics(self.directory, self.config, ti, runtime, self.volume, self.volume)

    def compare(self, report):
        def read_fixture_stage(directory, shape, ti, field):
            if field == "rhs-old":
                return read_stage(directory, shape, ti, field)
            return self.read_time_stage(directory, shape, ti, field)

        problems, observations = [], []
        with patch("native_time.archived_state", return_value=self.state), \
                patch("native_time.read_stage", side_effect=read_fixture_stage):
            compare_series(self.work, self.config, self.data, report, "cpu", 1, problems, observations)
        return problems, observations

    def test_matches_petsc_fields_and_independent_power(self):
        problems, observations = self.compare(self.baseline)
        self.assertEqual(problems, [])
        self.assertEqual(len(observations), 2)
        for step in observations:
            fields = step["les"]["fields"]
            self.assertAlmostEqual(fields["rhs"]["sgs"]["relative_l2"], 0.0)
            self.assertAlmostEqual(fields["rhs"]["advection_and_molecular"]["relative_l2"], 0.0)
            self.assertAlmostEqual(fields["outlet_work"]["absolute_error"], 0.0)

    def test_shared_candidate_validator_checks_les_activation_on_every_advance(self):
        validate_candidate(self.baseline, self.config, self.volume)
        for replacement in (None, {}, {"model": "none", "time": self.config["dt"]}):
            with self.subTest(replacement=replacement):
                report = deepcopy(self.baseline)
                if replacement is None:
                    del report["series"][1]["les"]
                else:
                    report["series"][1]["les"] = replacement
                with self.assertRaisesRegex(RuntimeError, "LES sample"):
                    validate_candidate(report, self.config, self.volume)

        no_les = {key: value for key, value in self.config.items() if key != "les"}
        unexpected = deepcopy(self.baseline)
        del unexpected["les"]
        del unexpected["series"][0]["les"]
        with self.assertRaisesRegex(RuntimeError, "unexpected LES"):
            validate_candidate(unexpected, no_les, self.volume)
        del unexpected["series"][1]["les"]
        unexpected["les"] = {"model": "dynamic"}
        with self.assertRaisesRegex(RuntimeError, "unexpected LES"):
            validate_candidate(unexpected, no_les, self.volume)

    def test_keeps_old_momentum_gate_with_les_active(self):
        report = deepcopy(self.baseline)
        row = report["series"][1]
        rates = [row[f"old_momentum_rate_flux_{axis}"] for axis in "ijk"]
        norm = np.linalg.norm(np.concatenate(rates))
        rates[1][2] += 2e-9 * norm
        problems, _ = self.compare(report)
        self.assertTrue(any("stage old_momentum_rate_relative_l2" in problem for problem in problems), problems)

    def test_rejects_native_old_momentum_rate_that_does_not_close(self):
        path = stage_path(self.directory, "rhs-old", 1)
        raw = np.zeros((*self.padded, 3))
        write_native(path, raw)
        with self.assertRaisesRegex(RuntimeError, "old RHS does not close"):
            self.compare(self.baseline)

    def test_rejects_candidate_components_germano_fields_and_power(self):
        for key, message in (("stress", "stress error"), ("traction_j", "traction_j error"),
                             ("lm", "lm error"), ("mm", "mm error"), ("boundary_work", "boundary_work error"),
                             ("work_residual", "work_residual error")):
            with self.subTest(key=key):
                report = deepcopy(self.baseline)
                data = report["series"][1]["les"]
                if isinstance(data[key], list):
                    if key == "stress":
                        n = self.volume.size
                        data[key] = data[key][n:2*n] + data[key][:n] + data[key][2*n:]
                    else:
                        data[key][0] += 0.1
                else:
                    data[key] += 0.1
                problems, _ = self.compare(report)
                self.assertTrue(any(message in problem for problem in problems), problems)

    def test_rejects_native_lm_mm_that_do_not_recover_cs2(self):
        for field_name in ("lm", "mm"):
            with self.subTest(field=field_name):
                path = stage_path(self.directory, f"les-{field_name}", 1)
                baseline = path.read_bytes()
                try:
                    self.cell_stage(f"les-{field_name}", 1, np.full_like(self.volume, 3.0))
                    with self.assertRaisesRegex(RuntimeError, "recorded LM/MM"):
                        self.native_diagnostics(1, self.config["series"][1]["les"]["runtime"])
                finally:
                    path.write_bytes(baseline)

    def test_rejects_model_and_time_mismatches(self):
        report = deepcopy(self.baseline)
        report["series"][1]["les"] = deepcopy(self.baseline["series"][0]["les"])
        with self.assertRaisesRegex(RuntimeError, "LES sample time"):
            self.compare(report)
        for metadata in (None, {}, {"model": "dynamic"}, {**self.model, "epsilon": float("nan")},
                         {**self.model, "model": "smagorinsky"}):
            with self.subTest(metadata=metadata):
                report = deepcopy(self.baseline)
                report["les"] = metadata
                with self.assertRaisesRegex(RuntimeError, "LES runtime settings"):
                    self.compare(report)
        report = deepcopy(self.baseline)
        del report["les"]
        with self.assertRaisesRegex(RuntimeError, "LES runtime settings"):
            self.compare(report)
        with self.assertRaisesRegex(RuntimeError, "LES runtime controls"):
            self.native_diagnostics(1, {**self.config["series"][1]["les"]["runtime"], "model": 1})
        les = self.config["les"]
        for native_metadata in ({}, {**les, "max_cs2": float("inf")}, {"model": "dynamic"}):
            with self.subTest(native_metadata=native_metadata):
                self.config["les"] = native_metadata
                with self.assertRaisesRegex(RuntimeError, "invalid native LES model"):
                    self.compare(self.baseline)
        self.config.pop("les")
        with self.assertRaisesRegex(RuntimeError, "unexpected LES"):
            self.compare(self.baseline)
        report = deepcopy(self.baseline)
        del report["les"]
        with self.assertRaisesRegex(RuntimeError, "unexpected LES"):
            self.compare(report)

    def test_rejects_empty_missing_or_nonfinite_values(self):
        for data in (None, {}, []):
            with self.subTest(data=data):
                report = deepcopy(self.baseline)
                report["series"][0]["les"] = data
                with self.assertRaisesRegex(RuntimeError, "LES sample"):
                    self.compare(report)
        for key, value, reason in (("lm", [], "invalid lm layout"), ("mm", None, "missing LES field mm"),
                                   ("stress", [float("inf")] * (6 * self.volume.size), "nonfinite stress"),
                                   ("time", float("nan"), "LES sample time"),
                                   ("outlet_work", float("nan"), "nonfinite AMReX statistic")):
            with self.subTest(key=key):
                report = deepcopy(self.baseline)
                fields = report["series"][1]["les"]
                if value is None:
                    del fields[key]
                else:
                    fields[key] = value
                with self.assertRaisesRegex(RuntimeError, reason):
                    self.compare(report)
        self.cell_stage("les-lm", 1, np.full_like(self.volume, float("nan")))
        with self.assertRaisesRegex(ValueError, "nonfinite field"):
            self.native_diagnostics(1, self.config["series"][1]["les"]["runtime"])

    def test_rejects_a_different_native_coefficient_seed(self):
        write_native(self.directory / les_fields.CS_RESTART, np.full(self.padded, 0.005))
        with self.assertRaisesRegex(RuntimeError, "did not read the archived coefficient seed"):
            self.native_diagnostics(0, self.config["series"][0]["les"]["runtime"])



def control_args(**overrides):
    return Namespace(**{"les_model": "dynamic", "les_filter": "full", "les_average": "local",
                        "les_max_cs2": 0.5, "les_epsilon": 1e-7, "les_3d_seed": False,
                        "native_les_mffd_error": None, "native_les_snes_absolute_target": None,
                        "native_les_snes_relative_target": None, "inputs": Path("prepared"), **overrides})


class NativeLESControlTest(unittest.TestCase):
    def test_snes_targets_only_tighten_for_enabled_les(self):
        metadata = {"schema": 1}
        defaults = les_fields.options(control_args(), metadata)
        self.assertIsNone(les_fields.options(control_args(les_model="none"), None))
        for kind, limit, tighter in (("absolute", 1e-9, 1e-10), ("relative", 1e-13, 1e-14)):
            option = f"native_les_snes_{kind}_target"
            setting = f"native_snes_{kind}_tolerance"
            self.assertEqual(defaults[setting], limit)
            settings = les_fields.options(control_args(**{option: tighter}), metadata)
            self.assertEqual(settings[setting], tighter)
            for target in (0.0, -tighter, 1.01 * limit, float("inf"), float("nan")):
                with self.subTest(kind=kind, target=target), self.assertRaisesRegex(RuntimeError, f"SNES {kind} target"):
                    les_fields.options(control_args(**{option: target}), metadata)
            with self.assertRaisesRegex(RuntimeError, "require an active LES model"):
                les_fields.options(control_args(les_model="none", **{option: tighter}), metadata)

    def test_native_control_file_cannot_disagree_with_the_manifest(self):
        with TemporaryDirectory(prefix="avwis-les-control-test-") as scratch:
            directory = Path(scratch)
            path = directory / "control.dat"
            bcs = directory / "bcs.dat"
            bcs.write_text("7 7 1 1 5 4\n")
            path.write_text("-les 0\n-imp_tol 1e-11\n-replay_snes_step_tolerance 1e-13\n"
                            "-i_periodic 1\n-inlet 0\n-rstart 0\n-imm 0\n-second_order 1\n-tio 1\n")
            args = control_args(native_les_snes_absolute_target=1e-10, native_les_snes_relative_target=1e-14)
            settings = les_fields.options(args, {"schema": 1})
            les_fields.write_controls(directory, (2, 2, 2), settings)
            baseline = path.read_text()
            les_fields.validate_controls(directory, settings)
            for key, entry, error in (
                ("-les", "-les 4", "control -les"),
                ("-testfilter_ik", "-testfilter_ik 1", "control -testfilter_ik"),
                ("-j_homo_filter", "-j_homo_filter 1", "control -j_homo_filter"),
                ("-max_cs", "-max_cs nan", "control -max_cs"),
                ("-replay_les_snes_absolute_tolerance", "", "missing native LES controls"),
                ("-replay_les_snes_absolute_tolerance", "-replay_les_snes_absolute_tolerance 1e-9",
                 "control -replay_les_snes_absolute_tolerance"),
                ("-imp_tol", "-imp_tol 1e-13", "control -imp_tol"),
                ("-imp_tol", "", "missing native LES controls"),
            ):
                with self.subTest(key=key, entry=entry), self.assertRaisesRegex(RuntimeError, error):
                    path.write_text("\n".join(entry if line.startswith(key + " ") else line
                                              for line in baseline.splitlines()) + "\n")
                    les_fields.validate_controls(directory, settings)
            for extra, error in (("-les 2", "duplicate native LES control -les"),
                                 ("-replay_les_mffd_error 1e-9", "control -replay_les_mffd_error"),
                                 ("-wallfunction 2", "control -wallfunction")):
                with self.subTest(extra=extra), self.assertRaisesRegex(RuntimeError, error):
                    path.write_text(baseline + extra + "\n")
                    les_fields.validate_controls(directory, settings)
            path.write_text(baseline)
            with self.assertRaisesRegex(RuntimeError, "control -replay_les_snes_absolute_tolerance"):
                les_fields.validate_controls(directory, {**settings, "native_snes_absolute_tolerance": 1e-11})
            with self.assertRaisesRegex(RuntimeError, "SNES absolute target"):
                les_fields.validate_controls(directory, {**settings, "native_snes_absolute_tolerance": 1e-8})
            with self.assertRaisesRegex(RuntimeError, "control -imp_tol"):
                les_fields.validate_controls(directory, {**settings, "native_snes_relative_tolerance": 1e-15})
            with self.assertRaisesRegex(RuntimeError, "SNES relative target"):
                les_fields.validate_controls(directory, {**settings, "native_snes_relative_tolerance": 1e-12})
            bcs.write_text("7 7 -1 1 5 4\n")
            with self.assertRaisesRegex(RuntimeError, "bcs.dat differs"):
                les_fields.validate_controls(directory, settings)



class NativeLESRefinementTest(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory(prefix="avwis-les-refine-test-")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.work = []
        self.configs = []
        basic, self.data, self.state, _, _ = paired_candidate_fixture()
        model = les_fields.options(control_args(native_les_mffd_error=1e-9,
                                                native_les_snes_absolute_target=1e-10,
                                                native_les_snes_relative_target=1e-14,
                                                les_3d_seed=True), {"schema": 1})
        for level in range(3):
            path = self.root / f"level{level}"
            path.mkdir()
            (path / "native.json").write_text(f'{{"level": {level}}}\n')
            self.work.append(path)
            dt = 0.125 / 2**level
            advances = 2 * 2**level + 1
            self.configs.append({
                **basic, "dt": dt, "advances": advances, "les": model.copy(),
                "nasa_source_sha256": "grid", "native_build": {"executable": "observer"},
                "project_neumann_rhs": False,
                "native_pressure_absolute_target": 1e-11, "native_pressure_relative_target": 2e-12,
                "seed_sha256": {**{name: "shared" for name in (*SEED_FILES, "initial_faces.dat", les_fields.CS_RESTART)},
                                "control.dat": f"different time controls {level}"},
                "series": [{"pressure_time": timing("vwis_cn", step, dt)[2]}
                           for step in range(1, advances + 1)],
            })
        self.args = Namespace(work=self.work, audits=None, time=0.25, output=self.root / "refinement.json")

    def run_refine(self, configs):
        with patch("native_time.load_archive", side_effect=[(config, self.data) for config in configs]), \
                patch("native_time.archived_state", return_value=self.state):
            return refine(self.args)

    def test_refinement_records_identical_model_settings_and_coefficient_seed(self):
        self.assertEqual(self.run_refine(self.configs), 0)
        raw = json.loads(self.args.output.read_text())
        self.assertEqual(raw["les"], {**self.configs[0]["les"], "cs_restart_sha256": "shared"})
        self.assertEqual([row["velocity_step"] for row in raw["samples"]], [2, 4, 8])

    def test_disabled_refinement_keeps_a_report_without_les(self):
        cases = deepcopy(self.configs)
        for config in cases:
            del config["les"]
            del config["seed_sha256"][les_fields.CS_RESTART]
        self.assertEqual(self.run_refine(cases), 0)
        self.assertNotIn("les", json.loads(self.args.output.read_text()))
        cases[2] = self.configs[2]
        with self.assertRaisesRegex(RuntimeError, "refinement changed the native LES settings"):
            self.run_refine(cases)

    def test_refinement_rejects_changed_model_settings_or_seeds(self):
        for key, value in (("model", "smagorinsky"), ("filter", "ik"), ("average", "i"), ("epsilon", 2e-7),
                           ("seed", "channel_streamfunction"), ("native_mffd_error", None),
                           ("native_snes_absolute_tolerance", 1e-11), ("native_snes_relative_tolerance", 1e-15)):
            with self.subTest(key=key):
                cases = deepcopy(self.configs)
                cases[1]["les"][key] = value
                with self.assertRaisesRegex(RuntimeError, "refinement changed the native LES settings"):
                    self.run_refine(cases)
        cases = deepcopy(self.configs)
        cases[1].pop("les")
        with self.assertRaisesRegex(RuntimeError, "refinement changed the native LES settings"):
            self.run_refine(cases)
        for seed in (les_fields.CS_RESTART, "initial_faces.dat"):
            with self.subTest(seed=seed):
                cases = deepcopy(self.configs)
                cases[2]["seed_sha256"][seed] = "changed"
                with self.assertRaisesRegex(RuntimeError, f"refinement changed the {seed} seed"):
                    self.run_refine(cases)
        self.assertFalse(self.args.output.exists())


if __name__ == "__main__":
    unittest.main()
