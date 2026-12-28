"""Check the configured test_ command without starting MPI or allocating a field."""

from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

ENTRY = Path(sys.argv.pop(1)).resolve() if sys.argv[1:2] and Path(sys.argv[1]).name == "test_" else (
    Path(__file__).resolve().parents[1] / "applications/vwis_control.py")


class ControlTest(unittest.TestCase):
    def preview(self, control, inputs, *extra, error=None):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "control.dat").write_text(control)
            (root / "inputs").write_text(inputs)
            result = subprocess.run([sys.executable, "-B", str(ENTRY), "--dry-run", *extra],
                                    cwd=root, capture_output=True, text=True)
            self.assertEqual({p.name for p in root.iterdir()}, {"control.dat", "inputs"})
            if error:
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
                self.assertEqual(result.stdout, "")
                return
            self.assertEqual(result.returncode, 0, result.stderr)
            exe, path, *options = shlex.split(result.stdout)
            self.assertEqual(Path(path), root / "inputs")
            return Path(exe).name, dict(kv.split("=", 1) for kv in options)

    def test_step_zero(self):
        exe, opts = self.preview("-totalsteps 0 # one advance\n-ren 100", "actuator.model = line", "-dt", "2e-2")
        self.assertEqual(exe, "avwis_actuator_flow")
        self.assertEqual(opts, {"actuator.steps": "1", "actuator.viscosity": "0.01", "actuator.dt": "0.02"})

    def test_regular(self):
        for i in (1, 2, 3):
            exe, opts = self.preview(f"-totalsteps 3 -imm {i} -body 1 -second_order 1", "ibm.surface = a.ucd")
            self.assertEqual(exe, "avwis_ibm_flow")
            self.assertEqual(opts["ibm.steps"], "4")
            self.assertEqual(opts["ibm.legacy_imm"], str(i))
            self.assertEqual(opts["ibm.projection_scheme"], "legacy_regular")
            self.assertEqual(opts["ibm.momentum_scheme"], "legacy_cn")
            self.assertEqual(opts["ibm.load_scheme"], "legacy_faces")

    def test_other_drivers(self):
        cases = [("avwis.report_file = r", "avwis_general_flow", "avwis.steps"),
                 ("avwis.mode = solve", "avwis", "avwis.run_steps"),
                 ("nx=1\nny=2\nnz=3\nretau=180", "avwis_turbulent_channel", "steps"),
                 ("initial_checkpoint = mac", "avwis_vwis_turbulent_channel", "steps")]
        for inputs, exe, key in cases:
            self.assertEqual(self.preview("-totalsteps 3 -imm 0", inputs), (exe, {key: "4"}))

    def test_structure(self):
        _, opts = self.preview("-totalsteps 1 -fsi 1 -dgf_z 0 -dgf_x 0 -dgf_y 1 -str 24", "ibm.surface=a")
        self.assertEqual(opts["ibm.dgf"], "0 1 0")
        self.assertEqual(opts["ibm.str"], "24")
        _, opts = self.preview("-totalsteps 1 -rfsi 1 -rotdir 2", "ibm.surface=a")
        self.assertEqual(opts["ibm.rotdir"], "2")

    def test_rejections(self):
        for text, msg in [("-rstart 0", "PETSc"), ("-imp_tol 1e-5", "-imp_tol"),
                          ("-dt nan", "finite"), ("-ren 0", "positive"), ("-dt", "missing value"),
                          ("-totalsteps 4", "unique"), ("-fsi 1 -dgf_x 1", "-dgf_z"),
                          ("-imm 1 -rfsi 1", "rotation"), ("-fsi 1 -rfsi 1", "either")]:
            with self.subTest(text=text):
                self.preview("-totalsteps 1 " + text, "ibm.surface=a", error=msg)
        for inputs, msg in [("ibm.projection_scheme=fluid", "conflicts"), ("ibm.restart=old", "restart"),
                            ("ibm.surface=a\nactuator.model=line", "one AVWiS"),
                            ("avwis.mode=case_mapped_pressure_wave", "native driver")]:
            self.preview("-totalsteps 1 -imm 1", inputs, error=msg)
        self.preview("-totalsteps -1", "ibm.surface=a", error="integer")
        self.preview("-dt 0.1", "ibm.surface=a", error="-totalsteps")


if __name__ == "__main__":
    unittest.main()
