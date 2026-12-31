"""Independent checks of the live report contract and source diagnostics."""
import contextlib
import io
from pathlib import Path
import tempfile
import sys
from integration.process_check import run_checked
import unittest

from unittest.mock import patch

from tools import arch_guard, gate, regress


class Checks(unittest.TestCase):
    def test_require_real_tests_and_one_record(self):
        xml = """<testsuite>
<testcase status="run" name="startup_cli"/>
<testcase status="run" name="channel"/>
<testcase status="run" name="projection"/>
<testcase status="run" name="startup"><system-out>AVWiS metrics {"serial_checks":24}</system-out></testcase>
<testcase status="run" name="mesh_state"><system-out>AVWiS metrics {"serial_complete":1}</system-out></testcase>
<testcase status="run" name="boundary"><system-out>AVWiS metrics {"serial_channels":2}</system-out></testcase>
</testsuite>"""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"tests.xml"
            path.write_text(xml)
            self.assertEqual(regress.results(path,"serial")["startup"]["serial_checks"],24)
            with self.assertRaisesRegex(ValueError, "runtime"):
                regress.results(path, "serial", hdf5=True)
            path.write_text(xml.replace('name="projection"', 'name="other"'))
            with self.assertRaisesRegex(ValueError, "projection"):
                regress.results(path, "serial")
            mpi = ("startup_mpi", "mesh_state_mpi", "boundary_mpi", "startup_mismatch",
                   "channel_mpi", "boundary_four", "runtime", "runtime_mpi")
            path.write_text(xml.replace("</testsuite>", "".join(
                f'<testcase status="run" name="{name}"/>' for name in mpi) + "</testsuite>"))
            with self.assertRaisesRegex(ValueError, "projection_mpi"):
                regress.results(path, "mpi", hdf5=True)
            single = ('<testcase status="run" name="projection_mpi"><system-out>'
                      'AVWiS check app=test_projection backend=mpi ranks=1 precision=fp64'
                      '</system-out></testcase>')
            path.write_text(path.read_text().replace("</testsuite>", single + "</testsuite>"))
            with self.assertRaisesRegex(ValueError, "expected two MPI ranks"):
                regress.results(path, "mpi", hdf5=True)
            path.write_text(xml.replace('"serial_checks":24', '"serial_upper":-0.06'))
            with patch.object(gate, "contract", return_value=({}, {"serial_upper": {"signed": True}})):
                self.assertEqual(regress.results(path, "serial")["startup"]["serial_upper"], -.06)
            for change in (('name="boundary"', 'name="other"'),
                           ('name="startup"', 'name="other"'), ('status="run"', 'status="disabled"'),
                           ('serial_checks', 'mpi_checks'), ('24', '-1'), ('24', 'true'), ('24', 'NaN'),
                           ('24', '24,"serial_checks":24'), ('AVWiS metrics', 'no result')):
                path.write_text(xml.replace(*change))
                with self.assertRaises(ValueError):
                    regress.results(path, "serial")

    def test_sanitizer_is_not_a_rejection(self):
        program = 'print("AVWiS error: bad input");print("AddressSanitizer");exit(2)'
        with self.assertRaisesRegex(RuntimeError, "sanitizer failure"):
            run_checked([sys.executable,"-c",program],timeout=5)

    def test_source_diagnostics(self):
        path = "src/numerics/projection/Solve.cpp"
        arch_guard.inspect(path, 'void solve() { /* BoxIterator */ log("new"); }')
        for code in ("void solve() { amrex::BoxIterator it(box); }", "bool experimental_solver;"):
            with self.assertRaises(ValueError):
                arch_guard.inspect(path, code)
        with contextlib.redirect_stderr(io.StringIO()) as out:
            arch_guard.inspect(path, "void step() { DeviceVector<double> tmp;\n"+"\n"*601+"}")
        for text in ("600 lines", "100 lines", "hot allocation"):
            self.assertIn(text, out.getvalue())

    def test_hot_path_signatures(self):
        for body in ("A::A(int n) : count(n), buf{0} { BoxIterator b; }",
                     "void apply() const noexcept override final { BoxIterator b; }"):
            with self.assertRaisesRegex(ValueError, "host grid"):
                arch_guard.inspect("src/Projection.cpp", body)
        for name in ("synchronize", "impose", "measure", "prolong_ghosts"):
            with self.assertRaisesRegex(ValueError, "host grid"):
                arch_guard.inspect("src/Halo.cpp", f"void {name}() {{ BoxIterator b; }}")

    def test_pressure_growth_uses_raw_counts(self):
        checks = {"iterations_32": {}, "iterations_64": {},
                  "iteration_growth": {"gate":"verification", "op":"<=", "limit":1.3}}
        values = {"iterations_32":10, "iterations_64":20, "iteration_growth":1.}
        gate.check_iteration_growth(checks, values)
        self.assertEqual(values["iteration_growth"], 2.)
        values["iterations_32"] = 0
        with self.assertRaises(ValueError):
            gate.check_iteration_growth(checks, values)
