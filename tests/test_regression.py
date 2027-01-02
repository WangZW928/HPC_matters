"""Independent checks of the live report contract and source diagnostics."""
import contextlib
import io
from pathlib import Path
import tempfile
import sys
from integration.process_check import run_checked
import unittest

from unittest.mock import patch

from experiments.channel_projection.sweep import check_report
from tools import arch_guard, gate, regress


class Checks(unittest.TestCase):
    def test_channel_recovery_report(self):
        grid = (128, 24, 72)
        line = ("AVWiS check app=channel_projection backend=cuda ranks=1 precision=fp64 "
                "nx=128 ny=24 nz=72 max_aspect=10.357748604891803 iterations=9 relative_residual=3.3e-13 "
                "warm=0 retry=9 increment=9 pressure_error=1.1e-14 divergence=1e-15 face_speed=1e-16 cold_seconds=0.08\n")
        check_report(line, grid)
        for wrong in ("", line * 2, line.replace("channel_projection", "avwis_mesh"),
                      line.replace("warm=0 ", ""), line.replace("retry=9 ", ""),
                      line.replace("increment=9 ", ""), line.replace("warm=0", "warm=9"),
                      line.replace("warm=0", "warm=-1"), line.replace("retry=9", "retry=0"),
                      line.replace("increment=9", "increment=201"),
                      line.replace("10.357748604891803", "1"),
                      line.replace("nx=128", "nx=256"), line.replace("iterations=9", "iterations=0"),
                      line.replace("1e-15", "nan"), line.replace("1e-16", "1e-5"),
                      line.replace("3.3e-13", "1e-10"), line.replace("0.08", "inf")):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                check_report(wrong, grid)

    def test_require_real_tests_and_one_record(self):
        xml = """<testsuite>
<testcase status="run" name="startup_cli"/>
<testcase status="run" name="channel"/>
<testcase status="run" name="projection"/>
<testcase status="run" name="anisotropy"/>
<testcase status="run" name="mapped_pressure"/>
<testcase status="run" name="mapped_momentum"/>
<testcase status="run" name="mapped_nodes"/>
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
            hdf5 = ("science", "stability", "runtime", "warped_channel", "imex_channel",
                    "imex", "node_restart", "channel180")
            extended = xml.replace("</testsuite>", "".join(
                f'<testcase status="run" name="{name}"/>' for name in hdf5)
                + "</testsuite>")
            path.write_text(extended)
            regress.results(path, "serial", hdf5=True)
            for required in (*hdf5, "mapped_pressure", "mapped_momentum", "mapped_nodes", "anisotropy"):
                path.write_text(extended.replace(f'name="{required}"', 'name="other"'))
                with self.assertRaisesRegex(ValueError, required):
                    regress.results(path, "serial", hdf5=True)
            path.write_text(xml.replace('name="projection"', 'name="other"'))
            with self.assertRaisesRegex(ValueError, "projection"):
                regress.results(path, "serial")
            mpi = ("startup_mpi", "mesh_state_mpi", "boundary_mpi", "startup_mismatch",
                   "channel_mpi", "boundary_four", *hdf5, "runtime_mpi", "anisotropy_mpi",
                   "node_restart_mpi", "imex_node_restart_mpi", "mapped_pressure_mpi", "mapped_momentum_mpi", "mapped_nodes_mpi")
            path.write_text(xml.replace("</testsuite>", "".join(
                f'<testcase status="run" name="{name}"/>' for name in mpi) + "</testsuite>"))
            with self.assertRaisesRegex(ValueError, "projection_mpi"):
                regress.results(path, "mpi", hdf5=True)
            single = ('<testcase status="run" name="projection_mpi"><system-out>'
                      'AVWiS check app=test_projection backend=mpi ranks=1 precision=fp64'
                      '</system-out></testcase>')
            path.write_text(path.read_text().replace("</testsuite>", single + "</testsuite>"))
            complete = path.read_text()
            for required in ("runtime_mpi", "node_restart_mpi", "imex_node_restart_mpi",
                             "anisotropy", "anisotropy_mpi"):
                path.write_text(complete.replace(f'name="{required}"', 'name="other"'))
                with self.assertRaisesRegex(ValueError, required):
                    regress.results(path, "mpi", hdf5=True)
            path.write_text(complete)
            with self.assertRaisesRegex(ValueError, "expected two MPI ranks"):
                regress.results(path, "mpi", hdf5=True)
            cuda = xml.replace('name="projection"/>', 'name="projection"><system-out>'
                               'AVWiS check app=test_projection backend=cuda ranks=1 precision=fp64'
                               '</system-out></testcase>').replace('serial_', 'cuda_1_')
            path.write_text(cuda)
            self.assertEqual(regress.results(path, "cuda")["startup"], {"cuda_checks": 24})
            with self.assertRaisesRegex(ValueError, "anisotropy_mpi"):
                regress.results(path, "cuda", cuda_mpi=True)
            parallel = cuda.replace("</testsuite>", '<testcase status="run" name="anisotropy_mpi">'
                                    '<system-out>AVWiS check app=test_anisotropy backend=cuda '
                                    'ranks=2 precision=fp64</system-out></testcase></testsuite>')
            path.write_text(parallel)
            regress.results(path, "cuda", cuda_mpi=True)
            path.write_text(parallel.replace("ranks=2", "ranks=1"))
            with self.assertRaisesRegex(ValueError, "two CUDA ranks"):
                regress.results(path, "cuda", cuda_mpi=True)
            path.write_text(cuda.replace('name="anisotropy"', 'name="other"'))
            with self.assertRaisesRegex(ValueError, "anisotropy"):
                regress.results(path, "cuda")
            for wrong in (cuda.replace("cuda_1_", "cuda_2_"), cuda.replace("ranks=1", "ranks=2"),
                          cuda.replace("backend=cuda", "backend=serial")):
                path.write_text(wrong)
                with self.assertRaises(ValueError):
                    regress.results(path, "cuda")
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
            run_checked([sys.executable, "-c", program], timeout=5, rejection="bad input")

    def test_normal_rejection_requires_the_solver_exit_code_and_reason(self):
        for status, line in ((1, "AVWiS error: bad input"), (0, "AVWiS error: bad input"),
                             (2, "bad input"), (2, "AVWiS error: another error"),
                             (2, "AVWiS error: unrelated\nbad input"),
                             (2, "AVWiS error: bad input\nAVWiS fatal on rank 1: injected")):
            program = f"print({line!r});exit({status})"
            with self.subTest(status=status, line=line), self.assertRaises(ValueError):
                run_checked([sys.executable, "-c", program], timeout=5, rejection="bad input")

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

    def test_time_loop_diagnostics(self):
        with contextlib.redirect_stderr(io.StringIO()) as out:
            arch_guard.inspect("src/Run.cpp", "void evolve() { Gpu::streamSynchronizeAll(); }")
            arch_guard.inspect("src/Run.cpp", "void check_compatibility() { f.norm0(); f.sum(0); }")
            arch_guard.inspect("src/Step.cpp", "void log_step() { Bcast(a); ReduceRealMax(b); }")
            arch_guard.inspect("src/simulation/Run.cpp", "class FixedSteps { public: "
                               "void begin_fixed_trial() const { Bcast(a); ReduceIntMax(b); } };")
        self.assertIn("evolve: scan or device fence", out.getvalue())
        self.assertIn("begin_fixed_trial: repeated scans or collectives", out.getvalue())
        self.assertEqual(out.getvalue().count("repeated scans or collectives"), 3)

    def test_pressure_growth_uses_raw_counts(self):
        checks = {"iterations_32": {}, "iterations_64": {},
                  "iteration_growth": {"gate":"verification", "op":"<=", "limit":1.3}}
        values = {"iterations_32":10, "iterations_64":20, "iteration_growth":1.}
        gate.check_iteration_growth(checks, values)
        self.assertEqual(values["iteration_growth"], 2.)
        values["iterations_32"] = 0
        with self.assertRaises(ValueError):
            gate.check_iteration_growth(checks, values)
        matrix = {b+"_"+k: v for b in ("serial", "mpi", "cuda") for k,v in checks.items()}
        measured = {k: 10 for k in matrix}
        measured["cuda_iterations_64"] = 35
        gate.check_iteration_growth(matrix, measured)
        self.assertEqual(measured["cuda_iteration_growth"], 3.5)
        with self.assertRaises(ValueError):
            gate.check_iteration_growth({k:v for k,v in matrix.items() if k.startswith("cuda_")},
                                        measured)
        del measured["cuda_iterations_32"]
        with self.assertRaises(ValueError):
            gate.check_iteration_growth(matrix, measured)
