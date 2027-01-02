"""Failure cases for the offline checks. Run with the same venv as analyze.py."""
import unittest

import numpy as np

from analyze import timing, validate_log
from collect import Case, WARMUP
from reference import evaluate, vortex_errors
from traffic import increments

CASE = Case("shear", "shear", 16, 1, .001)
LOG = """AVWiS step step=1 ranks=1 time=.001 pressure_time=.0005 dt=.001 divergence=0 mass=0 mean_w=.00025 iterations=0 relative_residual=0 seconds=.25 peak_fab_bytes=1024 peak_rss_bytes=2048
AVWiS run app=avwis backend=serial ranks=1 precision=fp64 steps=1 time=.001 dt=.001 nu=.01 rtol=1e-12 max_iter=200 div_tol=5e-11
"""


class Analysis(unittest.TestCase):
    def test_traffic_preserves_two_distinct_observations(self):
        jobs = [{"0": {"allreduce": 10*(i+1), "isend": n}}
                for i, n in enumerate((100, 121, 141))]
        row = increments(jobs, "mpi")["0"]
        self.assertEqual(row["varying"], ["isend"])
        self.assertEqual([d["isend"] for d in row["increments"]], [21, 20])
        with self.assertRaises(ValueError):
            increments(jobs[::-1], "mpi")

    def test_resident_data_has_no_incremental_transfers(self):
        jobs = [{"0": {"launch": n, "stream_sync": n, "h2d": 98}} for n in (4, 5, 6)]
        self.assertEqual(increments(jobs, "cuda")["0"]["increments"][0]["h2d"], 0)
        jobs[0]["0"]["h2d"] = 0
        with self.assertRaises(ValueError):
            increments(jobs, "cuda")

    def test_incomplete_or_invalid_run(self):
        for text in (LOG.splitlines()[1], LOG.splitlines()[0] + "\n" + LOG,
                     LOG.replace("serial", "cuda"), LOG.replace("mass=0", "mass=nan"),
                     LOG.replace("steps=1", "integrator=rk3 steps=1"),
                     LOG.replace("iterations=0", "iterations=0 pressure_reuses=1"),
                     LOG.replace("seconds=.25", "seconds=0"), LOG.replace(".0005", ".001")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                validate_log(text, CASE, "serial", 1)
        with self.assertRaises(ValueError):
            validate_log(LOG, Case("vortex", "vortex", 16, 1, .001), "serial", 1)

    def test_zero_rhs_has_no_pressure_guess(self):
        first, report = LOG.replace("iterations=0", "iterations=0 pressure_reuses=0").splitlines()
        second = first.replace("step=1", "step=2").replace("time=.001", "time=.002")
        second = second.replace("pressure_time=.0005", "pressure_time=.0015").replace(".00025", ".000502")
        report = report.replace("steps=1 time=.001", "steps=2 time=.002")
        case = Case("shear", "shear", 16, 2, .001)
        validate_log("\n".join((first, second, report)), case, "serial", 1)
        with self.assertRaises(ValueError):
            validate_log("\n".join((first, second.replace("reuses=0", "reuses=1"), report)), case, "serial", 1)

    def test_timing_uses_median_of_run_means(self):
        row, = validate_log(LOG, CASE, "serial", 1)
        runs = []
        for index, value in enumerate((.01, .04, .09)):
            times = [100.] * WARMUP + [value, value, value*4]
            run = {"wall_seconds": 301., "start": str(index), "sha256": {"raw.log": str(index)}}
            runs.append((run, [dict(row, seconds=t) for t in times]))
        result = timing(16, runs)
        self.assertEqual(result["pressure_reuses"], [None]*3)
        for _, rows in runs:
            for i, r in enumerate(rows):
                r["pressure_reuses"] = int(i > 0)
        self.assertEqual(timing(16, runs)["pressure_reuses"], [3]*3)
        self.assertAlmostEqual(result["ms"], 80.)
        self.assertAlmostEqual(result["step_p95_ms"], 360.)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            timing(16, [runs[0]] * 3)

    def test_balanced_wall_leak_away_from_z_seam(self):
        case = Case("wall16", "poiseuille", 16, 100, .0001, 8)
        fields = [np.zeros((8, 16, 8)) for _ in range(7)]
        fields[1] = np.zeros((8, 17, 8))
        fields[1][3, :, 4] = 1e-14
        with self.assertRaisesRegex(ValueError, "wall leakage"):
            evaluate(case, fields)

    def test_inverted_zero_mean_pressure(self):
        case = Case("vortex", "vortex", 16, 13, .001)
        x = (np.arange(case.n) + .5) / case.n
        mode = np.cos(4 * np.pi * x)
        p = -.25 * (mode[:, None] + mode)
        u = np.zeros_like(p)
        with self.assertRaisesRegex(ValueError, "pressure mode"):
            vortex_errors(case, [u, u], u, u, p)

    def test_recompute_divergence_and_pressure_gauge(self):
        zeros = np.zeros((16, 16, 16))
        fields = [zeros.copy() for _ in range(7)]
        fields[0][0, 0, 0] = .001
        fields[3] = 128 * (fields[0] + np.roll(fields[0], -1, axis=2))
        with self.assertRaisesRegex(ValueError, "continuity"):
            evaluate(CASE, fields)
        fields[0].fill(0)
        fields[3].fill(0)
        fields[-1].fill(1)
        with self.assertRaisesRegex(ValueError, "pressure gauge"):
            evaluate(CASE, fields)


if __name__ == "__main__":
    unittest.main()
