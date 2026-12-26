"""Time-window, field-split and failure checks for the regular IBM audit."""
import csv
from pathlib import Path
import tempfile
import unittest

from cylinder_audit import COLUMNS
from face_cli_audit import RAW
from regular_flow_audit import EXTRA
from regular_refinement import END, LEVELS, compare, inspect, mask


class RegularRefinementTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def history(self, steps, defect=None):
        path = self.root/f"test-{steps}.csv"
        columns = COLUMNS | RAW | EXTRA | {"momentum_iterations", "momentum_residual"}
        dt = END/steps
        with path.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=sorted(columns))
            writer.writeheader()
            for k in range(steps+1):
                t = k*dt
                row = dict.fromkeys(columns, 0)
                row.update(step=k, time=t, position_z=.25, inlet_flux=2., outlet_flux=2.,
                           fluid=5792, forced=144, solid=208, wetted_area=2.5,
                           initial_divergence=2., divergence=0. if k else 2., wall_flux_error=.01,
                           regular_projected=int(k > 0), momentum_iterations=3 if k else 0,
                           projection_iterations=21 if k else 0)
                # Different schemes of approximation in different directions.
                # A large startup force must not leak into the [0.06,0.12] mean.
                x = t+dt**2 if k > 1 else 100.
                row.update(pressure_force_x=x, viscous_force_x=.5, Cd=4*(x+.5),
                           viscous_force_y=dt, Cl=4*dt, pressure_moment_z=t-dt,
                           native_raw_moment_z=dt-t)
                if defect and k == 3:
                    row.update(defect)
                writer.writerow(row)
        return inspect(path, 8, steps, "legacy_cn")

    def test_window_components_and_diagnostics(self):
        case = {(n, steps): self.history(steps) for n, steps in LEVELS["time"]}
        coarse, _, _ = case[(8, 24)]
        self.assertFalse(any(coarse["default_checks"].values()))
        self.assertAlmostEqual(coarse["statistics"]["force_x"]["mean"], .59+.005**2)
        trace = compare(case, "time")["trace_rms"]
        for key in ("force_x", "Cd", "pressure_force_x"):
            self.assertAlmostEqual(trace[key]["observed_order"], 2.)
        for key in ("force_y", "Cl", "viscous_force_y", "moment_z"):
            self.assertAlmostEqual(trace[key]["observed_order"], 1.)
        self.assertIsNone(trace["force_z"]["observed_order"])

    def test_reject_bad_history(self):
        for defect in (dict(divergence=2.e-10), dict(regular_net=1.e-7), dict(momentum_residual=3.e-12),
                       dict(time=.04), dict(wall_flux_error=0.), dict(fluid=5793), dict(Cd=2.),
                       dict(outlet_flux=2.01), dict(native_raw_moment_z=0.)):
            with self.subTest(defect=defect), self.assertRaises(RuntimeError):
                self.history(24, defect)

    def test_geometry(self):
        self.assertEqual(mask(8), ((5792, 144, 208), 2.5))
        for n in (12, 18):
            counts, area = mask(n)
            self.assertEqual(sum(counts), 12*n**3)
            self.assertAlmostEqual(area, 2*(1+2/n))
        with self.assertRaises(RuntimeError):
            mask(9)


if __name__ == "__main__":
    unittest.main()
