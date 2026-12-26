"""Synthetic tests for the IBM load statistics and time-window checks."""

import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from cylinder_audit import AMPLITUDE, COLUMNS, NX, NY, NZ, PERIOD, polygon_mask
from mask_threshold import first_transition
from transition_audit import analyze, increment_stats
from load_audit import audit, cycle_work, lift_frequency, refinement_triplet, statistics


def write_csv(path, interval, spacing, *, missing_step=False, repeat_time=False, defect=None):
    count = round(6/interval)
    with path.open("w", newline="", encoding="ascii") as sink:
        writer = csv.DictWriter(sink, fieldnames=sorted(COLUMNS))
        writer.writeheader()
        for index in range(count+1):
            step = index + int(missing_step and index >= 3)
            time = (index - int(repeat_time and index == 3)) * interval
            row = dict.fromkeys(COLUMNS, 0)
            row.update(step=step, time=time, Cd=1+spacing**2, Cl=math.sin(math.tau*time),
                       fluid=round(12/spacing**3), inlet_flux=2, outlet_flux=2, initial_divergence=1)
            row["pressure_force_x"] = row["Cd"]/4
            row["pressure_force_y"] = row["Cl"]/4
            if index == 3 and defect:
                row.update(defect)
            writer.writerow(row)


class LoadAuditTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.levels = [(h, self.directory / f"grid-{i}.csv")
                       for i, h in enumerate((0.25, 0.125, 0.0625))]
        for index, (h, path) in enumerate(self.levels):
            write_csv(path, 0.05/(2**index), h)

    def test_threshold_straddles_a_single_turn(self):
        threshold = first_transition()
        solid = polygon_mask(0)[0]
        for offset in (1e-6, 1e-7):
            below, above = threshold-offset, threshold+offset
            self.assertEqual(polygon_mask(below)[0], solid)
            self.assertEqual(solid-polygon_mask(above)[0], {(14, 12), (17, 12)})
            self.assertFalse(polygon_mask(above)[0]-solid)
            for steps in (64, 128, 256):
                self.assertEqual(polygon_mask(above*math.cos(math.tau/steps))[0], solid)

    def test_mask_transitions(self):
        path = self.directory / "moving.csv"
        steps = 16
        records = []
        for i in range(2*steps+1):
            angle = math.tau*i/steps
            shift = AMPLITUDE*math.sin(angle)
            solid, forced = polygon_mask(shift)
            if not i:
                previous = solid
            row = dict.fromkeys(COLUMNS, 0)
            row.update(step=i, time=i*PERIOD/steps, position_y=shift, position_z=0.25,
                       velocity_y=AMPLITUDE*math.tau/PERIOD*math.cos(angle),
                       solid=len(solid)*NZ, forced=len(forced)*NZ,
                       fluid=(NX*NY-len(solid)-len(forced))*NZ,
                       newly_covered=len(solid-previous)*NZ, newly_revealed=len(previous-solid)*NZ,
                       inlet_flux=2, outlet_flux=2)
            records.append(row)
            previous = solid
        records[0].update(Cl=4000, pressure_force_y=1000)
        event = next(i for i in range(steps+1, 2*steps) if records[i]["newly_covered"])
        records[event].update(Cl=4, pressure_force_y=1)

        def write():
            with path.open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=sorted(COLUMNS))
                writer.writeheader()
                writer.writerows(records)

        write()
        result = analyze(path, 1)
        self.assertEqual(result["intervals"], steps)
        self.assertEqual(result["Cl"], dict(peak=4, near_fraction=1))
        self.assertEqual(analyze(path, 0)["Cl"]["peak"], 4)
        self.assertIsNone(result["viscous_force_y"]["near_fraction"])
        self.assertEqual(increment_stats([0, 3, 7], [True, False])["near_fraction"], 9/25)
        with self.assertRaisesRegex(ValueError, "complete cycles"):
            analyze(path, 2)
        records[event]["newly_covered"] = 0
        write()
        with self.assertRaisesRegex(ValueError, "mask change mismatch"):
            analyze(path, 1)

    def test_cycle_work(self):
        times = [0, 0.5, 1, 1.5, 2]
        history = []
        for t in times:
            row = dict.fromkeys(COLUMNS, 0)
            row.update(pressure_force_y=t, velocity_y=t, viscous_force_y=-1)
            history.append(row)
        work = cycle_work(history, times, 0, 1, 2)
        self.assertAlmostEqual(work[0]["pressure"], 1/3)
        self.assertAlmostEqual(work[1]["pressure"], 7/3)
        self.assertAlmostEqual(work[1]["viscous"], -1.5)

    def test_linear_statistics(self):
        result = statistics([0, 0.1, 1], [0, 0.1, 1])
        self.assertAlmostEqual(result["mean"], 0.5)
        self.assertAlmostEqual(result["rms"], math.sqrt(1/3))
        self.assertAlmostEqual(result["fluctuation_rms"], math.sqrt(1/12))
        self.assertEqual(result["peak_to_peak"], 1)

    def test_shared_window_and_convergence(self):
        report = audit(self.levels, 0.017, 0.917)
        comparison = report["comparisons"][0]
        self.assertEqual(report["evidence"], "short_or_unresolved_window")
        self.assertAlmostEqual(comparison["statistics"]["Cd"]["mean"]["observed_order"], 2)
        self.assertAlmostEqual(comparison["trace_rms"]["Cd"]["observed_order"], 2)
        self.assertAlmostEqual(comparison["trace_rms"]["Cd"]["coarse_to_middle"], 0.046875)
        self.assertNotEqual(report["levels"][0]["window_points"], report["levels"][2]["window_points"])

    def test_frequency(self):
        report = audit(self.levels, 0, 6, forcing_period=1)
        self.assertEqual(report["evidence"], "resolved_multicycle_window")
        self.assertTrue(report["forcing"]["whole_cycle_window"])
        for level in report["levels"]:
            self.assertAlmostEqual(level["lift_frequency"]["frequency"], 1)
            theta = math.pi*level["dt_min"]
            self.assertAlmostEqual(level["forced_lift"]["sine"], (math.sin(theta)/theta)**2)
            self.assertAlmostEqual(level["forced_lift"]["cosine"], 0)
        partial = audit(self.levels, 0, 5.9, forcing_period=1)
        self.assertFalse(partial["forcing"]["whole_cycle_window"])
        self.assertEqual(partial["evidence"], "short_or_unresolved_window")

    def test_rejects_timeout_or_missing_steps(self):
        with self.assertRaisesRegex(ValueError, "outside CSV interval"):
            audit(self.levels, 0, 6.1)
        h, path = self.levels[1]
        write_csv(path, 0.025, h, missing_step=True)
        with self.assertRaisesRegex(ValueError, "missing, repeated, or out-of-order accepted step"):
            audit(self.levels, 0, 5)
        write_csv(path, 0.025, h, repeat_time=True)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            audit(self.levels, 0, 5)

    def test_time_axis_checks_every_step(self):
        time_levels = [(0.05/(2**i), path) for i, (_, path) in enumerate(self.levels)]
        for dt, path in time_levels:
            write_csv(path, dt, 0.25)
        report = audit(time_levels, 0, 5, axis="time")
        self.assertEqual(report["refinement_axis"], "time")
        self.assertEqual(report["levels"][0]["dt_requested"], 0.05)
        mismatched = [(dt/2, path) for dt, path in time_levels]
        with self.assertRaisesRegex(ValueError, "differ from declared dt"):
            audit(mismatched, 0, 5, axis="time")

    def test_invalid_solver_histories(self):
        h, path = self.levels[1]
        for defect, message in ((dict(divergence=1e-8), "fluid divergence exceeds tolerance"),
                                (dict(outlet_flux=2.001), "global mass balance"),
                                (dict(wall_flux_error=1e-11), "wall flux"),
                                (dict(Cd=math.nan), "nonfinite CSV value")):
            with self.subTest(defect=defect):
                write_csv(path, 0.025, h, defect=defect)
                with self.assertRaisesRegex(ValueError, message):
                    audit(self.levels, 1, 5)

    def test_frequency_rejects_symmetric_roundoff(self):
        times = [i/20 for i in range(121)]
        lift = [1e-12*math.sin(math.tau*time) for time in times]
        estimate = lift_frequency(times, lift, 0, 1, 0.05)
        self.assertEqual(estimate["status"], "unresolved_signal")
        self.assertIsNone(estimate["frequency"])

    def test_refinement_and_unresolved_order(self):
        with self.assertRaisesRegex(ValueError, "common refinement ratio"):
            audit([*self.levels[:2], (0.08, self.levels[2][1])], 0, 5)
        for values, expected in (([0, 1, 0.5], "oscillatory_decrease"),
                                 ([0, 0, 0], "unresolved_difference"),
                                 ([0, 1, 3], "nondecreasing_difference")):
            result = refinement_triplet(values, 2)
            self.assertEqual(result["trend"], expected)
            self.assertIsNone(result["observed_order"])

    def test_cli_writes_exclusive_file(self):
        output = self.directory / "audit.json"
        command = [sys.executable, "-B", str(Path(__file__).with_name("load_audit.py")),
                   "--start", "0", "--end", "5", "--output", str(output)]
        for h, path in self.levels:
            command.extend(["--level", str(h), str(path)])
        subprocess.run(command, capture_output=True, text=True, check=True)
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report["schema"], "avwis-ibm-load-audit-v1")
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(json.loads(output.read_text(encoding="utf-8")), report)


if __name__ == "__main__":
    unittest.main()
