import math
import unittest

from nonlinear_taylor_green_audit import DT, validate_report


class VortexReportContract(unittest.TestCase):
    def setUp(self):
        grid = 16
        q = math.tau / grid
        sinc = math.sin(q) / q
        decay = .02 * (math.tau * sinc)**2
        response = sinc**2 * math.cos(q)
        gap = 4 * (4 * math.sin(math.pi / 4))**2
        self.report = {
            "schema": "avwis-nonlinear-taylor-green-v1", "status": "COMPLETED", "forcing": "none",
            "pressure_time_layer": "explicit n; paired with pre-step velocity",
            "ranks": 1, "advances": 2, "n_cell": [grid, grid, 4], "dt": DT, "viscosity": .01,
            "velocity_amplitude": .25, "initial_divergence_linf": 0, "max_divergence": 1e-14,
            "max_full_relative_residual": 1e-12, "startup_laplacian_gap": gap,
            "startup_rhs_linf": 0, "startup_pressure_relative_bound": 0,
            "startup_pressure_relative_budget": 1e-8, "series": [],
        }
        for n in (0, 1):
            time = n * DT
            analytic_amplitude = .25 * math.exp(-.02 * math.tau**2 * time)
            amplitude = .25 * (1 - decay * DT)**n
            pressure = amplitude**2 / 4 * response
            exact_pressure = analytic_amplitude**2 / 4
            velocity = amplitude * sinc / math.sqrt(2)
            exact_velocity = analytic_amplitude / math.sqrt(2)
            self.report["series"].append(dict(
                step=n + 1, pressure_time=time, velocity_time=time, advanced_velocity_time=time + DT,
                pressure_l2=abs(pressure - exact_pressure), velocity_l2=abs(velocity - exact_velocity),
                advanced_velocity_l2=1e-3, pressure_mean=0, pressure_rms=pressure,
                phi_rms=abs(pressure - exact_pressure), analytic_pressure_rms=exact_pressure,
                velocity_rms=velocity))

    def validate(self):
        validate_report(self.report, 16, DT, DT, 1)

    def test_exact_start_without_projection_pollution(self):
        self.validate()

    def test_excessive_pressure_pollution_from_small_divergence(self):
        # This divergence passes the original absolute gate, but D F^0 / dt
        # has a pressure contribution above the startup budget.
        self.report["initial_divergence_linf"] = 1e-11
        self.report["startup_rhs_linf"] = 1e-11 / DT
        self.report["startup_pressure_relative_bound"] = (
            self.report["startup_rhs_linf"] / (self.report["startup_laplacian_gap"] * .25**2 / 4))
        with self.assertRaisesRegex(ValueError, "startup divergence/dt"):
            self.validate()

    def test_pressure_with_advanced_velocity(self):
        self.report["series"][1]["velocity_time"] = 2 * DT
        with self.assertRaisesRegex(ValueError, "time layer"):
            self.validate()

    def test_spuriously_exact_physical_pressure(self):
        row = self.report["series"][0]
        row["pressure_rms"] = row["analytic_pressure_rms"]
        with self.assertRaisesRegex(ValueError, "independent fully discrete mode"):
            self.validate()


if __name__ == "__main__":
    unittest.main()
