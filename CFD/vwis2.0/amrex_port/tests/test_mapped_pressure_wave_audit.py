import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mapped_pressure_wave_audit import (
    ERRORS, SCALE, SHEAR, VISCOSITY, WAVE_VECTOR,
    validate_face_gradient, validate_fields, validate_series,
)


class WaveReportContract(unittest.TestCase):
    def setUp(self):
        self.dt = .000125
        self.report = {
            "schema": "avwis-mapped-pressure-wave-v1",
            "status": "COMPLETED", "pressure_time_layer": "explicit n; velocity stored at n+1",
            "coordinates": "mapped", "mapping_type": "analytic_shear",
            "pressure_solver": "deferred_nonorthogonal",
            "forcing": "analytic continuum grad(p) at n",
            "n_cell": [16, 16, 4], "steps": 2, "ranks": 1, "dt": self.dt,
            "epsilon": SHEAR, "viscosity": VISCOSITY, "wave_vector": WAVE_VECTOR.tolist(),
            "initial_divergence": 0, "max_divergence": 1e-13,
            "max_full_relative_residual": 1e-12,
            "series": [dict(step=i, velocity_time=i * self.dt, pressure_time=(i - 1) * self.dt,
                            pressure_mean=0, **dict.fromkeys(ERRORS, 1e-3)) for i in (1, 2)],
        }

    def validate(self, report):
        validate_series(report, 16, self.dt, 2, 1)

    def test_valid_series(self):
        self.validate(self.report)

    def test_wrong_time_layer(self):
        row = self.report["series"][-1]
        row["pressure_time"] = row["velocity_time"]
        with self.assertRaisesRegex(ValueError, "layer at step 2"):
            self.validate(self.report)

    def test_missing_step(self):
        self.report["series"].pop(0)
        with self.assertRaisesRegex(ValueError, "series length"):
            self.validate(self.report)

    def test_duplicate_step(self):
        self.report["series"][1] = self.report["series"][0]
        with self.assertRaisesRegex(ValueError, "layer at step 2"):
            self.validate(self.report)

    def test_invalid_error(self):
        for value in (float("nan"), float("inf"), -1.0):
            with self.subTest(value=value):
                report = copy.deepcopy(self.report)
                report["series"][0]["pressure_gradient_l2"] = value
                with self.assertRaisesRegex(ValueError, "invalid error"):
                    self.validate(report)

    def test_projection_gate_is_strict(self):
        self.report["max_full_relative_residual"] = 1.001e-11
        with self.assertRaisesRegex(ValueError, "max_full_relative_residual exceeds"):
            self.validate(self.report)


class WaveCsvContract(unittest.TestCase):
    def test_zeroed_increment_fails_independent_field_check(self):
        grid, steps, dt = 4, 16, .000125
        sx, sy, sz = SCALE
        i, j, k = np.indices((grid, grid, grid)).reshape(3, -1)
        y = sy * (j + .5) / grid
        x = sx * (i + .5) / grid + SHEAR * y
        z = sz * (k + .5) / grid
        q = np.pi / 2
        theta = q * (i + j + 1)
        a = (1 + SHEAR**2) / sx**2 + 1 / sy**2
        c = -2 * SHEAR / (sx * sy)
        response = q * (a + c) / (2 * a + c)
        amplitude = .2 * np.exp(-(steps - 1) * dt)
        exact_p = amplitude * np.cos(theta)
        pressure = response * exact_p
        phi = pressure * (1 - np.exp(dt))
        wave_norm = np.linalg.norm(WAVE_VECTOR)
        speed = .25 * np.exp(-VISCOSITY * wave_norm**2 * steps * dt) * np.sin(theta)
        u = speed * WAVE_VECTOR[1] / wave_norm
        v = -speed * WAVE_VECTOR[0] / wave_norm
        zero = np.zeros_like(x)
        pressure_rms = amplitude / np.sqrt(2)
        metadata = {
            "pressure_l2": pressure_rms * abs(response - 1),
            "pressure_at_velocity_time_l2": pressure_rms * abs(response - np.exp(-dt)),
            "pressure_gradient_l2": pressure_rms * wave_norm * abs(response / q - 1),
            "pressure_mean": 0,
            "velocity_l2": 0,
        }
        header = "i,j,k,x,y,z,u,v,w,P,Phi,P_exact_at_n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wave.csv"
            values = np.column_stack((i, j, k, x, y, z, u, v, zero, pressure, phi, exact_p))
            np.savetxt(path, values, delimiter=",", header=header, comments="")
            validate_fields(path, grid, dt, steps, metadata)
            values[:, 10] = 0
            np.savetxt(path, values, delimiter=",", header=header, comments="")
            with self.assertRaisesRegex(ValueError, "affine Fourier prediction.*Phi"):
                validate_fields(path, grid, dt, steps, metadata)


class WaveFaceGradientContract(unittest.TestCase):
    def setUp(self):
        self.time = .001875
        self.response = .73
        sx, sy, sz = SCALE
        pressure = .2 * np.exp(-self.time)
        area_x = sy * sz / 16
        area_y = sx * sz / 16
        # For q=pi/2, the continuum face average has coefficient 4*p,
        # and the tangential stencil coefficient is half its continuum value.
        ref_x = 4 * pressure * area_x * ((1 + SHEAR**2) / sx - SHEAR / sy)
        ref_y = 4 * pressure * area_y * (1 / sy - SHEAR / sx)
        num_x = 4 * pressure * area_x * self.response * ((1 + SHEAR**2) / sx - SHEAR / (2 * sy))
        num_y = 4 * pressure * area_y * self.response * (1 / sy - SHEAR / (2 * sx))
        self.report = {
            "pressure_time": self.time,
            "directions": [
                dict(direction=d, unique_faces=64, raw_face_entries=80, area=area,
                     reference_flux_l2=ref, numerical_flux_l2=num, flux_error_l2=abs(ref - num),
                     normal_gradient_error_l2=abs(ref - num) / area)
                for d, (area, ref, num) in enumerate((
                    (area_x * np.hypot(1, SHEAR), ref_x, num_x), (area_y, ref_y, num_y),
                    (sx * sy / 16, 0, 0)))
            ],
        }

    def validate(self):
        validate_face_gradient(self.report, 4, self.time, self.response)

    def test_expected_face_flux(self):
        self.validate()

    def test_duplicate_faces_in_norm(self):
        self.report["directions"][0]["unique_faces"] = 80
        with self.assertRaisesRegex(ValueError, "periodic face count"):
            self.validate()

    def test_missing_mixed_stencil_contribution(self):
        row = self.report["directions"][1]
        _, sy, _ = SCALE
        row["numerical_flux_l2"] = 4 * .2 * np.exp(-self.time) * row["area"] * self.response / sy
        with self.assertRaisesRegex(ValueError, "numerical_flux_l2 disagrees"):
            self.validate()

    def test_z_flux(self):
        self.report["directions"][2]["numerical_flux_l2"] = 1e-8
        with self.assertRaisesRegex(ValueError, "nonzero z face flux"):
            self.validate()

    def test_wrong_pressure_time_for_face_flux(self):
        self.report["pressure_time"] += .000125
        with self.assertRaisesRegex(ValueError, "incorrect face pressure time"):
            self.validate()


if __name__ == "__main__":
    unittest.main()
