"""Analytic controls for the continuum and M2 time-layer comparison."""
import unittest

import numpy as np

from m2_continuum import WAVES, amplitudes, initial_pressure, reference, sample
from m2_continuum import sample_stretched, stretched_grid
from m2_spatial_audit import STRETCH, read_fields, rms
from pressure_increment_audit import startup_defect


class ContinuumTest(unittest.TestCase):
    def test_initial_modes_and_pressure(self):
        n = 12
        k, j, i = np.ogrid[:n, :n, :n]
        alpha = 2*np.pi*(i+j+1)/n
        beta = 2*np.pi*(i-k)/n
        mode_a, mode_b = amplitudes()
        self.assertLess(abs(mode_a @ WAVES[0]), 1.e-14)
        self.assertLess(abs(mode_b @ WAVES[1]), 1.e-14)
        exact = np.array([.35, 0., 0.])[:, None, None, None]
        exact = exact + mode_a[:, None, None, None]*np.sin(alpha)
        exact = exact + mode_b[:, None, None, None]*np.cos(beta)
        fields = reference(0., 1, 17)
        np.testing.assert_allclose(sample(fields['velocity'], n), exact, atol=1.e-14, rtol=0.)
        np.testing.assert_allclose(sample(fields['pressure'], n), initial_pressure(alpha, beta),
                                   atol=1.e-14, rtol=0.)
        self.assertFalse(fields['impulse'].any())

    def test_physical_midpoints_and_weighted_norm(self):
        coeff = reference(.002, 4, 17)['velocity']
        axes, volume = stretched_grid(8, (0., 0., 0.))
        np.testing.assert_allclose(sample_stretched(coeff, axes), sample(coeff, 8), atol=1.e-14)
        self.assertAlmostEqual(rms(np.arange(1536.), volume), rms(np.arange(1536.)))
        axes, volume = stretched_grid(8, STRETCH)
        x, y, z = axes
        expected = initial_pressure(2*np.pi*(x[None, None, :]+y[None, :, None]),
                                    2*np.pi*(x[None, None, :]-z[:, None, None]))
        actual = sample_stretched(reference(0., 1, 17)['pressure'], axes)
        np.testing.assert_allclose(actual, expected, atol=1.e-14)
        point = np.zeros((3, 8, 8, 8))
        point[:, 2, 3, 4] = 1.
        self.assertAlmostEqual(rms(point.ravel(), volume)**2, volume[2, 3, 4])
        self.assertRaises(ValueError, stretched_grid, 8, (2., 0., 0.))

    def test_pressure_impulse_time_layer(self):
        self.assertRaises(ValueError, reference, .002, 1, 16)
        first = reference(.001, 4, 17)
        last = reference(.002, 8, 17)
        simpson = .002/6*(first['initial_pressure']+4*first['pressure']+last['pressure'])
        self.assertLess(np.max(abs(simpson-last['impulse'])), 1.e-12)
        self.assertGreater(np.max(abs(.002*last['pressure']-last['impulse'])), 1.e-8)

    def test_unexplained_startup_pressure_is_rejected(self):
        # A single x mode has no mixed-derivative contribution, so its
        # discrete eigenvalue can be evaluated without using the FFT helper.
        shape = (16, 16, 4)
        dt = .0005
        x = np.arange(shape[0])[:, None, None]
        wave = 2*np.pi/shape[0]
        p = np.broadcast_to(2.e-10*np.sin(wave*x), shape).ravel(order='F')
        volume = 1.1*.9*1.05/np.prod(shape)
        metric = (1+.15**2)/1.1**2
        eigenvalue = -4*volume*metric*shape[0]**2*np.sin(wave/2)**2
        source = dict(n_cell=shape, dt=dt, initial_net_flux=dt*eigenvalue*p,
                      series=[dict(P=p)])
        fields = {'step0_P': np.zeros(p.size)}
        for d in range(3):
            fields[f'initial_Ucont_{d}'] = np.zeros(p.size+p.size//shape[d])
        measured = startup_defect(source, dict(fields=fields))
        self.assertLess(measured['residual_rms'], 1.e-23)
        fields['step0_P'] = .1*p
        with self.assertRaisesRegex(RuntimeError, 'unexplained first pressure'):
            startup_defect(source, dict(fields=fields))

    def test_sampling_rejects_wrong_time_and_gauge(self):
        p = [1., -1.]*4
        rows = [dict(P=p, Phi=[0.]*8 if k else p, pressure_time=k*.001,
                     velocity_time=(k+1)*.001, Ucat=[float(k)]*24) for k in range(3)]
        data = dict(schema='avwis-pressure-increment-v1', status='PASS', n_cell=[2]*3,
                    ranks=1, Ucat_layout='component-major, x fastest', dt=.001, steps=3,
                    update_error=0., momentum_drift=0., max_divergence=0., series=rows,
                    max_full_relative_residual=0., startup_projection=dict(control=True, accepted_rhs_linf=0.))
        fields = read_fields(data, 2, 2, 1)
        np.testing.assert_array_equal(fields['velocity'], np.ones(24))
        rows[-1]['pressure_time'] = .003
        with self.assertRaisesRegex(RuntimeError, 'time layer'):
            read_fields(data, 2, 2, 1)
        rows[-1].update(pressure_time=.002, P=[2., 0.]*4, Phi=[1.]*8)
        with self.assertRaisesRegex(RuntimeError, 'pressure datum'):
            read_fields(data, 2, 2, 1)


if __name__ == '__main__':
    unittest.main()
