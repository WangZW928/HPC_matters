#!/usr/bin/env python3
"""Fixed-grid temporal convergence for the unforced nonlinear mapped flow."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from coupled_pressure_reference import initial_face, laplacian, reconstruct, reference, rhs, volume
from pressure_increment_audit import require, run


TIME = 0.002
GRID = (16, 16, 4)
FACTORS = (1, 2, 4, 8)
TIME_TOL = 1e-16


def field(values, count):
    result = np.asarray(values, dtype=float).ravel()
    require(result.shape == (count,) and np.isfinite(result).all(), 'full finite field')
    return result


def rms(values):
    return float(np.sqrt(np.mean(values * values)))


def sample(report, factor, ranks):
    cells = int(np.prod(GRID))
    steps_to_sample = 4 * factor
    dt = TIME / steps_to_sample
    require(report['status'] == 'PASS' and report['schema'] == 'avwis-pressure-increment-v1',
            'incremental pressure diagnostics')
    require(report['ranks'] == ranks, 'actual MPI process count')
    require(tuple(report['n_cell']) == GRID and report['Ucat_layout'] == 'component-major, x fastest',
            'fixed grid and snapshot layout')
    require(report['steps'] == len(report['series']) == steps_to_sample + 1 and
            abs(report['dt'] - dt) <= TIME_TOL, 'fixed time-step schedule')
    require(report['update_error'] == 0 and 0 <= report['momentum_drift'] <= 1e-12 and
            0 <= report['max_divergence'] <= 1e-10 and 0 <= report['max_full_relative_residual'] <= 1e-11,
            'pressure update, momentum, divergence and full residual gates')
    require(all(report[key] is True for key in (
        'first_step_P_equals_Phi', 'standalone_replay_rejected',
        'failed_advance_all_state_exact', 'retry_commits_once', 'zero_update_idempotent',
    )), 'pressure lifecycle gates')
    previous_p = np.zeros(cells)
    impulse = np.zeros(cells)
    for n, snapshot in enumerate(report['series']):
        require(abs(snapshot['pressure_time'] - n * dt) <= TIME_TOL and
                abs(snapshot['velocity_time'] - (n + 1) * dt) <= TIME_TOL, 'Euler time layer mismatch')
        p = field(snapshot['P'], cells)
        phi = field(snapshot['Phi'], cells)
        field(snapshot['Ucat'], 3 * cells)
        require(np.array_equal(previous_p + phi, p), 'exact pressure recurrence')
        require(abs(float(np.mean(p))) <= 1e-12, 'zero-mean pressure gauge')
        # P belongs to the start of this Euler step. The additional sample
        # at T measures endpoint pressure, outside the quadrature interval.
        if n < steps_to_sample:
            impulse += dt * p
        previous_p = p

    pressure = report['series'][steps_to_sample]
    velocity = report['series'][steps_to_sample - 1]
    require(abs(pressure['pressure_time'] - TIME) <= TIME_TOL and
            abs(velocity['velocity_time'] - TIME) <= TIME_TOL, 'comparison time mismatch')
    initial_p = field(report['series'][0]['P'], cells)
    p = field(pressure['P'], cells)
    u = field(velocity['Ucat'], 3 * cells)
    initial_u = field(report['initial_Ucat'], 3 * cells)
    require(rms(p - initial_p) > 1e-6 and rms(u - initial_u) > 1e-6,
            'unforced pressure and velocity must both evolve')
    return {'P': p, 'Ucat': u, 'initial_Ucat': initial_u, 'pressure_impulse': impulse}


def first_step_pressure_diagnostics(report):
    net_flux = field(report['initial_net_flux'], int(np.prod(GRID))).reshape(GRID, order='F')
    max_divergence = float(np.max(np.abs(net_flux))) / volume
    require(max_divergence <= 1e-10, 'initial projected face divergence')

    # The first pressure solves (N G) P = N(F0) / dt + N(acceleration).
    # Evaluate the zero-mean contribution of the initial projection residual.
    pressure_hat = np.fft.fftn(net_flux) / (laplacian * report['dt'])
    pressure_hat[0, 0, 0] = 0
    prediction = np.fft.ifftn(pressure_hat).real.ravel(order='F')
    initial_pressure = rhs(initial_face())[1].ravel(order='F')
    raw_difference = field(report['series'][0]['P'], initial_pressure.size) - initial_pressure
    raw_error = rms(raw_difference)
    unexplained_error = rms(raw_difference - prediction)
    require(unexplained_error <= max(1e-12, 0.01 * raw_error),
            'unexplained first-step pressure error after initial net-flux prediction')
    return {'initial_max_divergence': max_divergence, 'raw_error_rms': raw_error,
            'initial_net_flux_pressure_rms': rms(prediction),
            'unexplained_error_rms': unexplained_error}


def euler_endpoint(factor):
    steps = 4 * factor
    dt = TIME / steps
    face = initial_face()
    impulse = np.zeros(GRID)
    for _ in range(steps):
        rate, pressure = rhs(face)
        impulse += dt * pressure
        face += dt * rate
    return {'P': rhs(face)[1].transpose(2, 1, 0).ravel(),
            'pressure_impulse': impulse.ravel(order='F'),
            'Ucat': reconstruct(face).transpose(0, 3, 2, 1).ravel()}


def check_euler_endpoint(candidate, expected):
    errors = {}
    for name in ('P', 'Ucat', 'pressure_impulse'):
        error = rms(candidate[name] - expected[name])
        scale = TIME if name == 'pressure_impulse' else 1.
        require(error < scale * 1e-10, f'{name} same-step Euler endpoint mismatch')
        errors[name] = error
    return errors


def convergence(name, candidates, coarse_reference, fine_reference):
    errors = [rms(value - fine_reference) for value in candidates]
    differences = [rms(a - b) for a, b in zip(candidates, candidates[1:])]
    reference_change = rms(fine_reference - coarse_reference)
    require(min(errors + differences) > 1e-11, f'{name} refinement signal floor')
    require(reference_change < 0.01 * min(errors), f'{name} RK4 reference resolution')
    reference_ratios = [a / b for a, b in zip(errors, errors[1:])]
    self_ratios = [a / b for a, b in zip(differences, differences[1:])]
    require(all(1.5 <= ratio <= 2.5 for ratio in reference_ratios + self_ratios),
            f'{name} first-order refinement')
    return {'reference_errors_rms': errors, 'reference_change_rms': reference_change,
            'reference_ratios': reference_ratios, 'successive_differences_rms': differences,
            'self_refinement_ratios': self_ratios}


def rejects(check, reason):
    try:
        check()
    except RuntimeError as error:
        require(str(error) == reason, f'negative control rejected by unexpected gate: {error}')
        return
    raise RuntimeError(f'negative control accepted: {reason}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--mpi-exec')
    parser.add_argument('--ranks', type=int, default=1)
    args = parser.parse_args()
    if args.ranks < 1 or (args.ranks != 1 and not args.mpi_exec):
        parser.error('use --mpi-exec to request more than one rank')
    args.exe = args.exe.resolve()
    args.input = args.input.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    args.work = Path(tempfile.mkdtemp(prefix='run-', dir=args.work.resolve()))
    print(f'Audit work directory {args.work}', flush=True)

    candidates = []
    euler_errors = []
    first_step_diagnostics = []
    for factor in FACTORS:
        report = run(args, f'dt{factor}', TIME / (4 * factor), 4 * factor + 1)
        candidate = sample(report, factor, args.ranks)
        expected = euler_endpoint(factor)
        euler_errors.append(check_euler_endpoint(candidate, expected))
        candidates.append(candidate)
        first_step_diagnostics.append(first_step_pressure_diagnostics(report))
    coarse = reference(TIME, steps=4)
    fine = reference(TIME, steps=8)
    expected_initial = field(fine['initial_Ucat'], 3 * int(np.prod(GRID)))
    for candidate in candidates:
        require(rms(candidate['initial_Ucat'] - expected_initial) <= 1e-10,
                'independent projected initial velocity')

    results = {}
    for name in ('P', 'Ucat', 'pressure_impulse'):
        values = [candidate[name] for candidate in candidates]
        coarse_field = field(coarse[name], values[0].size)
        fine_field = field(fine[name], values[0].size)
        results[name] = convergence(name, values, coarse_field, fine_field)
        rejects(lambda: convergence(name, [values[0]] * len(values), coarse_field, fine_field),
                f'{name} refinement signal floor')

    # Keep the real timestamps and substitute an earlier field for each endpoint.
    # A zero last Phi maintains recurrence when the earlier P is repeated.
    series = report['series']
    endpoint_p, endpoint_phi = series[-1]['P'], series[-1]['Phi']
    series[-1]['P'] = series[-2]['P']
    series[-1]['Phi'] = [0.0] * len(endpoint_p)
    earlier_p = sample(report, FACTORS[-1], args.ranks)
    rejects(lambda: check_euler_endpoint(earlier_p, expected), 'P same-step Euler endpoint mismatch')
    series[-1]['P'], series[-1]['Phi'] = endpoint_p, endpoint_phi

    endpoint_u = series[-2]['Ucat']
    series[-2]['Ucat'] = series[-3]['Ucat']
    earlier_u = sample(report, FACTORS[-1], args.ranks)
    rejects(lambda: check_euler_endpoint(earlier_u, expected), 'Ucat same-step Euler endpoint mismatch')
    series[-2]['Ucat'] = endpoint_u

    # Keep both endpoint fields unchanged but shift the quadrature one step.
    shifted = dict(candidates[-1])
    shifted['pressure_impulse'] = report['dt'] * np.sum(
        [snapshot['P'] for snapshot in series[1:]], axis=0)
    rejects(lambda: check_euler_endpoint(shifted, expected),
            'pressure_impulse same-step Euler endpoint mismatch')

    # Mislabel endpoint pressure with the post-step velocity time.
    report['series'][-1]['pressure_time'] = report['series'][-1]['velocity_time']
    rejects(lambda: sample(report, FACTORS[-1], args.ranks), 'Euler time layer mismatch')

    summary = {'status': 'PASS', 'grid': GRID, 'ranks': args.ranks, 'pressure_time': TIME, 'velocity_time': TIME,
               'time_steps': [TIME / (4 * factor) for factor in FACTORS],
               'pressure_impulse_interval': [0., TIME], 'quadrature': 'Euler left endpoints',
               'fields': results, 'same_step_euler_errors_rms': euler_errors,
               'first_step_pressure_diagnostics': first_step_diagnostics, 'reference': 'independent fixed-grid FFT projection and RK4',
               'negative_controls': ['frozen fields', 'wrong pressure time layer',
                                     'earlier pressure field', 'earlier velocity field', 'right endpoint quadrature'],
               'physical_pressure_time_order': 'NOT_ESTABLISHED'}
    (args.work / 'audit.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
