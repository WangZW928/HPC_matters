#!/usr/bin/env python3
"""Audit the incremental-pressure recurrence and cross-contract comparisons.

Report the unequal-startup first step separately from the default checks.
"""
import argparse
import json
import os
import signal
from pathlib import Path
import subprocess
import numpy as np


PRESSURE_RMS_LIMIT = 1.e-10


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def run(args, name, dt, steps, instantaneous=False, startup_control=False, *,
        dump_faces=False, replay=None):
    path = args.work / (name+'.json')
    path.unlink(missing_ok=True)
    command = ([args.mpi_exec, '-n', str(args.ranks)] if args.mpi_exec else []) + [
        str(args.exe), str(args.input), f'avwis.dt={dt:.17g}', f'avwis.run_steps={steps}',
        f'avwis.metadata_file={path}']
    if dump_faces:
        command.append('avwis.dump_initial_faces=1')
    if replay is not None:
        command.append(f'avwis.replay_initial_faces={replay}')
    if startup_control:
        command.append('avwis.pressure_increment_startup_control=1')
    if instantaneous:
        command += ['avwis.pressure_contract=instantaneous_pressure',
                    'avwis.pressure_increment_reference=0', 'avwis.face_authority_reference=1']
    env = dict(os.environ, OMPI_ALLOW_RUN_AS_ROOT='1', OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1')
    (args.work/(name+'-command.json')).write_text(json.dumps(command, indent=2))
    with (args.work/(name+'.log')).open('w') as log:
        result = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            result.wait(timeout=300)
        except subprocess.TimeoutExpired:
            os.killpg(result.pid, signal.SIGTERM)
            try:
                result.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(result.pid, signal.SIGKILL)
                result.wait()
            raise RuntimeError(f'{name} runtime timeout; see saved log')
    require(result.returncode == 0, f'{name} runtime failed; see {args.work/(name+".log")}')
    return json.loads(path.read_text())


def compare_pressures(incremental, instantaneous):
    require(instantaneous['pressure_contract'] == 'instantaneous_pressure'
            and instantaneous['dt'] == incremental['dt']
            and instantaneous['n_cell'] == incremental['n_cell']
            and instantaneous['ranks'] == incremental['ranks']
            and instantaneous['steps'] == incremental['steps'] == 4, 'cross-contract configuration')
    require(len(incremental['series']) == incremental['steps'] and
            incremental['status'] == 'PASS', 'missing accepted pressure steps')
    errors = []
    for n, step in enumerate(incremental['series']):
        p = np.asarray(instantaneous['fields'][f'step{n}_P'])
        phi = np.asarray(instantaneous['fields'][f'step{n}_Phi'])
        require(np.array_equal(p, phi), 'unchanged exact instantaneous P=Phi')
        other = np.asarray(step['P'])
        require(p.shape == other.shape == (int(np.prod(incremental['n_cell'])),),
                'pressure field shape')
        delta = p - other
        require(np.isfinite(delta).all(), 'nonfinite cross-contract comparison')
        errors.append(float(np.sqrt(np.mean(delta*delta))))
    return errors


def startup_defect(source, instantaneous):
    """Predict the first pressure difference from the two initial net fluxes."""
    from coupled_pressure_reference import divergence, laplacian, shape

    require(tuple(source['n_cell']) == shape, 'M2 affine FFT grid')
    raw = np.asarray(source['initial_net_flux']).reshape(shape, order='F')
    faces = []
    for d in range(3):
        extent = list(shape)
        extent[d] += 1
        values = instantaneous['fields'][f'initial_Ucont_{d}']
        face = np.asarray(values).reshape(extent, order='F')
        require(np.array_equal(face.take(0, axis=d), face.take(-1, axis=d)),
                'periodic startup face')
        faces.append(face.take(range(shape[d]), axis=d))
    source_difference = raw-divergence(faces)
    spectrum = np.fft.fftn(source_difference)/(source['dt']*laplacian)
    spectrum[0, 0, 0] = 0.
    prediction = np.fft.ifftn(spectrum).real.ravel(order='F')
    observed = np.asarray(source['series'][0]['P'])-instantaneous['fields']['step0_P']
    residual = float(np.sqrt(np.mean((observed-prediction)**2)))
    require(residual < 1.e-12, 'unexplained first pressure difference')
    return dict(predicted_rms=float(np.sqrt(np.mean(prediction**2))), residual_rms=residual)


def same_faces(args, source):
    fixture = args.work/'initial_faces.txt'
    keys = [f'initial_Ucont_{d}' for d in range(3)]
    fixture.write_text(''.join(f'{value:.17g}\n' for key in keys for value in source[key]))
    replay = run(args, 'instantaneous-replay', source['dt'], source['steps'], True, replay=fixture)
    require(replay['replayed_faces'], 'missing face replay')
    for key in keys+['initial_Ucat']:
        require(replay['fields'][key] == source[key], f'replay changed {key}')
    return compare_pressures(source, replay)


def pressure_comparison_gates(raw, budget, matched):
    require(len(raw) == len(budget) == len(matched) == 4, 'incomplete pressure comparison')
    raw_first_ok = 0 <= raw[0] <= PRESSURE_RMS_LIMIT
    raw_later_ok = all(0 <= rms <= PRESSURE_RMS_LIMIT for rms in raw[1:])
    budget_ok = all(0 <= rms <= PRESSURE_RMS_LIMIT for rms in budget)
    matched_ok = all(0 <= rms <= PRESSURE_RMS_LIMIT for rms in matched)
    default_ok = raw_later_ok and budget_ok and matched_ok

    def gate(passed):
        return 'PASS' if passed else 'BLOCKED'

    status = gate(raw_first_ok) if default_ok else 'FAIL'
    return {'status': status,
            'default_gate': gate(default_ok),
            'unequal_startup_gate': gate(raw_first_ok and raw_later_ok),
            'raw_first_step_gate': gate(raw_first_ok),
            'raw_later_steps_gate': gate(raw_later_ok),
            'budget_controlled_gate': gate(budget_ok),
            'same_faces_gate': gate(matched_ok)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--mpi-exec')
    parser.add_argument('--ranks', type=int, default=4)
    parser.add_argument('--require-raw-startup-agreement', action='store_true',
                        help='Also require the original first-step pressure RMS to meet the same limit')
    args = parser.parse_args(argv)
    args.exe = args.exe.resolve(); args.input = args.input.resolve(); args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    summary = args.work/'audit.json'
    summary.unlink(missing_ok=True)
    series = [run(args, f'dt{factor}', .0005/factor, 4*factor, dump_faces=(factor == 1))
              for factor in (1, 2, 4)]
    final_p, final_phi = [], []
    for v in series:
        require(v['status'] == 'PASS' and v['schema'] == 'avwis-pressure-increment-v1', 'schema/status')
        require(v['update_error'] == 0 and v['momentum_drift'] <= 1e-12 and
                v['max_divergence'] <= 1e-10 and v['max_full_relative_residual'] <= 1e-11,
                'original conservation/projection gates')
        require(all(v[k] for k in ('first_step_P_equals_Phi', 'standalone_replay_rejected',
                                  'failed_advance_all_state_exact', 'retry_commits_once', 'zero_update_idempotent')), 'state lifecycle')
        previous = np.zeros_like(v['series'][0]['P'])
        for step in v['series']:
            p = np.asarray(step['P']); phi = np.asarray(step['Phi'])
            require(np.isfinite(p).all() and np.isfinite(phi).all(), 'finite P/Phi')
            require(np.array_equal(previous+phi, p), 'independent exact once pressure recurrence')
            previous = p
        require(np.array_equal(v['series'][0]['P'], v['series'][0]['Phi']), 'P^0=0 first-step semantics')
        final_p.append(np.asarray(v['series'][-1]['P']))
        final_phi.append(np.asarray(v['series'][-1]['Phi']))
    rms = lambda x: float(np.sqrt(np.mean(x*x)))
    p_differences = [rms(final_p[n]-final_p[n+1]) for n in (0, 1)]
    phi_norms = [rms(x) for x in final_phi]
    require(p_differences[0] > 0 and p_differences[1] > 0, 'nontrivial pressure time refinement')
    p_ratio = p_differences[0]/p_differences[1]
    phi_ratios = [phi_norms[n]/phi_norms[n+1] for n in (0, 1)]
    require(1.5 <= p_ratio <= 2.5 and all(1.5 <= r <= 2.5 for r in phi_ratios),
            'fixed-T discrete P refinement and O(dt) last increment')
    old = run(args, 'instantaneous', .0005, 4, True)
    require(not old['replayed_faces'], 'expected independent startup')
    # The instantaneous fixture refines its startup flux a second time.
    # Preserve the unequal-startup result, including any historical failure.
    raw = compare_pressures(series[0], old)
    defect = startup_defect(series[0], old)
    controlled = run(args, 'budget', .0005, 4, startup_control=True)
    startup = controlled['startup_projection']
    require(startup['control'] and startup['accepted_rhs_linf'] <= 1.e-8
            and startup['original_rhs_linf'] == series[0]['startup_projection']['original_rhs_linf'],
            'independent startup budget')
    comparisons = compare_pressures(controlled, old)
    matched = same_faces(args, series[0])
    # Only the first RHS contains the unequal projection defects divided
    # by dt. Preserve the original limit for all comparisons.
    gates = pressure_comparison_gates(raw, comparisons, matched)
    report = {**gates, 'final_time': .002,
              'discrete_pressure_time_gate': 'PASS', 'pressure_difference_rms': p_differences,
              'pressure_refinement_ratio': p_ratio, 'final_P_rms': [rms(x) for x in final_p],
              'final_Phi_rms': phi_norms, 'Phi_refinement_ratios': phi_ratios,
              'instantaneous_comparison_rms': raw, 'startup_prediction': defect,
              'pressure_rms_limit': PRESSURE_RMS_LIMIT,
              'budget_controlled_rms': comparisons, 'same_faces_rms': matched,
              'physical_pressure_convergence': 'NOT_TESTED',
              'historical_pressure_backend_gate': 'BLOCKED',
              'model': 'face multiplier; explicit Euler old-P predictor, alpha=1'}
    summary.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    require(gates['default_gate'] == 'PASS', 'independent budget or identical face multiplier mismatch')
    if args.require_raw_startup_agreement:
        require(gates['raw_first_step_gate'] == 'PASS',
                'original first-step pressure RMS exceeds the unequal-startup limit')


if __name__ == '__main__':
    main()
