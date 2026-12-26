"""Compare periodic M2 flow with a continuum two-phase solution."""
import argparse
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from audit_process import run_logged
from m2_continuum import initial_pressure, reference, sample, sample_stretched, stretched_grid
from pressure_increment_audit import require

TIME = .002
STRETCH = (.2, -.15, .1)
FIELDS = ('initial_pressure', 'pressure', 'velocity', 'impulse')


def rms(x, volume=None):
    if volume is None:
        return float(np.sqrt(np.mean(x*x)))
    fields = x.reshape(-1, volume.size)
    return float(np.sqrt(np.mean((fields*fields) @ volume.ravel())))


def read_fields(report, n, steps, ranks, volume=None):
    dt = TIME/steps
    series = report['series']
    require(report['schema'] == 'avwis-pressure-increment-v1' and report['status'] == 'PASS'
            and report['n_cell'] == [n]*3 and report['ranks'] == ranks
            and report['Ucat_layout'] == 'component-major, x fastest'
            and report['dt'] == dt and report['steps'] == len(series) == steps+1,
            'wrong run or shape')
    require(report['update_error'] == 0 and 0 <= report['momentum_drift'] <= 1.e-12
            and 0 <= report['max_divergence'] <= 1.e-10
            and 0 <= report['max_full_relative_residual'] <= 1.e-11
            and report['startup_projection']['control']
            and 0 <= report['startup_projection']['accepted_rhs_linf'] <= 1.e-8,
            'original solver gates')
    if volume is not None:
        require(tuple(report['stretch']) == STRETCH, 'missing stretch')
        replay = report['startup_projection']
        require(replay['replayed'] == (replay['original_rhs_linf'] > 1.e-8),
                'unexpected startup replay')
        flux = np.asarray(report['initial_net_flux'])
        require(flux.shape == (n**3,) and
                np.max(abs(flux)/(volume.ravel()*1.1*.9*1.05*dt)) <= 1.e-8, 'startup flux')
    previous = np.zeros(n**3)
    impulse = np.zeros_like(previous)
    for k, row in enumerate(series):
        require(abs(row['pressure_time']-k*dt) <= 1.e-16 and
                abs(row['velocity_time']-(k+1)*dt) <= 1.e-16, 'time layer')
        p, phi = np.asarray(row['P']), np.asarray(row['Phi'])
        require(p.shape == phi.shape == previous.shape and np.array_equal(previous+phi, p)
                and abs(np.average(p, weights=None if volume is None else volume.ravel())) <= 1.e-12, 'increment or pressure datum')
        if k < steps:
            impulse += dt*p
        previous = p
    velocity = np.asarray(series[steps-1]['Ucat'])
    require(velocity.shape == (3*n**3,) and np.isfinite(velocity).all(), 'endpoint velocity')
    return dict(initial_pressure=np.asarray(series[0]['P']), pressure=p,
                velocity=velocity, impulse=impulse)


def run(args, root, n, steps, volume=None):
    path = root/f'n{n}-steps{steps}'
    path.mkdir()
    command = (['mpiexec', '-n', str(args.ranks)] if args.ranks > 1 else []) + [
        str(args.exe.resolve()), str(args.input.resolve()), f'avwis.n_cell={n} {n} {n}',
        f'avwis.max_grid_size={min(n//2, 16)}', f'avwis.run_steps={steps+1}',
        f'avwis.dt={TIME/steps:.17g}', 'avwis.pressure_increment_startup_control=1',
        'avwis.metadata_file=fields.json']
    if volume is not None:
        command.append('avwis.mapping.stretch='+' '.join(map(str, STRETCH)))
    (path/'command.json').write_text(json.dumps(command, indent=2)+'\n')
    rc, _, timeout = run_logged(command, path/'run.log', 300, cwd=path)
    require(not timeout and rc == 0, f'run failed, see {path}/run.log')
    with (path/'fields.json').open() as stream:
        data = json.load(stream)
    fields = read_fields(data, n, steps, args.ranks, volume)
    return fields, data['startup_projection']


def compare(args, root):
    # Vary the phase resolution and the reference time step independently.
    fine = reference(TIME, 8, 25)
    controls = [reference(TIME, 8, 17), reference(TIME, 4, 25)]
    grids = [8, 16, 32, 64] if args.full else [8, 16, 32]
    errors, startup = [], []
    time_orders = {}
    for n in grids:
        volume = None
        if args.stretched:
            centers, volume = stretched_grid(n, STRETCH)
            x, y, z = centers
            alpha = math.tau*(x[None, None, :]+y[None, :, None])
            beta = math.tau*(x[None, None, :]-z[:, None, None])
            exact = initial_pressure(alpha, beta)
        else:
            k, j, i = np.ogrid[:n, :n, :n]
            exact = initial_pressure((i+j+1)*math.tau/n, (i-k)*math.tau/n)

        def evaluate(coeff):
            if args.stretched:
                return sample_stretched(coeff, centers).ravel()
            return sample(coeff, n).ravel()

        fields, initial = run(args, root, n, 4, volume)
        startup.append(initial)
        truth = {name: evaluate(fine[name]) for name in FIELDS}
        require(np.max(abs(exact.ravel()-truth['initial_pressure'])) < 1.e-13,
                'initial closed-form pressure')
        errors.append({name: rms(fields[name]-truth[name], volume) for name in FIELDS})
        print(n, errors[-1], flush=True)
        if args.stretched and n == 16:
            # Hold both space and the startup projection fixed across all
            # three dt values. The initial pressure itself has no time error.
            mid, init_mid = run(args, root, n, 8, volume)
            end, init_end = run(args, root, n, 16, volume)
            require(initial['replayed'] == init_mid['replayed'] == init_end['replayed'],
                    'startup strategy changed in time study')
            for key in ('pressure', 'velocity', 'impulse'):
                coarse = rms(fields[key]-mid[key], volume)
                small = rms(mid[key]-end[key], volume)
                time_orders[key] = math.log2(coarse/small)
                require(.85 < time_orders[key] < 1.15, f'{key} explicit Euler time order')
    refined, half_startup = run(args, root, n, 8, volume)
    time_change = {key: rms(refined[key]-fields[key], volume) for key in FIELDS}
    variation = [{key: rms(evaluate(other[key])-truth[key], volume) for key in FIELDS}
                 for other in controls]
    orders = {}
    for key in FIELDS:
        e = [row[key] for row in errors]
        require(min(e) > 0 and max(item[key] for item in variation) < .001*min(e),
                f'{key} reference resolution')
        require(time_change[key] < .1*e[-1], f'{key} time step contamination')
        orders[key] = [math.log2(a/b) for a, b in zip(e, e[1:])]
        require(all(1.7 < p < 2.3 for p in orders[key]), f'{key} spatial refinement')
    scope = 'stretched shear' if args.stretched else 'affine'
    return dict(status='PASS', scope=f'M2 periodic two-phase {scope} flow only', ranks=args.ranks,
                startup=startup, half_startup=half_startup, time_orders_n16=time_orders,
                time=TIME, dt=TIME/4, grids=grids, errors=errors, orders=orders,
                finest_dt_halving_change=time_change, phase_change=variation[0],
                rk4_change=variation[1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--ranks', type=int, choices=(1, 4), default=1)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--stretched', action='store_true')
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    root = Path(tempfile.mkdtemp(prefix='spatial-', dir=args.work.resolve()))
    print(root, flush=True)
    result = compare(args, root)
    (root/'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
