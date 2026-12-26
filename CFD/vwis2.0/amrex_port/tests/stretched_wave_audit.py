#!/usr/bin/env python3
"""Reconstruct the stretched shear pressure-wave diagnostics from the final fields."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from audit_process import run_logged
from pressure_increment_audit import require


SCALE = (1.1, .9, 1.05)
STRETCH = (.2, -.15, .1)
SHEAR = .15
DT = .000125
ERRORS = ('velocity_l2', 'pressure_l2', 'pressure_gradient_l2', 'momentum_balance_l2',
          'x_normal', 'y_normal')


def axis_grid(n, d):
    xi = np.linspace(0., 1., n+1)
    nodes = SCALE[d]*(xi+STRETCH[d]*np.sin(2*np.pi*xi)/(2*np.pi))
    edges = nodes.reshape(tuple(-1 if i == 2-d else 1 for i in range(3)))
    low = edges.take(range(n), axis=2-d)
    widths = np.diff(edges, axis=2-d)
    return low, low+.5*widths, widths


def close(a, b, label):
    require(np.allclose(a, b, atol=2.e-12, rtol=2.e-11), label)


def inspect(path, shape, dt, steps, ranks):
    data = json.loads((path/'wave.json').read_text())
    require(data['status'] == 'COMPLETED' and data['steps'] == len(data['series']) == steps
            and data['ranks'] == ranks and data['n_cell'] == shape and data['dt'] == dt
            and data['mapping_type'] == 'analytic_shear' and data['epsilon'] == SHEAR
            and data['pressure_solver'] == 'deferred_nonorthogonal'
            and tuple(data['stretch']) == STRETCH and data['viscosity'] == .01, 'wave setup')
    checks = {}
    for key, limit in (('uniform_error', 1.e-12), ('uniform_divergence', 1.e-10),
                       ('transfer_error', 1.e-12), ('initial_divergence', 1.e-10),
                       ('max_divergence', 1.e-9), ('max_full_relative_residual', 1.e-9)):
        require(0 <= data[key] < limit, key)
        checks[key] = data[key]
    for i, row in enumerate(data['series']):
        require(row['step'] == i+1 and abs(row['pressure_mean']) < 1.e-11, 'step or gauge')
        close([row['pressure_time'], row['velocity_time']], [i*dt, (i+1)*dt], 'time levels')

    raw = np.loadtxt(path/'fields.csv', delimiter=',', skiprows=1)
    require(raw.shape == (np.prod(shape), 12) and np.isfinite(raw).all(), 'field shape or values')
    cols = raw.T.reshape((12, *shape[::-1]))
    require(np.array_equal(cols[:3][::-1], np.indices(shape[::-1])), 'cell coverage')
    x0, x, dx = axis_grid(shape[0], 0)
    y0, y, dy = axis_grid(shape[1], 1)
    _, z, dz = axis_grid(shape[2], 2)
    for field, coord in zip(cols[3:6], (x+SHEAR*y, y, z)):
        close(field, coord, 'physical center')
    vol = dx*dy*dz

    def norm2(a):
        return float(np.sqrt(np.sum(vol*a*a)/vol.sum()))

    p = cols[9]
    t = (steps-1)*dt
    pa = .2*np.exp(-t)
    kx = 2*np.pi/SCALE[0]
    ky = 2*np.pi/SCALE[1]-SHEAR*kx
    k = np.hypot(kx, ky)
    close(data['wave_vector'], [kx, ky, 0], 'wave vector')
    phase = kx*cols[3]+ky*cols[4]
    exact = pa*np.cos(phase)
    close(cols[11], exact, 'analytical pressure')
    ua = .25*np.exp(-.01*k*k*steps*dt)*np.sin(phase)/k
    ux = np.array([ky*ua, -kx*ua, np.zeros_like(ua)])
    gx, gy, gz = [(.5/width)*(np.roll(p, -1, d)-np.roll(p, 1, d))
                  for d, width in enumerate((dz, dy, dx))][::-1]
    diff_grad = np.array([gx+pa*kx*np.sin(phase), gy-SHEAR*gx+pa*ky*np.sin(phase), gz])
    result = dict(n_cell=shape, velocity_l2=norm2(cols[6:9]-ux), pressure_l2=norm2(p-exact),
                  pressure_gradient_l2=norm2(diff_grad), momentum_balance_l2=row['momentum_balance_l2'],
                  **checks)
    for key in ERRORS[:3]:
        close(result[key], row[key], key)

    # Each cell owns its low face. Use the physical face integral, including
    # the cross derivative on the sheared grid, before normalizing by area.
    def jump(d, width):
        return 2*(p-np.roll(p, 1, d))/(width+np.roll(width, 1, d))

    numerical = (
        ((1+SHEAR**2)*jump(2, dx)-.5*SHEAR*(gy+np.roll(gy, 1, 2)))*dy*dz,
        (jump(1, dy)-.5*SHEAR*(gx+np.roll(gx, 1, 1)))*dx*dz, jump(0, dz)*dx*dy)
    reference = (
        -pa*(kx-SHEAR*ky)*dy*dz*np.sinc(dy/SCALE[1])*np.sin(2*np.pi*(x0/SCALE[0]+y/SCALE[1])),
        -pa*ky*dx*dz*np.sinc(dx/SCALE[0])*np.sin(2*np.pi*(x/SCALE[0]+y0/SCALE[1])), 0.)
    areas = (np.hypot(1., SHEAR)*dy*dz, dx*dz, dx*dy)
    faces = data['final_face_gradient']
    close(faces['pressure_time'], t, 'face time')
    require(len(faces['directions']) == 3, 'missing face direction')
    for d, face in enumerate(faces['directions']):
        require(face['direction'] == d and face['unique_faces'] == p.size, 'face count')
        close(face['mean_area'], np.mean(areas[d]), 'area')
        flux, ref = numerical[d], reference[d]
        for key, values in (('reference_flux_l2', ref), ('numerical_flux_l2', flux),
                            ('flux_error_l2', flux-ref),
                            ('normal_gradient_error_l2', (flux-ref)/areas[d])):
            error = float(np.sqrt(np.mean(values**2)))
            close(face[key], error, f'face {d} {key}')
        result['xyz'[d]+'_normal'] = error
    require(result['z_normal'] < 1.e-10, 'spurious z gradient')
    return result, p, vol


def run(args, root, n, half=False):
    path = root/(str(n)+('-half' if half else ''))
    path.mkdir()
    dt, steps = (DT/2, 7) if half else (DT, 4)
    shape = [n, n, max(4, n//4)]
    cmd = [] if args.ranks == 1 else [args.mpi_exec, '-n', str(args.ranks)]
    cmd += [str(args.exe.resolve()), str(args.input.resolve()), 'avwis.n_cell='+' '.join(map(str, shape)),
            f'avwis.max_grid_size={min(n//2, 16)}', f'avwis.dt={dt:.17g}',
            f'avwis.final_time={steps*dt:.17g}', 'avwis.metadata_file=wave.json',
            'avwis.field_file=fields.csv']
    (path/'argv.json').write_text(json.dumps(cmd))
    code, _, timeout = run_logged(cmd, path/'run.log', 240, cwd=path)
    require(not timeout and code == 0, f'wave run failed, see {path}')
    return inspect(path, shape, dt, steps, args.ranks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('exe', 'input', 'work'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--ranks', type=int, choices=(1, 4), default=1)
    parser.add_argument('--mpi-exec', default='mpiexec')
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=args.work, prefix='stretched-')).resolve()
    rows = []
    for n in ([8, 16, 32, 64] if args.full else [8, 16, 32]):
        row, p, vol = run(args, root, n)
        if rows:
            orders = {key: float(np.log2(rows[-1][key]/row[key])) for key in ERRORS}
            require(all(1.7 < value < 2.3 for value in orders.values()), f'n={n}, {orders}')
            row['orders'] = orders
        rows.append(row)
    # Seven half steps put P at 3*DT again. Velocity has a different end time.
    half, ph, _ = run(args, root, n, True)
    delta = float(np.sqrt(np.sum(vol*(ph-p)**2)/vol.sum()))
    require(delta < .1*row['pressure_l2'], 'time dependence contaminates pressure refinement')
    report = dict(status='PASS', ranks=args.ranks, levels=rows, half=half, pressure_dt_delta=delta)
    (root/'audit.json').write_text(json.dumps(report, allow_nan=False, indent=2)+'\n')
    print(root, row['orders'], delta)


if __name__ == '__main__':
    main()
