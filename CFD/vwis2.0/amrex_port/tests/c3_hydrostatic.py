"""Check C3 pressure semantics against a hydrostatic Fourier mode."""
import argparse
import json
import math
from pathlib import Path
import tempfile

from audit_process import run_logged


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sample(args, work, n, dt, steps=1):
    width = 8
    path = work / f'balance-{n}-{dt}.json'
    command = [str(args.exe.resolve()), str(args.input.resolve()),
               'avwis.hydrostatic_reference=1', f'avwis.run_steps={steps}',
               'avwis.mapping.scale=1 1 1', 'avwis.mapping.stretch=0 0 0',
               f'avwis.n_cell={width} {width} {n}', f'avwis.dt={dt}', f'avwis.metadata_file={path}']
    plot = work / 'pressure'
    if n == 32 and steps == 128:
        command.append(f'avwis.c3_pressure_plot={plot}')
    code, output, expired = run_logged(command, path.with_suffix('.log'), 90, cwd=work)
    require(code == 0 and not expired, output[-1500:])
    if n == 32 and steps == 128:
        header = (plot/'Header').read_text().splitlines()
        require(header[1:8] == ['5', 'pressure_estimate_phi', 'accumulated_correction',
                                'physical_x', 'physical_y', 'physical_z', '3'], 'plot schema')
        require(abs(float(header[8])-steps*dt) < 1e-13, 'plot time')
    data = json.loads(path.read_text())
    plane = width**2
    cells = plane*n
    sizes = dict(old=cells, P=cells, Phi=cells, Ucat=3*cells, Fz=cells+plane)
    for key, size in sizes.items():
        require(len(data[key]) == size and all(map(math.isfinite, data[key])), key)
    # Average the two cell forces onto each face, then invert the
    # staggered gradient. Its response relative to p is theta*cot(theta).
    theta = math.pi/n
    response = theta/math.tan(theta)
    if steps > 1:
        amplitude = 1+steps*dt
        exact = [amplitude*math.sin((2*(i//plane)+1)*theta) for i in range(cells)]

        def rms(field, scale=1):
            return math.sqrt(math.fsum((x-scale*y)**2 for x, y in zip(field, exact))/cells)

        # In the zero-dt limit the cell gradient must balance f. Its
        # centered symbol sin(2 theta)/h differs from the face gradient.
        limit = 2*theta/math.sin(2*theta)
        velocity = max(map(abs, data['Ucat']))
        defect = rms(data['Phi'], limit)
        print(f'nz={n} steps={steps} maxU={velocity} P error={rms(data["P"])} '
              f'Phi error={rms(data["Phi"])} Phi fixed-grid error={defect}')
        return velocity, defect, rms(data["Phi"])
    errors = []
    for i, (old, p, phi) in enumerate(zip(data['old'], data['P'], data['Phi'])):
        angle = (2*(i//plane)+1)*theta
        exact = math.sin(angle)
        require(abs(old-0.25*math.cos(angle)) < 1e-13, 'old pressure mode')
        require(abs(p-old-phi) < 1e-14, 'P must accumulate Phi')
        require(abs(phi-response*exact) < 1e-10, 'discrete hydrostatic pressure')
        expected = dt*2*math.pi*math.sin(theta)**2*math.cos(angle)
        require(abs(data['Ucat'][2*cells+i]-expected) < 1e-12, 'cell gradient mismatch')
        errors.append(phi-exact)
    require(max(map(abs, data['Fz'])) < 1e-12, 'nonzero vertical face flux')
    rms = math.sqrt(math.fsum(x*x for x in errors)/cells)
    print(f'nz={n} dt={dt} Phi RMS={rms} max cell velocity={max(map(abs, data["Ucat"]))}')
    return rms


def audit(args, work):
    errors = [sample(args, work, n, 0.00025) for n in (8, 16, 32)]
    repeat = sample(args, work, 16, 0.000125)
    require(abs(repeat-errors[1]) < 1e-11, 'incorrect dt scaling')
    orders = [math.log2(a/b) for a, b in zip(errors, errors[1:])]
    print('C3 hydrostatic Phi spatial orders', orders)
    require(all(1.9 <= p <= 2.1 for p in orders), 'hydrostatic spatial order')
    runs = [sample(args, work, 16, 0.008/n, n) for n in (8, 16, 32)]
    for index, name in enumerate(('cell velocity', 'fixed-grid Phi')):
        errors = [run[index] for run in runs]
        require(min(errors) > 1e-14, f'{name} unresolved')
        orders = [math.log2(a/b) for a, b in zip(errors, errors[1:])]
        print(name, 'time orders', orders)
        require(all(0.9 <= p <= 1.1 for p in orders), f'{name} time order')
    # Match Euler's temporal error to the O(h^2) spatial error.
    joint = [sample(args, work, 8, 0.001, 8), runs[-1],
             sample(args, work, 32, 0.008/128, 128)]
    errors = [run[2] for run in joint]
    orders = [math.log2(a/b) for a, b in zip(errors, errors[1:])]
    print('Phi vs continuum, dt proportional to dz squared', orders)
    require(all(1.85 <= p <= 2.15 for p in orders), 'joint refinement order')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as work:
        audit(parser.parse_args(), Path(work))
