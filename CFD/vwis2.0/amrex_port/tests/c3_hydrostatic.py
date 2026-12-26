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


def mode_amplitudes(n, dt, steps, viscosity):
    """Independent scalar evolution of the one-dimensional Fourier mode."""
    theta = math.pi/n
    retained = math.sin(theta)**2
    diffusion = 4*viscosity*n*n*retained
    velocity = 0.
    corrections = []
    for step in range(steps):
        # Projected vertical flux is zero, so there is no advective transport.
        predictor = (1-dt*diffusion)*velocity + dt*math.tau*(1+step*dt)
        corrections.append(predictor/(2*n*dt*math.tan(theta)))
        velocity = retained*predictor
    return velocity, corrections[-1], math.fsum(corrections)


def check_mode(data, plane, n, dt, steps, viscosity):
    velocity, phi, accumulated = mode_amplitudes(n, dt, steps, viscosity)
    cells = plane*n
    errors = [0., 0., 0.]
    for i in range(cells):
        angle = math.tau*((i//plane)+0.5)/n
        sine, cosine = math.sin(angle), math.cos(angle)
        require(abs(data['old'][i]-0.25*cosine) < 1e-13, 'old pressure mode')
        errors[0] = max(errors[0], abs(data['Ucat'][2*cells+i]-velocity*cosine))
        errors[1] = max(errors[1], abs(data['Phi'][i]-phi*sine))
        errors[2] = max(errors[2], abs(data['P'][i]-data['old'][i]-accumulated*sine))
    require(max(map(abs, data['Ucat'][:2*cells])) < 1e-12, 'transverse velocity')
    require(max(map(abs, data['Fz'])) < 1e-12, 'nonzero vertical face flux')
    print(f'nz={n} steps={steps} nu={viscosity} mode max errors U/Phi/P={errors}')
    require(errors[0] < 1e-12 and errors[1] < 1e-10 and errors[2] < steps*1e-10,
            'discrete hydrostatic recurrence')


def sample(args, work, n, dt, steps=1, viscosity=0.01):
    width = 8
    path = work / f'balance-{n}-{dt}-{steps}-{viscosity}.json'
    command = [str(args.exe.resolve()), str(args.input.resolve()),
               'avwis.hydrostatic_reference=1', f'avwis.viscosity={viscosity}', f'avwis.run_steps={steps}',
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
    check_mode(data, plane, n, dt, steps, viscosity)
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
        # Remove the seeded field before integrating the projection impulse.
        time = steps*dt
        impulse = [dt*(p-old) for p, old in zip(data['P'], data['old'])]
        integral_error = rms(impulse, limit*time*(1+time/2)/amplitude)
        print(f'nz={n} steps={steps} fixed-grid impulse RMS={integral_error}')
        return velocity, defect, rms(data["Phi"]), integral_error
    errors = []
    for i, (old, p, phi) in enumerate(zip(data['old'], data['P'], data['Phi'])):
        angle = (2*(i//plane)+1)*theta
        exact = math.sin(angle)
        require(abs(p-old-phi) < 1e-14, 'P must accumulate Phi')
        require(abs(phi-response*exact) < 1e-10, 'discrete hydrostatic pressure')
        expected = dt*2*math.pi*math.sin(theta)**2*math.cos(angle)
        require(abs(data['Ucat'][2*cells+i]-expected) < 1e-12, 'cell gradient mismatch')
        errors.append(phi-exact)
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
    # A second diffusivity distinguishes this recurrence from inviscid damping.
    sample(args, work, 8, 0.001, 16, viscosity=0.05)
    for index, name in ((0, 'cell velocity'), (1, 'fixed-grid Phi'), (3, 'fixed-grid impulse')):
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
