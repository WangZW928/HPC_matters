"""Fixed-grid velocity self-convergence of the projected MAC RK3 integrator."""
import argparse
import math
from pathlib import Path
import tempfile

from turbulent_channel_audit import load, require, run
from turbulent_channel_mpi import read_checkpoint


def advance(exe, work, steps):
    dt = 0.016/steps
    nx, ny, nz = 13, 16, 11
    run(exe, work, f'nx={nx}', f'ny={ny}', f'nz={nz}', f'steps={steps}',
        f'dt={dt:.17g}', 'seed=42', 'sample_interval=0', 'integrate_budget=0',
        f'report={steps}.json', f'checkpoint={steps}.chk')
    report = load(work/f'{steps}.json')
    require(report['guard_passed'] and report['max_abs_divergence'] < 1e-10,
            'stability/divergence failed')
    require(report['dt'] == dt and report['time'] == 0.016 and report['seed'] == 42,
            'incorrect RK3 time or seed')
    header, data = read_checkpoint(work/f'{steps}.chk')
    require(header[2:5] == (nx, ny, nz) and header[10] == dt and header[-5] == steps
            and header[-2] == 3*(nx+2)*(ny+2)*(nz+2), 'unexpected checkpoint')
    # Omit halos and repeated periodic faces. The omitted top-wall normal is zero.
    velocity = [data[((c*(nz+2)+k)*(ny+2)+j)*(nx+2)+i]
                for c in range(3) for k in range(1,nz+1)
                for j in range(1,ny+1) for i in range(1,nx+1)]
    require(all(map(math.isfinite, velocity)), 'nonfinite MAC velocity')
    return velocity


def audit(exe, work):
    fields = [advance(exe, work, n) for n in (8, 16, 32, 64)]
    errors = [math.sqrt(math.fsum((x-y)**2 for x,y in zip(a,b))/len(a))
              for a,b in zip(fields,fields[1:])]
    require(min(errors) > 1e-13, f'insufficient velocity signal: {errors}')
    orders = [math.log2(a/b) for a,b in zip(errors,errors[1:])]
    print(f'RK3 velocity RMS differences {errors}, orders {orders}')
    require(all(2.8 <= p <= 3.2 for p in orders), 'RK3 velocity order outside range')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
        audit(args.exe.resolve(), Path(directory))
