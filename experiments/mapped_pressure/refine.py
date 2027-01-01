"""Compare both signs of the affine shear at fixed physical lengths."""
import math
from pathlib import Path
import subprocess
import sys


def expected_errors(n, s):
    # For a single Fourier mode the divergence of the recovered gradient
    # must equal the divergence of the continuum gradient sampled at faces.
    h = math.pi/n
    k, m = 2*math.pi/1.1, 2*math.pi/.9
    r, c = math.sin(h)/h, math.cos(h)**2
    diagonal = (1+s*s)*k*k+m*m
    ratio = (diagonal-2*s*k*m)/(diagonal-2*s*c*k*m)
    dx = (1+s*s)*k*(1-ratio)-s*m*(1-c*ratio)
    dy = m*(1-ratio)-s*k*(1-c*ratio)
    return abs(ratio/r-1), math.cos(h)*max(abs(dx), abs(dy))


def check(command, n, slope, ranks):
    run = subprocess.run([*command, "--check", str(Path(__file__).with_name("inputs")),
                          f"avwis.n_cell={n} {n} 4", "avwis.max_grid_size=16",
                          f"avwis.shear={slope}"], text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=180)
    print(run.stdout, flush=True)
    run.check_returncode()
    row, = [line for line in run.stdout.splitlines() if line.startswith("AVWiS check ")]
    fields = dict(pair.split("=", 1) for pair in row.split()[2:])
    if (fields["app"] != "mapped_pressure" or int(fields["nx"]) != n or int(fields["ranks"]) != ranks
            or float(fields["shear"]) != slope or not 0 < int(fields["iterations"]) <= 200
            or not 0 <= float(fields["residual"]) <= 1.e-12):
        raise ValueError(fields)
    errors = [float(fields[name]) for name in ("wave_pressure", "wave_gradient")]
    expected = expected_errors(n, slope)
    if not all(abs(e-target) <= tol for e, target, tol in zip(errors, expected, (5.e-11, 5.e-10))):
        raise ValueError((fields, expected))
    return errors


def main(command, ranks):
    previous = None
    for n in (16, 32, 64):
        samples = [check(command, n, shear, ranks) for shear in (.15, -.15)]
        if not all(math.isfinite(e) and e > 0 for pair in samples for e in pair):
            raise ValueError(samples)
        worst = list(map(max, zip(*samples)))
        if previous is not None:
            orders = [math.log2(a/b) for a, b in zip(previous, worst)]
            print(n, "two-sign max orders (pressure, face gradient)", orders)
            if min(orders) < 1.9:
                raise ValueError(orders)
        previous = worst
    check(command, 16, 0., ranks)


if __name__ == "__main__":
    main(sys.argv[2:], int(sys.argv[1]))
