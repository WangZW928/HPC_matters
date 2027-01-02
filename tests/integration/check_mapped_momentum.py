"""Refine a solenoidal plane wave on warped periodic nodes and affine shear."""
from array import array
import math
from pathlib import Path
import struct
import sys
import tempfile

from process_check import run_checked

REJECTION = "mapped momentum requires one periodic level"


def warp(file, n):
    # Periodic perturbations of all three coordinates. Opposite faces differ
    # by exact unit translations, including on each edge of the domain.
    sine = [math.sin(math.tau*(i % n)/n) for i in range(n+1)]
    cosine = [math.cos(math.tau*(i % n)/n) for i in range(n+1)]
    with file.open("wb") as f:
        f.write(struct.pack("=4i", 1, n+1, n+1, n+1))
        for d, scale in enumerate((.025, -.03, .02)):
            values = array("d")
            for k in range(n+1):
                for j in range(n+1):
                    for i in range(n+1):
                        p = (i, j, k)
                        values.append(p[d]/n + scale*sine[p[(d+1) % 3]]*cosine[p[(d+2) % 3]])
            values.tofile(f)


def check(cmd, path, ranks, n, box, shear, reject=False):
    grid = path/"grid.dat"
    inputs = path/"inputs"
    mode = "analytic" if shear else "binary"
    geometry = f"avwis.shear = {shear}" if shear else f"avwis.grid_file = {grid}"
    if not shear:
        warp(grid, n)
    inputs.write_text(f"avwis.n_cell = {n} {n} {n}\n"
                      f"avwis.max_grid_size = {box}\n"
                      f"avwis.periodic = 1 {int(not reject)} 1\n"
                      f"avwis.grid_format = {mode}\n{geometry}\n")
    p = run_checked([*cmd, "--check", str(inputs)], timeout=240, rejection=REJECTION if reject else None)
    print(p.stdout, flush=True)
    if reject:
        return
    p.check_returncode()
    line, = [s for s in p.stdout.splitlines() if s.startswith("AVWiS check ")]
    row = dict(item.split("=", 1) for item in line.split()[2:])
    if (len(row) != len(line.split()[2:]) or row["app"] != "mapped_momentum"
            or row["precision"] != "fp64" or row["backend"] not in ("serial", "mpi", "cuda")
            or int(row["ranks"]) != ranks or int(row["nx"]) != n
            or row["grid"] != mode or float(row["shear"]) != shear
            or not 0 <= float(row["divergence"]) < 1.e-10
            or not 0 <= float(row["free"]) < 1.e-10 or not 0 <= float(row["net"]) < 1.e-11):
        raise ValueError(row)
    return [float(row[key]) for key in ("advection", "diffusion", "face")]


def inlet(cmd, path, n, slope, pressure):
    grid = path/"inlet.dat"
    with grid.open("wb") as f:
        f.write(struct.pack("=4i", 1, n+1, n+1, n+1))
        for d in range(3):
            array("d", ((i/n, (j+k*slope)/n, k/n)[d]
                        for k in range(n+1) for j in range(n+1) for i in range(n+1))).tofile(f)
    cfg = path/"inlet"
    outlet = "pressure\navwis.bc.zhi.pressure = 0" if pressure else "balance"
    cfg.write_text(f"""avwis.n_cell = {n} {n} {n}
avwis.max_grid_size = 4
avwis.grid_file = {grid}
avwis.grid_format = binary
avwis.periodic = 1 0 0
avwis.bc.ylo = wall
avwis.bc.yhi = wall
avwis.bc.zlo = inlet
avwis.bc.zlo.velocity = 0 0 1
avwis.bc.zhi = {outlet}
avwis.run.inlet = parabolic
avwis.run.initial = poiseuille
avwis.run.dt = .001
avwis.run.nu = .01
avwis.run.steps = 1
""")
    p = run_checked([*cmd, "--check", str(cfg)], timeout=120)
    print(p.stdout, flush=True)
    p.check_returncode()
    line, = [s for s in p.stdout.splitlines() if s.startswith("AVWiS check ")]
    terms = dict(token.split("=", 1) for token in line.split() if "=" in token)
    if not all(0 <= float(terms[key]) < 1e-11 for key in ("channel_diffusion", "inlet_halo")):
        raise ValueError(line)


def study(cmd, ranks, path, debug=False):
    for n in (8, 16):
        for slope in (-.125, 0., .125):
            for pressure in (False, True):
                inlet(cmd, path, n, slope, pressure)
    sizes = (16, 20, 24) if debug else (16, 32, 64)
    for shear in (0., .25):
        previous = None
        for n in sizes:
            errors = check(cmd, path, ranks, n, 8 if debug else 16, shear)
            if not all(math.isfinite(e) and e > 0 for e in errors):
                raise ValueError(errors)
            if max(errors)*(n/64)**2 > 0.02:
                raise ValueError(errors)
            if previous:
                last_n, last_errors = previous
                order = [math.log(a/b)/math.log(n/last_n) for a, b in zip(last_errors, errors)]
                mode = "affine" if shear else "warped"
                print(mode, n, "orders (advection, diffusion, face)", order, flush=True)
                if min(order) < 1.8:
                    raise ValueError(order)
            previous = n, errors
    check(cmd, path, ranks, 8, 4, 0., reject=True)
    # The seed reads level-zero nodes. Reject finer layouts before initialization.
    for shape, extra in (("8 6 4", "avwis.refine_lo=2 1 1\navwis.refine_hi=6 5 3\n"),
                         ("1 8 8", "")):
        invalid = path/"invalid"
        invalid.write_text(f"avwis.n_cell={shape}\navwis.max_grid_size=4\n"
                           "avwis.periodic=1 1 1\navwis.shear=0.2\n"+extra)
        run_checked([*cmd, "--check", str(invalid)], timeout=60, rejection=REJECTION)


if __name__ == "__main__":
    debug = sys.argv[1] == "--debug"
    args = sys.argv[2:] if debug else sys.argv[1:]
    with tempfile.TemporaryDirectory() as directory:
        study(args[1:], int(args[0]), Path(directory), debug)
