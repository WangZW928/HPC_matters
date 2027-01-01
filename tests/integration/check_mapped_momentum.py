"""Refine a solenoidal plane wave on warped periodic nodes and affine shear."""
from array import array
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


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
    p = subprocess.run([*cmd, "--check", str(inputs)], text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=240)
    print(p.stdout, flush=True)
    if reject:
        if p.returncode == 0 or "mapped momentum requires one periodic level" not in p.stdout:
            raise ValueError("missing rejection of a nonperiodic mapped domain")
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


def study(cmd, ranks, path, debug=False):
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
        result = subprocess.run([*cmd, "--check", str(invalid)], text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=60)
        if result.returncode == 0 or "mapped momentum requires one periodic level" not in result.stdout:
            raise ValueError(result.stdout)


if __name__ == "__main__":
    debug = sys.argv[1] == "--debug"
    args = sys.argv[2:] if debug else sys.argv[1:]
    with tempfile.TemporaryDirectory() as directory:
        study(args[1:], int(args[0]), Path(directory), debug)
