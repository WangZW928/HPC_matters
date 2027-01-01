"""Run a discrete pressure-gradient recovery experiment on full512 channel axes."""
import argparse
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def check_report(text, shape, ranks=1):
    rows = [line for line in text.splitlines() if line.startswith("AVWiS check ")]
    if len(rows) != 1:
        raise ValueError("expected one projection report")
    fields = rows[0].split()[2:]
    row = dict(field.split("=", 1) for field in fields)
    if (len(row) != len(fields) or row.get("app") != "channel_projection"
            or row.get("precision") != "fp64" or row.get("ranks") != str(ranks)
            or row.get("backend") not in ("cuda", "serial", "mpi")):
        raise ValueError("unexpected projection report")
    if tuple(int(row[k]) for k in ("nx", "ny", "nz")) != shape:
        raise ValueError("wrong projection grid")
    # Across these three grids the longest edge at the wall is dx and the
    # shortest is the first tanh spacing. Use the specified law, not mesh data.
    nx, ny, _ = shape
    first_width = 1 - math.tanh(1.8*(1-2/ny))/math.tanh(1.8)
    if not math.isclose(float(row["max_aspect"]), 8*math.pi/nx/first_width, rel_tol=1e-11):
        raise ValueError("wrong channel stretching")
    if (not 0 <= int(row.get("warm", -1)) < int(row["iterations"]) <= 200
            or not 1 <= int(row.get("retry", 0)) <= 200
            or not 1 <= int(row.get("increment", 0)) <= 200):
        raise ValueError("invalid cold, warm, retry or incremental iteration count")
    for key, limit in (("relative_residual", 1e-12), ("pressure_error", 5e-12),
                       ("divergence", 5e-12), ("face_speed", 5e-12)):
        if not 0 <= float(row[key]) <= limit:
            raise ValueError(f"invalid {key}")
    if not 0 < float(row["cold_seconds"]) < math.inf:
        raise ValueError("invalid cold_seconds")


def grid(path, nx, ny, nz):
    # Match the half-channel construction and mirrored upper faces of full512.
    lower = [1 + math.tanh(1.8*(2*j/ny-1))/math.tanh(1.8) for j in range(ny//2+1)]
    with path.open("w") as f:
        print(nx+1, ny+1, nz+1, file=f)
        for i in range(nx+1):
            print(8*math.pi*i/nx, 0, 0, file=f)
        for y in lower + [2-s for s in reversed(lower[:-1])]:
            print(0, y, 0, file=f)
        for k in range(nz+1):
            print(0, 0, 3*math.pi*k/nz, file=f)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ranks", type=int, default=1)
    cli.add_argument("executable", type=Path)
    cli.add_argument("prefix", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        axes = Path(tmp)/"xyz.dat"
        inputs = Path(tmp)/"inputs"
        failed = []
        for factor in (1, 2, 4):
            shape = (128*factor, 24*factor, 72*factor)
            grid(axes, *shape)
            inputs.write_text(f"avwis.n_cell = {' '.join(map(str, shape))}\n"
                              "avwis.max_grid_size = 32\navwis.periodic = 1 0 1\n"
                              "avwis.bc.ylo = wall\navwis.bc.yhi = wall\n"
                              f"avwis.grid_format = xyz\navwis.grid_file = {axes}\n")
            print("grid", *shape, flush=True)
            result = subprocess.run([*args.prefix, args.executable.resolve(), "--check", inputs],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            sys.stdout.write(result.stdout)
            if result.returncode:
                failed.append((shape, result.returncode))
                continue
            try:
                check_report(result.stdout, shape, args.ranks)
            except (KeyError, ValueError) as error:
                failed.append((shape, str(error)))
        if failed:
            raise SystemExit(f"Failed projections (grid, reason): {failed}")
