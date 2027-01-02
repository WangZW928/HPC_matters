"""Full and incremental pressure on periodic affine grid.dat meshes."""
import argparse
from array import array
from pathlib import Path
import struct
import tempfile

from process_check import run_checked


def check(path, command, ranks, n, box, lengths, slope=0.):
    grid = path / "grid.dat"
    x, y, z = lengths
    with grid.open("wb") as f:
        f.write(struct.pack("=4i", 1, n+1, n+1, n+1))
        for d in range(3):
            array("d", (((x*i+slope*y*j)/n, y*j/n, z*k/n)[d]
                        for k in range(n+1) for j in range(n+1) for i in range(n+1))).tofile(f)
    inputs = path / "inputs"
    inputs.write_text(f"avwis.n_cell={n} {n} {n}\navwis.max_grid_size={box}\n"
                      "avwis.periodic=1 1 1\navwis.grid_format=binary\n"
                      f"avwis.grid_file={grid}\n")
    print(n, box, lengths, slope, flush=True)
    proc = run_checked([*command, "--check", str(inputs)], timeout=120)
    proc.check_returncode()
    report, = [s for s in proc.stdout.splitlines() if s.startswith("AVWiS check ")]
    print(report, flush=True)
    row = dict(x.split("=", 1) for x in report.split()[2:])
    if row["app"] != "test_anisotropy" or row["precision"] != "fp64" or int(row["ranks"]) != ranks:
        raise ValueError(row)
    for mode in ("long", "mixed"):
        if (not 0 < int(row[mode+"_cycles"]) <= 200
                or not 0 <= float(row[mode+"_residual"]) <= 1.e-12
                or not 0 <= float(row[mode+"_error"]) <= 5.e-11):
            raise ValueError(row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--sweep", action="store_true")
    cli.add_argument("ranks", type=int)
    cli.add_argument("command", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        settings = (Path(directory), args.command, args.ranks)
        if args.sweep:
            for n in (8, 12, 16):
                for length in (1, 2, 4, 8, 16, 32, 64):
                    check(*settings, n, n//2, (length, 1, 1))
            for n in (16, 32):
                for x, z in ((16, 9), (16, 8), (64, 33), (64, 32), (64, 16), (64, 8)):
                    check(*settings, n, n//4, (x, 1, z))
            for box in (4, 8, 16, 32, 64):
                check(*settings, 64, box, (16, 1, 16))
        check(*settings, 8, 8, (1, 4, 1))
        check(*settings, 12, 6, (64, 1, 1), .125)
        check(*settings, 16, 4, (1, 1, 64))
        check(*settings, 12, 4, (16, 1, 16))
        # Strong periodic lines cross rank boundaries on both sides of
        # the semicoarsening transition. Rotate the strong axis as well.
        check(*settings, 16, 4, (16, 1, 9))
        check(*settings, 16, 4, (16, 1, 8))
        check(*settings, 16, 4, (1, 64, 16))
        check(*settings, 16, 4, (64, 32, 1))
