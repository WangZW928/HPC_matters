"""Check the full physical node lattice and continuation across decompositions."""
import argparse
from pathlib import Path
import shutil
import tempfile

import h5py
import numpy as np
from channel import inputs, read, run, run_checked


def reject(cmd, file, checkpoint, reason, *options):
    bad = file.parent/"rejected"
    args = [*cmd, "--run", str(file), f"avwis.run.restart={checkpoint}",
            f"avwis.run.snapshot={bad}", f"avwis.run.checkpoint={bad}-chk", *options]
    result = run_checked(args, timeout=180)
    if not result.returncode or reason not in result.stdout or list(file.parent.glob("rejected*")):
        raise ValueError((args, result.stdout[-1200:]))


def before_projection(cmd, file, checkpoint, method, source, target, ranks, boxes):
    result = run_checked([*cmd, "--run", str(file), f"avwis.run.integrator={method}",
                          f"avwis.run.restart={checkpoint}", f"avwis.run.snapshot={target}"],
                         timeout=180)
    if result.returncode:
        raise RuntimeError(result.stdout[-1600:])
    print(result.stdout, flush=True)
    line, = [line for line in result.stdout.splitlines() if line.startswith("AVWiS run app=restore ")]
    values = dict(w.split("=", 1) for w in line.split()[2:])
    # AMReX balances work. The eight Boxes range from 8 to 64 cells.
    low, high = int(values["min_local"]), int(values["max_local"])
    if (int(values["boxes"]) != boxes or int(values["ranks"]) != ranks
            or not 0 <= low <= high <= boxes or (low == 0) != (boxes < ranks)
            or (ranks == 1 and low != boxes) or (ranks == 2 and low+high != boxes)):
        raise ValueError(("unexpected distribution", values))
    actual, expected = read(target, 2, .01), read(source, 2, .01)
    for name in ("pressure", "qx", "qy", "qz"):
        if not np.array_equal(actual[name], expected[name]):
            raise ValueError(("loaded state", name))


def check(root, serial, parallel, ranks, method, probe=None):
    big, xyz = inputs(root/"one", box=6)
    small, _ = inputs(root/"many", box=4)
    # Same coordinates in the legacy ASCII representation, including periodic endpoints.
    grid = root/"one"/"channel.dat"
    with grid.open("w") as stream:
        stream.write("1 7 7 7\n")
        np.savetxt(stream, xyz.transpose(3, 0, 1, 2).ravel(), fmt="%.17g")
    big.write_text(big.read_text().replace("grid_format = binary", "grid_format = grid"))
    cold = root/"reference"
    run(serial, big, 4, .01, cold, method)
    expected = read(cold, 4, .01)
    if not np.max(abs(expected["u"])) > .0003 or not np.max(abs(expected["pressure"])) > 0:
        raise ValueError("trivial restart fixture")

    for index, (before, first, after, last) in enumerate((
            (serial, big, parallel, small), (parallel, small, serial, big),
            (serial, small, parallel, big))):
        prefix = root/f"split{index}"
        snapshot = root/f"flow{index}"
        checkpoint = Path(f"{prefix}.2.h5")
        rows = run(before, first, 2, .01, snapshot, method, checkpoint=prefix)
        if int(rows[-1]["ranks"]) != (ranks if before is parallel else 1):
            raise ValueError("writer rank count")
        for path in (checkpoint, f"{snapshot}.2.h5"):
            with h5py.File(path) as f:
                for axis, name in enumerate(("x_nodes", "y_nodes", "z_nodes")):
                    if not np.array_equal(f[name][:], xyz[..., axis]):
                        raise ValueError(("node lattice", name))
        if probe:
            before_projection([*after[:-1], probe], last, checkpoint, method, snapshot,
                              root/f"restored{index}", ranks if after is parallel else 1,
                              1 if last == big else 8)
        rows = run(after, last, 4, .01, snapshot, method, restart=checkpoint, max_iter=300)
        if [int(r["step"]) for r in rows] != [3, 4] or (
                int(rows[-1]["ranks"]) != (ranks if after is parallel else 1)):
            raise ValueError("restored clock or reader rank count")
        actual = read(snapshot, 4, .01)
        errors = {k: np.max(abs(v-expected[k])) for k, v in actual.items()}
        print("restart", method, index, errors, flush=True)
        if not max(errors.values()) <= 5.e-11:
            raise ValueError("partition-dependent continuation")

    options = [f"avwis.run.integrator={method}"]
    reject(parallel, small, checkpoint, "metadata mismatch", *options, "avwis.run.dt=.02")
    reject(serial, small, checkpoint, "metadata mismatch", *options, "avwis.bc.ylo.velocity=1 0 0")
    reject(serial, small, f"{snapshot}.2.h5", "metadata mismatch", *options)
    for dataset, location, reason in (
            ("x_nodes", (3, 3, 6), "coordinate mismatch"),
            ("z_nodes", (4, 4, 4), "coordinate mismatch"),
            ("qx", (3, 3, 3), "checksum"),
            ("clock", 3, "clock mismatch")):
        corrupt = root/"corrupt.h5"
        shutil.copyfile(checkpoint, corrupt)
        with h5py.File(corrupt, "r+") as f:
            a = f[dataset]
            a[location] = np.nextafter(a[location], np.inf)
        reject(parallel, small, corrupt, reason, *options)
    # Same pathname, same dimensions and new, valid interior coordinates.
    with (small.parent/"channel.dat").open("r+b") as f:
        f.seek(16+8*(3*49+3*7+3))
        np.array([xyz[3, 3, 3, 0]+1.e-6]).tofile(f)
    reject(parallel, small, checkpoint, "coordinate mismatch", *options)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe")
    cli.add_argument("--method", default="midpoint")
    cli.add_argument("--ranks", type=int, choices=(1, 2), default=1)
    cli.add_argument("exe")
    cli.add_argument("launcher", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
        check(Path(directory), [args.exe], [*args.launcher, args.exe], args.ranks, args.method, args.probe)
