"""Compare matched full-resolution 32-step runs after the per-run profile audit."""
import argparse
import hashlib
from pathlib import Path
import statistics
import sys

import h5py
import numpy as np

from profiles import DT

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tests/performance"))
from analyze import records


def report(path, ranks):
    snapshots = {s.name for s in (path/"run").glob("s.*.h5")}
    if snapshots != {f"s.{step}.h5" for step in (8, 16, 24, 32)}:
        raise ValueError(("unexpected snapshot schedule", path, snapshots))
    text = (path/"run.log").read_text()
    run, = records(text, "AVWiS run ")
    if "experiment" in run and (run["experiment"] != "channel180-bulk1-v1"
                               or run["snapshot"] != "1" or run["checkpoint"] != "0"
                               or run["start_step"] != "0"):
        raise ValueError(("unexpected model, restart or output schedule", run))
    if (run["app"] != "channel180" or run["backend"] != "cuda" or run["precision"] != "fp64"
            or int(run["ranks"]) != ranks or int(run["steps"]) != 32
            or not abs(float(run["bulk"])-1.) < 1e-11):
        raise ValueError(run)
    shape = tuple(int(run[k]) for k in ("nz", "ny", "nx"))
    with h5py.File(path/"run/s.32.h5") as last:
        if shape != (288, 96, 512) or last["u"].shape != shape:
            raise ValueError("wrong grid in timing report")
        meta = [token.decode("ascii") for token in bytes(last["metadata"][:]).split()]
        tags = [t for t in meta if t.startswith("experiment=")]
        if tags != (["experiment="+run["experiment"]] if "experiment" in run else []):
            raise ValueError("wrong model in timing report")
    if (int(run["interval"]) != 8 or int(run["box"]) != 64 or float(run["rtol"]) != 1e-12
            or float(run["div_tol"]) != 5e-11 or int(run["max_iter"]) != 200
            or run["control"] != "constant_bulk" or run["seed"] != "mac_low_faces"):
        raise ValueError(("unexpected run settings", run))
    rows = list(records(text, "AVWiS step "))
    if len(rows) != 32:
        raise ValueError("missing steps")
    elapsed = []
    for s, row in enumerate(rows, 1):
        if not (int(row["step"]) == s and int(row["ranks"]) == ranks
                and float(row["dt"]) == DT and float(row["time"]) == s*DT
                and float(row["pressure_time"]) == (s-.5)*DT
                and int(row["iterations"]) > 0
                and 0 <= float(row["relative_residual"]) <= 1e-12
                and 0 <= float(row["divergence"]) <= 5e-11
                and 0 < float(row["seconds"]) < float("inf")):
            raise ValueError(row)
        elapsed.append(1000*float(row["seconds"]))
    window = [t for s, t in enumerate(elapsed, 1) if s > 2 and s % 8]
    print(path, "ranks", ranks, "mean ms without warmup/output", statistics.mean(window),
          "all steps", statistics.mean(elapsed), "iterations", sum(int(r["iterations"]) for r in rows))


def compare(single, parallel, ranks):
    report(single, 1)
    report(parallel, ranks)
    def digest(root):
        checksum = hashlib.sha256()
        with (root/"run/axes.seed").open("rb") as data:
            for block in iter(lambda: data.read(4 << 20), b""):
                checksum.update(block)
        return checksum.hexdigest()
    seed = digest(single)
    if seed != digest(parallel):
        raise ValueError("different channel seeds")
    print("seed sha256", seed)
    for step in (8, 16, 24, 32):
        name = f"s.{step}.h5"
        with h5py.File(single/"run"/name) as a, h5py.File(parallel/"run"/name) as b:
            if a["u"].shape != (288, 96, 512):
                raise ValueError("wrong grid")
            for key in ("clock", "metadata", "x_nodes", "y_nodes", "z_nodes"):
                np.testing.assert_array_equal(a[key][:], b[key][:])
            for key in ("u", "v", "w", "qx", "qy", "qz", "pressure"):
                if a[key].shape != b[key].shape:
                    raise ValueError(key)
                error = np.max(abs(a[key][:]-b[key][:]))
                print(step, key, error)
                if not error <= 5e-10:
                    raise ValueError((key, error))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("one", type=Path)
    cli.add_argument("other", type=Path)
    cli.add_argument("ranks", type=int, choices=(2, 4))
    opts = cli.parse_args()
    compare(opts.one, opts.other, opts.ranks)
