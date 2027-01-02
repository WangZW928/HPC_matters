"""Check both stages on a steady forced parabola and reject invalid seeds."""
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

from prepare import laminar, prepare
from profiles import audit, NU

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tests/integration"))
from process_check import run_checked


def check(app, path):
    axes, velocity = laminar()
    prepare(path, axes, velocity, 4, 2, 8)
    cmd = [app, "--run", str(path/"inputs")]
    result = run_checked(cmd, timeout=90)
    if result.returncode:
        raise RuntimeError(result.stdout)
    values = re.findall(r"channel step=(\d+) acceleration=(\S+)", result.stdout)
    if [int(s) for s, _ in values] != [1, 2, 3, 4]:
        raise ValueError(result.stdout)
    y = axes[1]
    centers = (y[:-1]+y[1:])/2
    expected = 2*NU/np.mean(centers*(2-centers))
    # The flow-rate summation error is divided by dt in the diagnostic.
    np.testing.assert_allclose([float(a) for _, a in values], expected, atol=1e-12, rtol=0.)
    audit(path, axes, 4, 2)
    seed = path/"axes.seed"
    data = np.fromfile(seed, dtype=np.float64)
    data[:-1].tofile(seed)
    run_checked(cmd, timeout=60, rejection="incomplete channel seed")
    data[-2*velocity[0].size] = 1.
    data.tofile(seed)
    run_checked(cmd, timeout=60, rejection="invalid channel seed velocity")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        check(sys.argv[1], Path(root)/"case")
