"""Single-level research checks. Keep signed raw values in the CTest report."""
import json
import math
from pathlib import Path
import sys

from process_check import run_checked

app, directory, backend, ranks, *launcher = sys.argv[1:]


def run(case, grid):
    result = run_checked([*launcher, app, "--check", str(Path(directory)/case),
                          "avwis.n_cell="+grid], timeout=180)
    lines = [s for s in result.stdout.splitlines() if s.startswith("AVWiS check ")]
    if result.returncode or len(lines) != 1:
        raise ValueError(result.stdout)
    record = dict(item.split("=", 1) for item in lines[0].split()[2:])
    if [record.pop(k) for k in ("app", "backend", "ranks", "precision")] != [
            "test_channel", backend, ranks, "fp64"]:
        raise ValueError(result.stdout)
    data = {k: float(v) for k, v in record.items()}
    print(grid, json.dumps(data, allow_nan=False), flush=True)
    if (data["iterations"] < 1 or not data["iterations"].is_integer()
            or not 0 <= data["relative_residual"] <= 1.e-12
            or not 0 <= data["pressure"] <= 5.e-12):
        raise ValueError(data)
    return data


previous = None
for n in (16, 32, 64):
    data = run("inputs", f"8 {n} 8")
    errors = [data["l2"], abs(data["flow"]-1.), data["initial_residual"]]
    wall = max(abs(data["lower"]-.06), abs(data["upper"]+.06))
    if (data["steps"] != 100 or not 0 <= data["divergence"] <= 5e-12
            or not 0 < data["residual"] <= data["initial_residual"]
            or data["wall_flux"] != 0 or not 0 <= data["projected_divergence"] <= 5.e-12
            or max(errors) > .003 or min(errors) <= 0 or wall > 5.e-6):
        raise ValueError(data)
    if previous:
        orders = [math.log2(a/b) for a, b in zip(previous, errors)]
        if min(orders) < 1.9 or wall >= previous_wall:
            raise ValueError((orders, wall))
    previous, previous_wall = errors, wall

iterations = []
for n in (32, 64):
    data = run("periodic", f"{n} {n} {n}")
    if (data["steps"] != 1
            or any(not 0 <= data[k] <= 5.e-12 for k in ("velocity", "divergence"))):
        raise ValueError(data)
    iterations.append(data["iterations"])
if iterations[1]/iterations[0] > 1.3:
    raise ValueError(iterations)
