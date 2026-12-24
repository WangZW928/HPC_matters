"""Run both benchmark modes, retain CSV rows and check refinement independently."""
import csv
import math
from pathlib import Path
import subprocess
import sys


def run(exe, mode):
    result = subprocess.run([exe, f"mode={mode}"], check=True, text=True, stdout=subprocess.PIPE)
    lines = [s for s in result.stdout.splitlines() if s.startswith("n,") or s[:1].isdigit()]
    rows = list(csv.DictReader(lines))
    if not rows or not all(math.isfinite(float(v)) for row in rows for v in row.values()):
        raise ValueError(mode)
    Path(f"{mode}.csv").write_text("\n".join(lines) + "\n")
    return rows


def main(exe):
    static = run(exe, "static")
    moving = run(exe, "moving")
    if [int(row["n"]) for row in static] != [16, 32, 64, 128, 128] or len(moving) != 4:
        raise ValueError("incomplete sweep")
    for name in ("area_error", "p_l2", "q_hodge"):
        errors = [float(row[name]) for row in static[:4]]
        orders = [math.log2(a / b) for a, b in zip(errors, errors[1:])]
        print(name, *(f"{order:.4f}" for order in orders))
        if min(orders) <= 0:
            raise ValueError("non-decreasing error")


if __name__ == "__main__":
    main(str(Path(sys.argv[1]).resolve()))
