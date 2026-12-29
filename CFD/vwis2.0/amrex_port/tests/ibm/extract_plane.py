"""Exercise the installed IBM slice workflow on a grid different from the example."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    solver, reader = (str(Path(path).resolve()) for path in sys.argv[1:])
    case = Path(__file__).resolve().parents[2] / "cases/ibm"
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        subprocess.run([sys.executable, "-B", case / "make_cylinder.py", "cylinder.ucd"],
                       cwd=root, check=True)
        subprocess.run([solver, case / "static_cylinder.in", "ibm.n_cell=40 32 4",
                        "ibm.prob_hi=3 2 0.5", "ibm.steps=1", "ibm.plot_interval=1",
                        "ibm.plot_dir=fields"], cwd=root, check=True)
        cmd = [reader, "fields/plt00001"]
        subprocess.run([*cmd, "2", "slice.csv"], cwd=root, check=True)
        path = root / "slice.csv"
        with path.open() as source:
            rows = list(csv.DictReader(source))
        assert len(rows) == 40*32 and all(float(row["z"]) == 0.3125 for row in rows)
        assert float(rows[0]["x"]) == -1.9375 and float(rows[-1]["x"]) == 2.9375
        content = path.read_bytes()
        for k, name in (("1", "slice.csv"), ("4", "bad.csv"), ("0.5", "bad.csv")):
            assert subprocess.run([*cmd, k, name], cwd=root).returncode != 0
        assert path.read_bytes() == content and not (root / "bad.csv").exists()


if __name__ == "__main__":
    main()
