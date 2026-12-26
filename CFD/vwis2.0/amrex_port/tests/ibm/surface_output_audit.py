"""Verify accepted, one-row-per-face CSV and Tecplot FEBLOCK surface files."""

import argparse
import csv
from pathlib import Path
import math
import tempfile

from cylinder_audit import check, close, run


FIELDS = "p shear_stress mean_shear_stress UV VW WU u_ v_ w_ area count history_steps".split()
VERTICES = [(0.,0.,0.), (1.,0.,0.), (0.,1.,0.), (0.,0.,1.)]
FACES = [(1,2,3), (1,4,2), (1,3,4), (2,3,4)]


def audit_pair(path, step):
    with path.with_suffix(".csv").open(newline="", encoding="ascii") as stream:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    check(len(rows) == 4, "expected one CSV row per triangle")
    lines = path.with_suffix(".dat").read_text(encoding="ascii").splitlines()
    check(lines[0] == "VARIABLES=x,y,z,u,v,w," + ",".join(FIELDS), "Tecplot field order")
    zone = lines[1]
    check(f'T="step {step}"' in zone and "N=4, E=4" in zone and "F=FEBLOCK" in zone and
          "ET=TRIANGLE" in zone and "[1-6]=NODAL,[7-18]=CELLCENTERED" in zone,
          "invalid Tecplot zone")
    close(float(zone.split("SOLUTIONTIME=")[1]), step*0.125, 0, "Tecplot time")
    values = [float(x) for line in lines[2:] for x in line.split()]
    check(len(values) == 6*4 + 12*4 + 3*4 and all(math.isfinite(x) for x in values),
          "missing, duplicated or nonfinite surface data")
    for i, point in enumerate(VERTICES):
        check(tuple(values[4*c+i] for c in range(6)) == point+(0.,0.,0.), "wrong nodal field")
    for f, row in enumerate(rows):
        check(row["face"] == f+1 and row["step"] == step and row["time"] == step*0.125,
              "face identity or time mismatch")
        check(row["count"] == [5,2,0,1][f] and row["history_steps"] == step,
              "wrong global sample count or rejected step in history")
        close(row["area"], 0.5 if f < 3 else 0.5*math.sqrt(3), 1.e-14, "face area")
        check(tuple(row[k] for k in ("v1", "v2", "v3")) == FACES[f] ==
              tuple(values[72+3*f:75+3*f]), "wrong connectivity")
        for d, axis in enumerate("xyz"):
            close(row[axis], sum(VERTICES[v-1][d] for v in FACES[f])/3, 1.e-14, "face center")
        for k, name in enumerate(FIELDS):
            close(row[name], values[24+4*k+f], 1.e-13, name)
    close(rows[0]["p"], 7.3+2*step, 1.e-13, "global mean pressure")
    close(rows[1]["p"], 10.8+2*step, 1.e-13, "pressure of zero-shear face")
    check(rows[1]["shear_stress"] == 0 and rows[2]["p"] == 0, "zero shear or missing sample")
    if step == 2:
        close(rows[0]["UV"], 1.22, 1.e-12, "historical Reynolds stress")
        close(rows[0]["VW"], -0.25, 1.e-12, "historical Reynolds stress")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("provide positive --ranks")
    command = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as directory:
        work = Path(directory)
        run(command + [str(args.exe.resolve())], work, "surface_output")
        names = ["initial", "second", "third"]
        expected = {name+ext for name in names for ext in (".csv", ".dat")}
        check({p.name for p in work.iterdir() if p.suffix != ".log"} == expected,
              "pending, duplicate or partially written file")
        for step, name in enumerate(names):
            audit_pair(work / name, step)
    print("Accepted surface CSV and Tecplot FEBLOCK passed")
