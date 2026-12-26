"""Compare four streamwise FSI steps at matched input parameters.

The native driver updates structure before the fluid solve. The translated
weak step uses the preceding load, and the strong step uses the candidate's
load. A small structural defect does not establish agreement of fluid loads.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

from cylinder_audit import CASES, DT, check, close, run
from fsi_audit import DAMP, MU, R, verify_defect
from legacy_force_audit import footprint


def audit(args):
    work = args.work.resolve()
    work.mkdir(parents=True)
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "mesh")
    results = []
    for strong in (False, True):
        mode = "strong" if strong else "weak"
        native = json.loads((args.strong if strong else args.weak).read_text())
        check(native["status"] == "NATIVE_SOLVES_VERIFIED" and not native["problems"],
              "failed native fluid iteration")
        path = work/(mode+".csv")
        command = [str(args.exe.resolve()), str(CASES/"fsi_cylinder.in"), "ibm.steps=4",
                   "ibm.output="+path.name, f"ibm.str={24 if strong else 1}", "ibm.dgf=1 0 0",
                   "ibm.initial_displacement=0 0 0", "ibm.initial_velocity=0 0 0",
                   "ibm.load_scheme=legacy_faces", "ibm.legacy_force_scaling=1"]
        run(command, work, mode)
        with path.open(newline="", encoding="ascii") as stream:
            rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(stream)]
        check(len(rows) == 5 and rows[0]["position_x"] == rows[0]["velocity_x"] == 0, "initial state")
        for n, row in enumerate(rows):
            check(all(math.isfinite(x) for x in row.values()), "nonfinite FSI row")
            close(row["time"], n*DT, 1.e-14, "time")
            check(row["step"] == n and 0 <= row["divergence"] <= 1.e-10, "step or divergence")
            close(row["wall_flux_error"], 0, 1.e-12, "normal flux")
            close(row["fsi_area_x"], footprint(row)[0], 0, "area")
            if not n:
                continue
            old = rows[n-1]
            prior = rows[max(n-2,0)]
            load = row if strong else old
            force = 2*(load["pressure_force_x"]+load["viscous_force_x"])/load["fsi_area_x"]
            a = 1.5/DT
            b = (4*old["position_x"]-prior["position_x"])/(2*DT)
            c = (4*old["velocity_x"]-prior["velocity_x"])/(2*DT)+MU*force
            v = (a*c-R*R*b)/(a*(a+2*DAMP*R)+R*R)
            defect = max(abs((b+v)/a-row["position_x"]),abs(v-row["velocity_x"]))
            verify_defect(row, defect, strong)
            iterations = [r for r in native["observations"] if r["advance"] == n]
            check(len(iterations) == (3 if strong else 1), "unexpected native iteration count")
            final = iterations[-1]
            results.append(dict(mode=mode, advance=n, native_count=len(iterations),
                                amrex_count=int(row["fsi_iterations"]), defect=defect,
                                native_x=final["position"], amrex_x=row["position_x"],
                                native_speed=final["velocity"], amrex_speed=row["velocity_x"],
                                native_force=final["force"], amrex_force=force,
                                native_speed_change=abs(final["velocity"]-iterations[-2]["velocity"])
                                if strong else None))
    (work/"comparison.json").write_text(json.dumps(results, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weak", "strong", "exe", "work"):
        parser.add_argument("--"+name, type=Path, required=True)
    audit(parser.parse_args())
