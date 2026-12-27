"""Check VWiS and indexed prescribed rotor kinematics through the IBM flow driver."""

import argparse
import math
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, check, close, run
from face_cli_audit import read
from prescribed_axis_audit import equivalent, OFFSET, PIVOT

DT = .01
ERROR = "ibm.rotor_kinematics"
RESTART_ERROR = "incompatible format, geometry, surface or configuration"


def audit(command, work):
    run([sys.executable, "-B", str(CASES/"make_rotor.py"), "rotor.ucd"], work, "mesh")
    case = CASES/"rotor.in"

    def solve(label, steps=0, first=0, error=None, **options):
        path = work/(label+".csv")
        opts = dict(options, dt=DT, steps=steps, output=path.name)
        run(command+[str(case)]+[f"ibm.{k}={v}" for k, v in opts.items()],
            work, label, error)
        if error is None:
            return read(path, first, steps, False)

    default = solve("default", steps=1)
    analytic = solve("analytic", steps=1, rotor_kinematics="analytic", checkpoint="analytic")
    equivalent(default, analytic)
    check("rotor_wall_omega" not in analytic[0], "analytic CSV changed")

    for axis, speed, offset in ((0, 5., 0), (1, -5., 4), (2, 4., 3), (2, 0., 3)):
        label = "xyz"[axis] if speed else "static"
        pivot = PIVOT if axis else (0., 0., 0.)
        pose = dict(rotdir=axis, moment_center=" ".join(map(str, pivot)),
                    offset=" ".join(map(str, OFFSET)))
        vwis = dict(pose, rotor_kinematics="vwis", rotor_angle=0,
                    rotor_omega=speed, rotor_step_offset=offset)
        wall_rate = math.sin(speed*DT)/DT
        steps = 3 if axis == 1 else 1
        rows = solve(label, steps=steps, **vwis)
        for n, row in enumerate(rows):
            close(row["time"], n*DT, 1.e-14, label+" physical time")
            close(row["rotor_angle"], speed*DT*(n+offset), 2.e-14, label+" angle")
            close(row["rotor_omega"], speed, 0, label+" given angular rate")
            close(row["rotor_wall_omega"], wall_rate, 2.e-14, label+" wall angular rate")
            for d, p, shift in zip("xyz", pivot, OFFSET):
                close(row["position_"+d], p+shift, 1.e-14, label+" shifted pivot")
            check(row["solid"] > 0 and row["forced"] > 0, label+" underresolved rotor")
            if axis == 0:
                close(row["aero_power"], speed*row["torque_x"], 1.e-10, label+" power", 1.e-12)

        # At the initial row both solvers see the same geometry and trace
        # from independent input paths. Compare the measured flow and loads.
        reference, = solve(label+"_reference", rotor_kinematics="analytic",
                           rotor_angle=speed*DT*offset, rotor_omega=wall_rate, **pose)
        common = set(reference) - {"rotor_omega", "aero_power", "tsr", "Cp"}
        equivalent([{k: reference[k] for k in common}], [{k: rows[0][k] for k in common}])
        if speed:
            uncorrected, = solve(label+"_instantaneous", rotor_kinematics="analytic",
                                 rotor_angle=speed*DT*offset, rotor_omega=speed, **pose)
            letter = "xyz"[axis]
            check(abs(uncorrected["torque_"+letter]-rows[0]["torque_"+letter]) > 1.e-8,
                  label+" flow comparison does not distinguish the wall rates")

        if axis == 1:
            indexed = dict(vwis, rotor_kinematics="indexed")
            indexed_steps = 2
            indexed_rows = solve("indexed", steps=indexed_steps, **indexed)
            for n, (native, row) in enumerate(zip(rows, indexed_rows)):
                close(row["time"], n*DT, 1.e-14, "indexed physical time")
                close(row["rotor_angle"], speed*DT*(n+offset), 2.e-14, "indexed offset angle")
                close(row["rotor_omega"], speed, 0, "indexed shaft speed")
                close(row["rotor_wall_omega"], speed, 0, "indexed wall speed")
                for key in ("rotor_angle", "fluid", "forced", "solid", "newly_revealed", "newly_covered"):
                    close(row[key], native[key], 0, "indexed and VWiS "+key)
            check(abs(indexed_rows[0]["torque_y"]-rows[0]["torque_y"]) > 1.e-8,
                  "indexed and VWiS wall rates produced indistinguishable torque")

            indexed_prefix = solve("indexed_checkpoint", steps=1, checkpoint="indexed_at_1", **indexed)
            indexed_suffix = solve("indexed_resume", steps=indexed_steps, first=2,
                                   restart="indexed_at_1", max_grid_size=8, **indexed)
            equivalent(indexed_rows, indexed_prefix+indexed_suffix)
            solve("indexed_to_vwis", steps=indexed_steps, restart="indexed_at_1",
                  error=RESTART_ERROR, **vwis)
            solve("indexed_nonzero_angle", error=ERROR, **dict(indexed, rotor_angle=.01))

            prefix = solve("checkpoint", steps=1, checkpoint="native", **vwis)
            suffix = solve("resume", steps=steps, first=2, restart="native", max_grid_size=8, **vwis)
            equivalent(rows, prefix+suffix)
            solve("switch_to_analytic", restart="native", error=RESTART_ERROR, **pose)
            solve("change_offset", restart="native", error=RESTART_ERROR,
                  **dict(vwis, rotor_step_offset=offset+1))
    options = dict(rotor_kinematics="vwis", rotor_angle=0)
    solve("switch_to_vwis", restart="analytic", error=RESTART_ERROR, **options)
    solve("bad_offset", error=ERROR, rotor_step_offset=-1, **options)
    solve("analytic_offset", error=ERROR, rotor_step_offset=1)
    solve("angle", error=ERROR, **dict(options, rotor_angle=.01))
    solve("inertia", error=ERROR, rotor_inertia=1, **options)
    solve("unknown", error=ERROR, rotor_kinematics="unknown")
    print("VWiS and indexed rotor trajectory, wall velocity, restart and input checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--work", "--work-root", dest="work", type=Path, required=True)
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4), default=1)
    args = parser.parse_args()
    prefix = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    args.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rotor-vwis-", dir=args.work.resolve()) as temp:
        audit(prefix+[str(args.exe.resolve())], Path(temp))
