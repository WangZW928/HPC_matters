"""Run or audit six natural periods of a fluid-driven transverse oscillator.

The prescribed-load comparison solves the continuous structural equation with
linearly interpolated surface forces or a constant reaction on each step.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import subprocess

from cylinder_audit import CASES, check, close, run


PERIOD = 0.32
R = 2*math.pi/PERIOD
MU = .001
DAMP = .015
TOL = 1.e-9
GRID = (64, 128, 256)


def reference(q, v, f0, f1, dt):
    """Damped oscillator with force affine in time over one interval."""
    gamma = DAMP*R
    w = R*math.sqrt(1-DAMP**2)
    slope = MU*(f1-f0)/(dt*R*R)
    base = (MU*f0-2*gamma*slope)/(R*R)
    a = q-base
    b = (v-slope+gamma*a)/w
    c = math.cos(w*dt)
    s = math.sin(w*dt)
    y = a*c+b*s
    dy = w*(b*c-a*s)-gamma*y
    return base+dt*slope+math.exp(-gamma*dt)*y, slope+math.exp(-gamma*dt)*dy


def force(row, reaction=False):
    if reaction:
        return row["reaction_force_y"]
    return row["pressure_force_y"]+row["viscous_force_y"]


def audit(path, n, require_equations=False, *, reaction=False):
    with path.open(encoding="ascii", newline="") as stream:
        rows = [{k: float(x) for k, x in row.items()} for row in csv.DictReader(stream)]
    check(len(rows) == 6*n+1, f"{path}: truncated history")
    dt = PERIOD/n
    y, v = "position_y", "velocity_y"
    q_ref, v_ref = .01, .1
    q0, v0 = q_ref-dt*v_ref, v_ref
    close(rows[0][y], q_ref, 1.e-15, "initial position")
    close(rows[0][v], v_ref, 1.e-15, "initial velocity")
    displacement_error = velocity_error = max_defect = 0.
    columns = {f"fsi_{name}_residual_{axis}" for name in ("q", "v") for axis in "xyz"}
    if reaction:
        needed = {"reaction_recorded", *(f"reaction_force_{axis}" for axis in "xyz")}
        check(needed <= rows[0].keys(), f"{path}: incomplete interface reaction")
        require_equations = True
    reported = columns.intersection(rows[0])
    check(reported == columns or (not reported and not require_equations),
          f"{path}: incomplete equation residuals")
    max_q = max_v = 0.
    crossings = []
    for step, row in enumerate(rows):
        check(all(math.isfinite(x) for x in row.values()), "nonfinite FSI response")
        close(row["step"], step, 0, "step")
        close(row["time"], step*dt, 1.e-14, "time")
        check(0 <= row["divergence"] <= 1.e-10, "unconverged projection")
        close(row["wall_flux_error"], 0, 1.e-12, "normal flux")
        if reaction:
            close(row["reaction_recorded"], int(step > 0), 0, "interface reaction recording")
            if not step:
                for axis in "xyz":
                    close(row[f"reaction_force_{axis}"], 0, 0, "initial reaction force")
        if not step:
            continue
        check(1 <= row["fsi_iterations"] <= 24 and 0 <= row["fsi_residual"] <= TOL,
              "unconverged FSI step")
        old = rows[step-1]
        a = 1.5/dt
        b = (4*old[y]-q0)/(2*dt)
        current_force = force(row,reaction)
        c = (4*old[v]-v0)/(2*dt)+MU*current_force
        speed = (a*c-R*R*b)/(a*(a+2*DAMP*R)+R*R)
        defect = max(abs((b+speed)/a-row[y]),abs(speed-row[v]))
        close(defect, row["fsi_residual"], 2.e-12, "fixed-point defect")
        max_defect = max(max_defect, defect)
        if reported:
            rq = (3*row[y]-4*old[y]+q0-2*dt*row[v])/3
            acceleration = MU*current_force-2*DAMP*R*row[v]-R**2*row[y]
            rv = (3*row[v]-4*old[v]+v0-2*dt*acceleration)/3
            for name, expected in (("q", rq), ("v", rv)):
                for axis in "xyz":
                    value = row[f"fsi_{name}_residual_{axis}"]
                    close(value, expected if axis == "y" else 0., 2.e-12, "signed BDF2 residual")
                    check(abs(value) <= TOL, "translation equation above tolerance")
            max_q, max_v = max(max_q, abs(rq)), max(max_v, abs(rv))
        q0, v0 = old[y], old[v]
        previous_force = current_force if reaction else force(old)
        q_ref, v_ref = reference(q_ref,v_ref,previous_force,current_force,dt)
        displacement_error = max(displacement_error,abs(q_ref-row[y]))
        velocity_error = max(velocity_error,abs(v_ref-row[v]))
        if old[y] > 0 >= row[y]:
            crossings.append(old["time"] + dt*old[y]/(old[y]-row[y]))
    check(len(crossings) == 6, "expected one downward crossing per cycle")
    # Exclude the initial cycle. Use the principal Fourier component of the
    # last five periods, with positive phase for a leading lift response.
    window = rows[n:-1]
    def component(name):
        return 2*sum(r[name]*complex(math.cos(R*r["time"]),-math.sin(R*r["time"]))
                     for r in window)/len(window)
    q, lift = component(y), component("Cl")
    product = q.conjugate()*lift
    phase = math.atan2(product.imag,product.real)
    result = dict(steps_per_period=n, frequency=4/(crossings[-1]-crossings[1]),
                      displacement_amplitude=abs(q), lift_amplitude=abs(lift),
                      lift_phase_rad=phase, position_reference_linf=displacement_error,
                      velocity_reference_linf=velocity_error, max_defect=max_defect,
                      max_q_residual=max_q if reported else None,
                      max_v_residual=max_v if reported else None,
                      max_iterations=int(max(r["fsi_iterations"] for r in rows)),
                      mask_events=int(sum(r["newly_covered"]+r["newly_revealed"] for r in rows)))
    if reaction:
        # Each stored force represents the interval ending at the CSV time.
        # Use the midpoint of each complete interval in the last five periods.
        intervals = rows[n+1:]
        component_y = 2*sum(force(row,True)*complex(math.cos(R*(row["time"]-dt/2)),
                                                    -math.sin(R*(row["time"]-dt/2)))
                            for row in intervals)/len(intervals)
        relative = q.conjugate()*component_y
        result["reaction_force_y_fourier"] = dict(
            amplitude=abs(component_y),
            absolute_phase_rad=math.atan2(component_y.imag,component_y.real),
            phase_relative_to_displacement_rad=math.atan2(relative.imag,relative.real),
            units="solver force at unit density",
            time_alignment="midpoint of each step over periods 2 through 6")
    return rows, result


def study(work, exe, require_equations=False, *, reaction=False, mirror_remap=False):
    mirror_remap = mirror_remap or reaction
    if exe:
        work.mkdir(parents=True)
        run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"],work,"cylinder")
    history = {}
    report = {"trajectories": [], "differences": [], "fsi_force": "reaction" if reaction else "surface",
              "mirror_remap": mirror_remap,
              "reference_force": "constant per step" if reaction else "linear between samples"}
    for n in GRID:
        path = work/f"osc-{n}.csv"
        if exe:
            command = [str(exe),str(CASES/"fsi_cylinder.in"),f"ibm.output={path.name}",f"ibm.red_vel={R}",
                 f"ibm.damp={DAMP}",f"ibm.mu_s={MU}",f"ibm.str_tol={TOL}",
                 f"ibm.steps={6*n}",f"ibm.dt={PERIOD/n}"]
            if mirror_remap:
                command.append("ibm.mirror_remap=1")
            if reaction:
                command.append("ibm.fsi_force=reaction")
            with path.with_suffix(".log").open("x") as log:
                subprocess.run(command, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True)
        history[n], result = audit(path,n,require_equations or exe is not None,reaction=reaction)
        report["trajectories"].append(result)
    for n in GRID[:-1]:
        output = {"coarse": n, "fine": 2*n}
        for key in ("position_y", "velocity_y", "Cd", "Cl"):
            diff = [history[n][i][key]-history[2*n][2*i][key] for i in range(n+1,6*n+1)]
            output[key+"_rms"] = math.sqrt(sum(x*x for x in diff)/len(diff))
        if reaction:
            output["reaction_comparison"] = "each coarse interval versus the mean of its two fine intervals"
            for axis in "xyz":
                key = f"reaction_force_{axis}"
                diff = [history[n][i][key] -
                        .5*(history[2*n][2*i-1][key]+history[2*n][2*i][key])
                        for i in range(n+1,6*n+1)]
                output[key+"_rms"] = math.sqrt(sum(x*x for x in diff)/len(diff))
        report["differences"].append(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--exe", type=Path, help="omit to analyze three completed histories")
    parser.add_argument("--require-equations", action="store_true",
                        help="reject old histories without the signed BDF2 columns")
    parser.add_argument("--reaction", action="store_true",
                        help="audit interval-average reaction feedback and enable mirror remap")
    parser.add_argument("--mirror-remap", action="store_true",
                        help="match surface feedback with mirror remap enabled")
    args = parser.parse_args()
    print(json.dumps(study(args.work.resolve(),args.exe.resolve() if args.exe else None,
                           args.require_equations,reaction=args.reaction,mirror_remap=args.mirror_remap),
                     indent=2,allow_nan=False))
