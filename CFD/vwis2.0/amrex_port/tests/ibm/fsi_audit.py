"""Exercise VWiS FSI feedback, coupling rejection and cross-layout restart."""

import argparse
import csv
import math
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, COLUMNS, DT, NZ, check, close, polygon_mask, run


R = 2.0
DAMP = 0.1
MU = 0.01
TOL = 1e-9
V0 = 0.1
ANGLE = 0.07
EXTERNAL = 0.03
FSI_COLUMNS = {"fsi_iterations", "fsi_residual", "fsi_angle", "fsi_omega"}


def read(path, first, last, rotating=False):
    with path.open(encoding="ascii", newline="") as stream:
        reader = csv.DictReader(stream)
        check(COLUMNS | FSI_COLUMNS <= set(reader.fieldnames or []), f"{path}: missing columns")
        rows = [{k: float(v) for k, v in row.items()} for row in reader]
    check(len(rows) == last - first + 1, f"{path}: wrong count of accepted steps")
    for n, row in enumerate(rows, first):
        check(all(math.isfinite(x) for x in row.values()), f"{path}: nonfinite at step {n}")
        close(row["step"], n, 0, f"{path}: step")
        close(row["time"], n * (0.01 if rotating else DT), 1e-14, f"{path}: time")
        check(0 <= row["divergence"] <= (1e-9 if rotating else 1e-10), f"{path}: projection")
        close(row["wall_flux_error"], 0, 2e-12, f"{path}: wall flux")
        check(row["solid"] > 0 and row["forced"] > 0, f"{path}: unresolved body")
        check(row["fsi_iterations"].is_integer() and row["fsi_residual"] >= 0, f"{path}: FSI")
    return rows


def verify_defect(row, defect, strong):
    if strong:
        close(row["fsi_residual"], defect, 2e-12, "actual load fixed-point defect")
        check(row["fsi_residual"] <= TOL and defect <= TOL + 2e-12, "premature convergence")
        check(1 <= row["fsi_iterations"] <= 24, "strong iteration limit")
    else:
        check(row["fsi_iterations"] == 1, "weak coupling repeated a physical step")
        close(defect, 0, 2e-12, "weak load history")


def translation(rows, q0, strong):
    close(rows[0]["position_y"], q0, 1e-15, "initial displacement")
    close(rows[0]["velocity_y"], V0, 1e-15, "initial velocity")
    q_old, v_old = q0 - DT*V0, V0
    previous_mask = None
    for n, row in enumerate(rows):
        q, v = row["position_y"], row["velocity_y"]
        for key in ("position_x", "velocity_x", "velocity_z", "fsi_angle", "fsi_omega"):
            close(row[key], 0, 1e-15, key)
        close(row["position_z"], 0.25, 1e-15, "cylinder center")
        mask, near = polygon_mask(q)
        close(row["solid"], len(mask)*NZ, 0, "moving solid mask")
        close(row["forced"], len(near)*NZ, 0, "moving forced mask")
        if previous_mask is not None:
            close(row["newly_covered"], len(mask - previous_mask)*NZ, 0, "covered cells")
            close(row["newly_revealed"], len(previous_mask - mask)*NZ, 0, "revealed cells")
        previous_mask = mask
        if not n:
            continue

        # Solve the two coupled BDF2 equations directly. With this small
        # time step the 23 pseudo-time sweeps agree to rounding accuracy.
        prev = rows[n-1]
        load = row if strong else prev
        force = load["pressure_force_y"] + load["viscous_force_y"]
        a = 1.5 / DT
        bq = (4*prev["position_y"] - q_old) / (2*DT)
        bv = (4*prev["velocity_y"] - v_old) / (2*DT) + MU*force
        v_ref = (a*bv - R*R*bq) / (a*(a + 2*DAMP*R) + R*R)
        q_ref = (bq + v_ref) / a
        verify_defect(row, max(abs(q-q_ref), abs(v-v_ref)), strong)
        q_old, v_old = prev["position_y"], prev["velocity_y"]
    if strong:
        check(any(r["fsi_iterations"] > 1 for r in rows[1:]), "missing coupling iterations")
    check(any(abs(r["pressure_force_y"]) > 1e-5 for r in rows[1:]), "missing fluid load")


def rotation(rows, strong=False):
    dt = 0.01
    close(rows[0]["fsi_angle"], ANGLE, 1e-15, "initial angle")
    close(rows[0]["fsi_omega"], V0, 1e-15, "initial angular speed")
    previous_moment = 0.0
    for old, new in zip(rows, rows[1:]):
        load = new if strong else old
        moment = load["pressure_moment_x"] + load["viscous_moment_x"]
        torque = (moment+previous_moment)/2 + EXTERNAL
        mid = (new["fsi_omega"] + old["fsi_omega"])/2
        impulse = dt*(MU*torque - 2*DAMP*mid)
        verify_defect(new, abs(new["fsi_omega"]-old["fsi_omega"]-impulse), strong)
        close(new["fsi_angle"]-old["fsi_angle"], dt*mid, 2e-12, "angular travel")
        previous_moment = moment
    check(abs(previous_moment) > 1e-5, "missing fluid torque")


def compare_restart(reference, split):
    check(len(reference) == len(split), "restart changed trajectory length")
    for a, b in zip(reference, split):
        for key in ("step", "solid", "forced", "newly_covered", "newly_revealed"):
            close(a[key], b[key], 0, f"restart {key}")
        for key in ("position_y", "velocity_y", "fsi_angle", "fsi_omega"):
            close(a[key], b[key], 2e-11, f"restart {key}")
        for key in ("pressure_force_y", "viscous_force_y", "pressure_moment_x", "viscous_moment_x"):
            close(a[key], b[key], 1e-8, f"restart {key}", 1e-10)


def audit(command, work):
    for shape in ("cylinder", "rotor"):
        run([sys.executable, "-B", str(CASES/f"make_{shape}.py"), f"{shape}.ucd"], work, shape)
    # Omit the separate prescribed-speed shaft inputs for legacy rfsi.
    rotor = (CASES/"rotor.in").read_text(encoding="ascii")
    (work/"rfsi.in").write_text("".join(s for s in rotor.splitlines(True)
                                      if not s.startswith("ibm.rotor_")), encoding="ascii")

    def solve(label, steps, options, first=0, extra=None, rotating=False, error=None):
        path = work/f"{label}.csv"
        case = work/"rfsi.in" if rotating else CASES/"static_cylinder.in"
        inputs = dict(steps=steps, output=path.name, red_vel=R, damp=DAMP, mu_s=MU)
        inputs.update(options)
        inputs.update(extra or {})
        run(command + [str(case)] + [f"ibm.{k}={v}" for k, v in inputs.items()], work, label, error)
        if error:
            return path
        return read(path, first, steps, rotating)

    # With this initial displacement the silhouette changes shortly after
    # the split, testing both old geometry and two-level structure history.
    weak = dict(fsi=1, dgf="0 1 0", initial_displacement="0 0.024 0",
                initial_velocity=f"0 {V0} 0", str=1)
    reference = solve("weak", 6, weak)
    translation(reference, 0.024, False)
    first = solve("before", 2, weak, extra={"checkpoint": "cylinder.chk"})
    rest = solve("after", 6, weak, first=3, extra={"restart": "cylinder.chk", "max_grid_size": 8})
    check(any(r["newly_covered"] + r["newly_revealed"] > 0 for r in rest), "no switch after restart")
    translation(first + rest, 0.024, False)
    compare_restart(reference, first + rest)
    solve("mismatch", 6, weak, extra={"restart": "cylinder.chk", "red_vel": R+1},
          error="incompatible format, geometry, surface or configuration")

    strong = dict(weak, initial_displacement="0 0.01 0", str=24, str_tol=TOL,
                  relaxation=0.7, aitken=1)
    coupled = solve("strong", 3, strong)
    translation(coupled, 0.01, True)
    path = solve("failure", 1, strong, extra={"str": 2, "str_tol": 1e-14, "aitken": 0},
                 error="FSI coupling did not converge")
    read(path, 0, 0)
    angular = dict(rfsi=1, rotdir=0, initial_angle=ANGLE, initial_omega=V0,
                   applied_moment=f"{EXTERNAL} 0 0", str=1)
    rotating = solve("angular", 3, angular, rotating=True)
    rotation(rotating)
    stiff = dict(angular, str=24, str_tol=TOL, relaxation=0.7, aitken=1)
    strong_spin = solve("strong_spin", 3, stiff, rotating=True)
    rotation(strong_spin, True)
    check(any(r["fsi_iterations"] > 1 for r in strong_spin), "strong rotation never iterated")
    cut = solve("strong_a", 1, stiff, rotating=True, extra={"checkpoint": "strong.chk"})
    suffix = solve("strong_b", 3, stiff, first=2, rotating=True,
                   extra={"restart": "strong.chk", "max_grid_size": 12})
    rotation(cut + suffix, True)
    compare_restart(strong_spin, cut + suffix)
    initial = solve("spin_before", 1, angular, rotating=True, extra={"checkpoint": "spin.chk"})
    resumed = solve("spin_after", 3, angular, first=2, rotating=True,
                    extra={"restart": "spin.chk", "max_grid_size": 12})
    rotation(initial + resumed)
    compare_restart(rotating, initial + resumed)
    print("FSI audit passed. Weak y, strong iteration counts, final omega",
          reference[-1]["position_y"], [int(r["fsi_iterations"]) for r in coupled[1:]],
          rotating[-1]["fsi_omega"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--mpi-exec", default="mpiexec")
    parser.add_argument("--mpi-numproc-flag", default="-n")
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("provide positive --ranks")
    launch = [] if args.ranks == 1 else [args.mpi_exec, args.mpi_numproc_flag, str(args.ranks)]
    with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as directory:
        audit(launch + [str(args.exe.resolve())], Path(directory))
