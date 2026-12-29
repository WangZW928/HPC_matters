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
TRANSLATION_COLUMNS = {f"fsi_{state}_residual_{axis}" for state in "qv" for axis in "xyz"}


def read(path, first, last, rotating=False):
    with path.open(encoding="ascii", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or [])
        check(COLUMNS | FSI_COLUMNS <= columns, f"{path}: missing columns")
        check(columns & TRANSLATION_COLUMNS == (set() if rotating else TRANSLATION_COLUMNS),
              f"{path}: missing or unexpected translation equation columns")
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


def translation(rows, q0, strong, viscous_startup=False, *, reaction=False):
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
        for key in TRANSLATION_COLUMNS - {"fsi_q_residual_y", "fsi_v_residual_y"}:
            close(row[key], 0, 0, key)
        if not n:
            for key in TRANSLATION_COLUMNS:
                close(row[key], 0, 0, f"initial {key}")
            continue

        # Solve the two coupled BDF2 equations directly. With this small
        # time step the 23 pseudo-time sweeps agree to rounding accuracy.
        prev = rows[n-1]
        load = row if strong else prev
        # Step zero carries a projected traction, not a completed-step impulse.
        if reaction and load["step"] > 0:
            check(load["reaction_recorded"] == 1, "missing FSI reaction")
            force = load["reaction_force_y"]
        else:
            force = load["viscous_force_y"]
            if strong or n != 1 or not viscous_startup:
                force += load["pressure_force_y"]
        a = 1.5 / DT
        bq = (4*prev["position_y"] - q_old) / (2*DT)
        bv = (4*prev["velocity_y"] - v_old) / (2*DT) + MU*force
        v_ref = (a*bv - R*R*bq) / (a*(a + 2*DAMP*R) + R*R)
        q_ref = (bq + v_ref) / a
        verify_defect(row, max(abs(q-q_ref), abs(v-v_ref)), strong)

        # Independently substitute the committed state and the load used
        # for this step into both BDF2 equations.
        q_defect = (3*q - 4*prev["position_y"] + q_old - 2*DT*v)/3
        acceleration = MU*force - 2*DAMP*R*v - R*R*q
        v_defect = (3*v - 4*prev["velocity_y"] + v_old - 2*DT*acceleration)/3
        close(row["fsi_q_residual_y"], q_defect, 2e-14, "reported BDF2 displacement defect")
        close(row["fsi_v_residual_y"], v_defect, 2e-14, "reported BDF2 velocity defect")
        limit = TOL if strong else 2e-12
        check(max(abs(row["fsi_q_residual_y"]), abs(row["fsi_v_residual_y"])) <= limit,
              "accepted step did not solve both translation equations")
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
        for key in TRANSLATION_COLUMNS & a.keys():
            close(a[key], b[key], 2e-11, f"restart {key}")
        for key in ("pressure_force_y", "viscous_force_y", "pressure_moment_x", "viscous_moment_x"):
            close(a[key], b[key], 1e-8, f"restart {key}", 1e-10)


def verify_startup_and_solver(solve, weak, reference):
    # Explicit projected uses the same initial field, structural force and
    # checkpoint settings as the default.
    explicit = dict(weak, fsi_startup="projected")
    projected = solve("startup_projected", 6, explicit)
    compare_restart(reference, projected)

    viscous_options = dict(weak, fsi_startup="viscous_only")
    viscous = solve("startup_viscous", 6, viscous_options)
    compare_restart(reference[:1], viscous[:1])
    translation(viscous, 0.024, False, viscous_startup=True)
    check(abs(viscous[1]["velocity_y"] - reference[1]["velocity_y"]) > 2e-12,
          "first structural step did not respond to removing startup pressure")

    projected_zero = solve("startup_projected_zero", 0, explicit, extra={"checkpoint": "projected.chk"})
    projected_rest = solve("startup_projected_resumed", 6, weak, first=1,
                           extra={"restart": "projected.chk"})
    compare_restart(reference, projected_zero + projected_rest)

    viscous_zero = solve("startup_viscous_zero", 0, viscous_options, extra={"checkpoint": "viscous.chk"})
    viscous_rest = solve("startup_viscous_resumed", 6, viscous_options, first=1,
                         extra={"restart": "viscous.chk"})
    combined = viscous_zero + viscous_rest
    translation(combined, 0.024, False, viscous_startup=True)
    compare_restart(viscous, combined)

    incompatible = "incompatible format, geometry, surface or configuration"
    solve("startup_change_to_projected", 1, weak, extra={"restart": "viscous.chk"}, error=incompatible)
    solve("startup_change_to_viscous", 1, viscous_options, extra={"restart": "projected.chk"}, error=incompatible)

    direct_options = dict(weak, structure_solve="direct")
    direct = solve("direct", 6, direct_options)
    translation(direct, 0.024, False)
    compare_restart(reference, direct)
    before = solve("direct_checkpoint", 2, direct_options, extra={"checkpoint": "direct.chk"})
    after = solve("direct_restarted", 6, direct_options, first=3, extra={"restart": "direct.chk"})
    compare_restart(direct, before+after)
    solve("direct_to_checked", 3, weak, extra={"restart": "direct.chk"}, error=incompatible)
    solve("checked_to_direct", 1, direct_options, extra={"restart": "projected.chk"}, error=incompatible)
    solve("unknown_structure", 1, weak, extra={"structure_solve": "unknown"},
          error="structure_solve requires checked23 or direct")

    unsupported = "viscous_only requires weak translation with fluid projection"
    solve("startup_strong", 1, viscous_options, extra={"str": 2}, error=unsupported)
    solve("startup_legacy", 1, viscous_options,
          extra={"projection_scheme": "legacy_regular", "load_scheme": "legacy_faces"}, error=unsupported)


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
    verify_startup_and_solver(solve, weak, reference)
    first = solve("before", 2, weak, extra={"checkpoint": "cylinder.chk"})
    rest = solve("after", 6, weak, first=3, extra={"restart": "cylinder.chk", "max_grid_size": 8})
    check(any(r["newly_covered"] + r["newly_revealed"] > 0 for r in rest), "no switch after restart")
    translation(first + rest, 0.024, False)
    compare_restart(reference, first + rest)
    # Reject incompatible flow metadata and invalid application history
    # before creating the plot directory, even when both paths are fresh.
    restart = dict(restart="cylinder.chk", plot_interval=1, plot_dir="retry.plt")
    for label, last, extra, reason in (
        ("mismatch", 6, {"red_vel": R+1}, "incompatible format, geometry, surface or configuration"),
        ("no_steps", 2, {}, "non-increasing final step"),
    ):
        path = solve(label, last, weak, extra={**restart, **extra}, error=reason)
        check(not path.exists() and not (work/"retry.plt").exists(),
              label+" left output after restart rejection")

    strong = dict(weak, initial_displacement="0 0.01 0", str=24, str_tol=TOL,
                  relaxation=0.7, aitken=1)
    coupled = solve("strong", 3, strong)
    translation(coupled, 0.01, True)
    path = solve("failure", 1, strong, extra={"str": 2, "str_tol": 1e-14, "aitken": 0},
                 error="FSI coupling did not converge")
    read(path, 0, 0)
    angular = dict(rfsi=1, rotdir=0, initial_angle=ANGLE, initial_omega=V0,
                   applied_moment=f"{EXTERNAL} 0 0", str=1)
    solve("startup_rotation", 1, angular, extra={"fsi_startup": "viscous_only"},
          rotating=True, error="unconsumed input parameters: ibm.fsi_startup")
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
