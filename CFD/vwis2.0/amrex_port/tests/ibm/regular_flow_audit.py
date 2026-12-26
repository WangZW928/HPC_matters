"""Audit the stationary regular-cell IBM option and its restart contract."""

import argparse
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, COLUMNS, DT, check, close, run
from face_cli_audit import RAW, compare, read


EXTRA = {"regular_projected", "regular_rejected_stencils", "regular_raw_flux",
         "regular_selected_area", "regular_corrected_flux", "regular_outlet_change",
         "regular_net"}
REGULAR = "ibm.projection_scheme=legacy_regular"
LOADS = "ibm.load_scheme=legacy_faces"
CASE = CASES/"static_cylinder.in"


def audit(command, work):
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "surface")

    def execute(name, steps, *extra, first=0, scheme=REGULAR, loads=LOADS, case=CASE, error=None):
        output = work/(name+".csv")
        options = [str(case), f"ibm.steps={steps}", f"ibm.output={output.name}"]
        options += [s for s in (scheme, loads) if s]
        run(command+options+list(extra), work, name, error)
        if not error:
            records = read(output, first, steps, True)
            expected = COLUMNS | RAW | (EXTRA if scheme == REGULAR else set())
            check(set(records[0]) == expected, name+" CSV schema differs")
            return records

    base = execute("uniform", 3)
    for step, row in enumerate(base):
        close(row["time"], step*DT, 1.e-14, "physical time")
        check((row["fluid"], row["forced"], row["solid"]) == (5792, 144, 208), "incorrect IBM mask")
        close(row["fallback_stencils"], 0, 0, "unexpected fallback to mirror scheme")
        close(row["regular_projected"], int(step > 0), 0, "startup projection")
        close(row["regular_rejected_stencils"], 0 if step else 32, 0, "first triangle rejection")
        close(row["inlet_flux"], 2, 1.e-12, "inlet")
        close(row["outlet_flux"], 2, 1.e-12, "outlet")
        close(row["regular_net"], 0., 1.e-12, "compatibility")
        close(row["regular_selected_area"], 1.25, 0, "effective correction area")
        close(row["regular_corrected_flux"], 0., 1.e-12, "repaired IBM flux")
        check(row["wall_flux_error"] > 1.e-3, "lost forced-to-solid seed flux")
        close(row["wall_flux_error"], base[0]["wall_flux_error"], 1.e-14, "solid interface drift")
        if step:
            check(row["projection_iterations"] > 0 and row["divergence"] <= 1.e-10,
                  "regular projection failed")
        else:
            check(row["projection_iterations"] == 0 and row["divergence"] > 1.e-2,
                  "uniform startup must expose its actual pre-projection divergence")
            close(row["pressure_force_x"], 0., 0., "initial pressure")
            close(row["viscous_force_x"], .1289979375, 2.e-8, "native initial force")

    for n in (0, 1):
        prefix = execute(f"early{n}", n, "ibm.regular_start=uniform", f"ibm.checkpoint=state{n}")
        suffix = execute(f"continued{n}", 3, f"ibm.restart=state{n}", "ibm.max_grid_size=8", first=n+1)
        compare(base, prefix+suffix)

    shifted = execute("projected", 1, "ibm.regular_start=projected")
    check(shifted[0]["regular_projected"] == 1 and shifted[0]["projection_iterations"] > 0
          and shifted[0]["divergence"] <= 1.e-10 and abs(shifted[0]["pressure_force_x"]) > .1,
          "projected diagnostic startup omitted pressure projection")
    execute("standard", 0, scheme="ibm.projection_scheme=fluid")
    execute("cross_start", 2, "ibm.restart=state1", "ibm.regular_start=projected",
            error="incompatible format")
    execute("cross_mode", 2, "ibm.restart=state1", scheme=None, error="incompatible format")
    execute("no_load", 0, loads=None, error="requires explicit ibm.load_scheme=legacy_faces")
    execute("wrong_mode", 0, scheme="ibm.projection_scheme=other", error="ibm.projection_scheme requires")
    execute("wrong_start", 0, "ibm.regular_start=other", error="ibm.regular_start requires")
    execute("fluid_start", 0, "ibm.regular_start=uniform", scheme=None, error="ibm.regular_start requires")
    execute("unequal", 0, "ibm.n_cell=48 32 8", error="requires equal Cartesian cell sizes")
    execute("pair", 0, case=CASES/"tandem.in", error="requires one fixed body")
    execute("moving", 0, "ibm.motion_amplitude=0 .01 0", "ibm.motion_period=1",
            error="requires one fixed body")
    execute("thin", 0, "ibm.thin=1", error="across a thin IBM body")
    for option in ("wallfunction", "mirror_remap", "stationary_increment", "persistent_increment"):
        execute(option, 0, f"ibm.{option}=1", error="legacy_regular requires one fixed")
    execute("failed", 1, "ibm.projection_max_iterations=1", "ibm.checkpoint=unaccepted",
            error="did not converge")
    compare(base[:1], read(work/"failed.csv", 0, 0, True))
    check(not (work/"unaccepted").exists(), "checkpoint written after failed projection")
    print("Regular IBM flow passed", base[0]["viscous_force_x"], base[-1]["divergence"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("require positive --ranks")
    launch = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as directory:
        audit(launch+[str(args.exe.resolve())], Path(directory))
