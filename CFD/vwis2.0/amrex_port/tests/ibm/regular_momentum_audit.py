"""Static -imm 1 Crank-Nicolson convergence, configuration and restart audit."""
import argparse
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, check, close, run
from face_cli_audit import compare, read
from regular_flow_audit import REGULAR, LOADS, CASE

CN = "ibm.momentum_scheme=legacy_cn"


def audit(command, work):
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "mesh")

    def solve(name, n, *opts, first=0, momentum=CN, projection=REGULAR, error=None):
        csv = work/(name+".csv")
        args = [str(CASE), f"ibm.steps={n}", "ibm.output="+csv.name, LOADS]
        args.extend(s for s in (momentum, projection) if s)
        run(command+args+list(opts), work, name, error)
        if not error:
            return read(csv, first, n, True)

    implicit = solve("cn", 4)
    for n, row in enumerate(implicit):
        if n:
            check(1 <= row["momentum_iterations"] <= 40 and 0 <= row["momentum_residual"] <= 1e-12,
                  f"invalid momentum report at {n}")
            check(row["divergence"] <= 1e-10, "projection divergence")
        else:
            check(row["momentum_iterations"] == row["momentum_residual"] == 0, "unexpected seed solve")
        close(row["outlet_flux"], 2., 1.e-12, "outlet")
        close(row["inlet_flux"], 2., 1.e-12, "inlet")
        close(row["wall_flux_error"], implicit[0]["wall_flux_error"], 1.e-14, "inner flux")
    # Include the seed (special outlet handling) and an advanced state with
    # a nonuniform reflected inlet. Change the grid decomposition on restart.
    for n in (0, 2):
        prefix = solve(f"prefix{n}", n, f"ibm.checkpoint=state{n}")
        suffix = solve(f"suffix{n}", 4, f"ibm.restart=state{n}", "ibm.max_grid_size=8", first=n+1)
        compare(implicit, prefix+suffix)
    ordinary = solve("ordinary", 2, momentum="")
    explicit = solve("explicit", 2, momentum="ibm.momentum_scheme=explicit")
    compare(ordinary, explicit)
    check("momentum_iterations" not in ordinary[0], "new fields on old path")
    solve("under", 1, "ibm.momentum_max_iterations=1", "ibm.checkpoint=bad",
          error="legacy_cn momentum did not converge")
    check(not (work/"bad").exists(), "published a failed candidate")
    solve("zero", 1, "ibm.momentum_max_iterations=0", error="positive momentum controls")
    solve("tolerance", 1, "ibm.momentum_tolerance=0", error="positive momentum controls")
    solve("seed", 1, "ibm.regular_start=projected", error="legacy_cn requires")
    solve("fluid", 1, projection="", error="legacy_cn requires")
    solve("spacing", 1, "ibm.prob_hi=4 2.25 0.5", error="equal Cartesian cell sizes")
    solve("switch", 3, "ibm.restart=state2", momentum="", error="incompatible format")
    solve("changed", 3, "ibm.restart=state2", "ibm.momentum_tolerance=1e-8", error="incompatible format")
    solve("unused", 1, "ibm.momentum_tolerance=1e-12", momentum="", error="iteration controls require")
    solve("unknown", 1, momentum="ibm.momentum_scheme=unknown", error="momentum_scheme requires")
    print("CN momentum", [(r["momentum_iterations"], r["momentum_residual"]) for r in implicit])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-root", type=Path, required=True)
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--ranks", type=int, default=1)
    args = p.parse_args()
    check(args.ranks > 0, "invalid rank count")
    prefix = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    with tempfile.TemporaryDirectory(dir=args.work_root) as work:
        audit(prefix+[str(args.exe.resolve())], Path(work))


if __name__ == "__main__":
    main()
