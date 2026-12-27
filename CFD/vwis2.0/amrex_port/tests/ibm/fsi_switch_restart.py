"""Restart on both sides of a mask change driven by the accepted FSI solution."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

from cylinder_audit import CASES, INTEGER_COLUMNS, check, close, run
from fsi_audit import read, translation


def audit(args, work, initial, event, remap):
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "surface")

    def solve(name, command, first, last, *options):
        path = work/f"{name}.csv"
        mode = ["ibm.open_sweep=1"] if args.open_sweep else []
        if args.wall_extrapolation:
            mode.append("ibm.wall_extrapolation=1")
        if args.reaction:
            mode.append("ibm.fsi_force=reaction")
        run(command+[str(CASES/"fsi_cylinder.in"), f"ibm.steps={last}", f"ibm.output={path}",
                     f"ibm.initial_displacement=0 {initial} 0", f"ibm.mirror_remap={int(remap)}",
                     *mode, *options], work, name)
        return read(path, first, last)

    def snapshot(name):
        return [f"ibm.checkpoint={name}"] if args.open_sweep else []

    second = [args.cpu] if args.cpu_only else ["mpiexec", "-n", str(args.ranks), args.mpi]
    third = [args.cpu] if args.cpu_only else [args.cuda]
    ref = solve("reference", [args.cpu], 0, 6, *snapshot("continuous"))
    translation(ref, initial, True, reaction=args.reaction)
    changed = [i for i, row in enumerate(ref) if row["newly_covered"] or row["newly_revealed"]]
    check(changed == [3] and ref[3][event] == 8, "expected an eight-cell switch on step three")
    prefix = solve("cpu", [args.cpu], 0, 2, "ibm.checkpoint=before")
    middle = solve("middle" if args.cpu_only else "mpi", second, 3, 3, "ibm.max_grid_size=8",
                   "ibm.restart=before", "ibm.checkpoint=after")
    tail = solve("tail" if args.cpu_only else "cuda", third, 4, 6, "ibm.max_grid_size=12",
                 "ibm.restart=after", *snapshot("resumed"))
    chain = prefix+middle+tail
    translation(chain, initial, True, reaction=args.reaction)
    maxima = {"structure": 0., "loads": 0., "other": 0.}
    for a, b in zip(chain, ref):
        check(a.keys() == b.keys(), "schema changed on restart")
        for key, value in b.items():
            if key == "projection_iterations":
                continue
            group = "other"
            if key in INTEGER_COLUMNS or key == "fsi_iterations":
                close(a[key], value, 0, key)
            elif "force" in key or "moment" in key or key in ("Cd", "Cl"):
                group = "loads"
            elif key.startswith(("velocity_", "position_", "fsi_")):
                group = "structure"
            maxima[group] = max(maxima[group], abs(a[key]-value))
            close(a[key], value, 1.e-8 if group == "loads" else 2.e-10, key, 1.e-10)
    if args.reaction:
        # Independent cell momentum, pressure and mask checks at the actual
        # FSI switch. No prescribed trajectory is used for these two states.
        from step_budget_audit import load, peak, step
        before = load(work/"before", prefix[-1], args.open_sweep)
        after = load(work/"after", middle[0], args.open_sweep)
        check(("wall-extrapolation-v1" in (work/"after"/"Header").read_text()) == args.wall_extrapolation,
              "wrong wall discretization")
        audit_step = step(before, after, args.open_sweep)
        maxima["reaction_balance"] = peak(audit_step["reaction"]["global_balance"])
        maxima["surface_balance"] = peak(audit_step["surface_after_boundary"])
        maxima["reaction_after_capacity"] = peak(audit_step["reaction_after_capacity"])
        maxima["surface_after_capacity"] = peak(audit_step["momentum_after_capacity"])
    if args.open_sweep:
        from regular_translation_restart import LIMITS, field
        for key in ("Velocity", "Pressure", "Fx", "Fy", "Fz"):
            error = field(work/"continuous", key)-field(work/"resumed", key)
            maxima[key] = float(abs(error).max())
            check(maxima[key] <= LIMITS[key], f"{event}: restart changed {key}")
    keys = ("step", "position_y", "velocity_y", "pressure_force_y", "viscous_force_y",
            "Cd", "Cl", "projection_iterations", "fsi_iterations", "fsi_residual",
            "newly_covered", "newly_revealed")
    if args.reaction:
        keys += ("reaction_force_y",)
    return dict(initial=initial, event=event, mirror_remap=remap, open_sweep=args.open_sweep,
                reaction=args.reaction, wall_extrapolation=args.wall_extrapolation,
                backends="cpu" if args.cpu_only else "cpu-mpi-cuda", max_difference=maxima,
                positions=[r["position_y"] for r in chain[2:5]], lift=[r["Cl"] for r in chain[2:5]],
                reference=[{k: r[k] for k in keys} for r in ref[2:5]],
                resumed=[{k: r[k] for k in keys} for r in chain[2:5]],
                fsi_iterations=[int(r["fsi_iterations"]) for r in chain])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "mpi", "cuda"):
        parser.add_argument("--"+name, type=Path, required=name == "cpu")
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--open-sweep", action="store_true", help="test the coupled open_sweep mode")
    parser.add_argument("--reaction", action="store_true", help="use the discrete interface force for FSI")
    parser.add_argument("--wall-extrapolation", action="store_true", help="extrapolate the viscous wall neighbor")
    parser.add_argument("--cpu-only", action="store_true", help="change box layouts on the CPU")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--work-root", type=Path)
    destination.add_argument("--work", type=Path, help="retain checkpoints, CSVs and summary")
    args = parser.parse_args()
    if not args.cpu_only and (not args.mpi or not args.cuda or args.ranks < 2):
        parser.error("provide MPI and CUDA executables and at least two ranks, or use --cpu-only")
    for name in ("cpu", "mpi", "cuda"):
        if getattr(args, name):
            setattr(args, name, str(getattr(args, name).resolve()))
    if args.work:
        args.work = args.work.resolve()
        args.work.mkdir(parents=True)
    results = []
    for remap in ((True,) if args.open_sweep or args.reaction or args.wall_extrapolation else (False, True)):
        for q, event in ((.0245, "newly_revealed"), (-.027, "newly_covered")):
            if args.work:
                scratch = args.work/(event+("-mirror" if remap else ""))
                scratch.mkdir()
                results.append(audit(args, scratch, q, event, remap))
                (args.work/"summary.json").write_text(json.dumps(results, allow_nan=False, indent=2)+"\n")
            else:
                with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as scratch:
                    results.append(audit(args, Path(scratch), q, event, remap))
    print(json.dumps(results, allow_nan=False, indent=2))
