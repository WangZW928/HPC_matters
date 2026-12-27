"""Static regular CN transverse-gradient and startup-corner checks."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

from cylinder_audit import CASES, check, close, run
from face_cli_audit import compare as compare_rows, read
from legacy_imm_audit import CASE, OPTIONS, compare_checkpoint, compare_default
from load_audit import rms
from regular_refinement import END, KEYS, LEVELS, compare, inspect


def controls(command, work):
    def solve(name, symmetry=1, steps=4, *, start=None, error=None, **extra):
        params = dict(OPTIONS, output=name+".csv", steps=steps, checkpoint=name+".chk", max_grid_size=16)
        if symmetry is not None:
            params["regular_symmetry"] = symmetry
        first = 0
        if start:
            params.update(restart=start+".chk", max_grid_size=8)
            history = (work/params["restart"]/"Header").read_text().splitlines()
            first = int(json.loads(history[-1]).split()[1])+1
        params.update(extra)
        run(command+[str(CASE)]+[f"ibm.{k}={v}" for k, v in params.items()], work, name, error)
        chk = work/params["checkpoint"]
        if error:
            check(not chk.exists(), name+" published a rejected checkpoint")
            return
        header = (chk/"Header").read_text().splitlines()
        check((" regular-symmetry-v1" in header[5]) == bool(symmetry), "wrong symmetry contract")
        return read(work/params["output"], first, steps, True)

    for refresh in (0, 1):
        label = f"refresh{refresh}"
        opts = dict(regular_refresh=refresh)
        native = solve(label+"-native", None, **opts)
        off = solve(label+"-off", 0, **opts)
        compare_rows(native, off)
        a, b = (work/f"{label}-{suffix}.chk" for suffix in ("native", "off"))
        compare_default(a, b, native, off)
        compare_checkpoint(a, b)
        corrected = solve(label, **opts)
        compare_rows(native[:1], corrected[:1])
        check(max(abs(r["Cl"]) for r in native) > 1.e-8, "missing asymmetric control")
        check(max(abs(r["Cl"])/max(1., abs(r["Cd"])) for r in corrected) <= 1.e-10,
              "centered cylinder lift")
        check(corrected[0]["regular_projected"] == 0 and corrected[0]["divergence"] > 0,
              "uniform startup changed")
        for r in corrected[1:]:
            check(r["regular_projected"] == 1 and 0 <= r["divergence"] <= 1.e-10
                  and 0 <= r["momentum_residual"] <= 1.e-12, "CN or pressure residual")
            close(r["regular_net"], 0., 1.e-12, "mass balance")
        for n in (0, 2):
            prefix = label+f"-{n}"
            early = solve(prefix, steps=n, **opts)
            late = solve(prefix+"-next", start=prefix, **opts)
            compare_rows(corrected, early+late)
            compare_checkpoint(work/(label+".chk"), work/(prefix+"-next.chk"))
        solve(label+"-cross", 0, start=label+"-2", error="incompatible format", **opts)
        solve(label+"-reverse", start=label+"-off", steps=5, error="incompatible format", **opts)

    # Reflect an offset cylinder, including the moment center. A polar
    # vector and an axial vector have opposite parity under reflection.
    hi = solve("above", offset="0 .125 0", regular_refresh=1)
    lo = solve("below", offset="0 -.125 0", regular_refresh=1)
    check(max(abs(r["Cl"]) for r in hi) > 1.e-6, "offset cylinder lost transverse force")
    for a, b in zip(hi, lo):
        for stress in ("pressure", "viscous"):
            for kind in ("force", "moment"):
                for axis in "xyz":
                    sign = -1 if (kind == "moment") != (axis == "y") else 1
                    key = f"{stress}_{kind}_{axis}"
                    close(a[key], sign*b[key], 1.e-8 if stress == "pressure" else 1.e-11,
                          "offset reflection "+key)
    solve("invalid", 2, error="regular_symmetry requires 0 or 1")
    solve("vector", "0 1", error="one value for ibm.regular_symmetry")
    for label, opts in (("explicit", dict(momentum_scheme="explicit")),
                        ("fluid", dict(projection_scheme="fluid")),
                        ("projected", dict(regular_start="projected")),
                        ("outlet", dict(legacy_imm=2)), ("sealed", dict(legacy_imm=3))):
        solve(label, error="regular_symmetry requires stationary", **opts)
    solve("motion", fsi=1, dgf="1 0 0", red_vel=2, mu_s=.01, damp=.1, str=1,
          regular_translation="moving_wall", error="regular_symmetry requires a stationary body")
    print("MATCHED_REGULAR_SYMMETRY_CONTROLS", "offset peak Cl", max(abs(r["Cl"]) for r in hi),
          flush=True)


def refinement(command, work, reference, refresh):
    mode = "on" if refresh else "off"
    control, symmetry, changes, differences = {}, {}, {}, {}
    for n, steps in LEVELS["space"]:
        name = f"{mode}-legacy_cn-d{n}-s{steps}"
        original = reference/(name+".csv")
        control[n, steps] = inspect(original, n, steps, "legacy_cn", refresh=refresh)
        params = dict(OPTIONS, regular_refresh=int(refresh), regular_symmetry=1, output=name+".csv",
                      n_cell=f"{6*n} {4*n} {n//2}", steps=steps, dt=END/steps)
        if n == 8:
            disabled = dict(params, regular_symmetry=0, output="disabled-"+name+".csv")
            run(command+[str(CASE)]+[f"ibm.{k}={v}" for k, v in disabled.items()], work, "disabled-"+name)
            old = read(original, 0, steps, True)
            replay = read(work/disabled["output"], 0, steps, True)
            compare_rows(old, replay)
            check(all(a.keys() == b.keys() for a, b in zip(old, replay)), "disabled columns changed")
            differences = {key: max(abs(a[key]-b[key]) for a, b in zip(old, replay)) for key in old[0]}
            print(mode, "disabled full history maximum", max(differences.values()), flush=True)
        start = time.monotonic()
        run(command+[str(CASE)]+[f"ibm.{k}={v}" for k, v in params.items()], work, name)
        elapsed = time.monotonic()-start
        path = work/(name+".csv")
        new = symmetry[n, steps] = inspect(path, n, steps, "legacy_cn", refresh=refresh)
        compare_rows(read(original, 0, steps, True)[:1], read(path, 0, steps, True)[:1])
        before, t0, u = control[n, steps]
        after, t1, v = new
        check(t0 == t1, "different sampling times")
        changes[n] = dict(before=before, after=after, elapsed_seconds=elapsed,
                          window_rms={k: rms(t0, [a-b for a, b in zip(u[k], v[k])]) for k in KEYS})
        print(mode, n, "seconds", elapsed, "lift ratio", after["peak_normalized_lift"],
              "checks", after["default_checks"], flush=True)
        print("on minus off RMS", changes[n]["window_rms"], flush=True)
    result = dict(levels=changes, disabled_max_difference=differences, original=compare(control, "space"),
                  corrected=compare(symmetry, "space"))
    for flag in ("original", "corrected"):
        for key in ("Cd", "Cl", "pressure_force_x", "viscous_force_x", "moment_z"):
            print(mode, flag, key, result[flag]["trace_rms"][key], flush=True)
    return result


def drag_series(command, work, grids):
    """Compare equal grid ratios without requiring an uncorrected reference run."""
    steps = 24
    levels = [(n, steps) for n in grids]
    result = {}
    for refresh, mode in enumerate(("frozen", "refresh")):
        history = {}
        for n, count in levels:
            name = f"{mode}-{n}"
            params = dict(OPTIONS, regular_symmetry=1, regular_refresh=refresh, output=name+".csv",
                          n_cell=f"{6*n} {4*n} {n//2}", max_grid_size=64, steps=count, dt=END/count)
            run(command+[str(CASE)]+[f"ibm.{k}={v}" for k, v in params.items()], work, name)
            history[n, count] = inspect(work/params["output"], n, count, "legacy_cn", refresh=bool(refresh))
        entry = compare(history, "space", levels=levels)
        entry["checks"] = [history[level][0] for level in levels]
        result[mode] = entry
        print(mode, "Cd", entry["trace_rms"]["Cd"], flush=True)
    decreases = all(entry["trace_rms"]["Cd"]["trend"] == "decreasing_difference"
                    for entry in result.values())
    result["drag_decreases"] = decreases
    with (work/"drag.json").open("x") as out:
        json.dump(result, out, allow_nan=False, indent=2)
        out.write("\n")
    return decreases


def audit(args, work):
    prefix = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    cmd = prefix+[str(args.exe.resolve())]
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "mesh")
    if args.drag_grids:
        decreases = drag_series(cmd, work, args.drag_grids)
        if args.require_drag_decrease:
            check(decreases, "drag RMS differences must decrease with both forcing updates")
        return
    controls(cmd, work)
    if args.space:
        check((work/"cylinder.ucd").read_bytes() == (args.reference/"cylinder.ucd").read_bytes(),
              "baseline geometry changed")
        result = {"status": "INCOMPLETE"}
        try:
            for refresh in (False, True):
                result["refresh" if refresh else "frozen"] = refinement(cmd, work, args.reference, refresh)
            result["status"] = "DIAGNOSTIC_ONLY"
        finally:
            with (work/"symmetry.json").open("x") as out:
                json.dump(result, out, indent=2, allow_nan=False)
                out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--work", type=Path, help="new directory to retain results")
    group.add_argument("--work-root", type=Path, help="parent of a temporary directory")
    parser.add_argument("--ranks", type=int, default=1)
    studies = parser.add_mutually_exclusive_group()
    studies.add_argument("--space", action="store_true")
    studies.add_argument("--drag-grids", nargs=3, type=int, metavar=("COARSE", "MIDDLE", "FINE"),
                         help="run two fixed-window drag series with an equal grid ratio")
    parser.add_argument("--require-drag-decrease", action="store_true",
                        help="require decreasing Cd RMS differences in both --drag-grids series")
    parser.add_argument("--reference", type=Path, help="regular_refresh_audit output from this backend")
    args = parser.parse_args()
    if args.ranks < 1 or args.space != bool(args.reference):
        parser.error("use positive ranks and supply --space and --reference together")
    if args.require_drag_decrease and not args.drag_grids:
        parser.error("--require-drag-decrease needs --drag-grids")
    if args.drag_grids:
        a, b, c = args.drag_grids
        if not (8 <= a < b < c and a*c == b*b and all(n % 2 == 0 for n in args.drag_grids)):
            parser.error("use three increasing even resolutions >= 8 with equal refinement ratios")
    if args.work_root:
        with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as tmp:
            audit(args, Path(tmp))
    else:
        path = args.work.resolve()
        path.mkdir()
        audit(args, path)
