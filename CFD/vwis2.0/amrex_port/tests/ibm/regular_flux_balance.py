"""Compare startup corner and local forced-cell continuity corrections independently."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
import shutil

from cylinder_audit import CASES, check, close, run
from load_audit import MASS_BALANCE_TOLERANCE, interpolate, rms, refinement_triplet, window_points
from regular_refinement import LEVELS, START, END
from regular_flux_stage import DT, parse

PREVIOUS = ("control", "corner", "layer", "both")
MODES = PREVIOUS+("centered", "combined")


def analyze(mode, rows, reference):
    check(len(rows) == 25, "expected seed and 24 accepted states")
    peak_error = 0.
    for k, r in enumerate(rows):
        check(all(math.isfinite(v) for v in r.values()), "nonfinite wall diagnostic")
        close(r["step"], k, 0, "step")
        close(r["time"], k*DT, 2.e-14, "time")
        close(r["inlet"], 2., 1.e-13, "inlet")
        close(r["outlet"], r["inlet"], MASS_BALANCE_TOLERANCE, "mass balance")
        close(r["net"], 0, 1.e-12, "compatibility")
        close(r["post_div"], r["divergence"], 1.e-13, "independent post divergence")
        close(r["post_wall"], r["wall_flux_error"], 1.e-14, "independent inner flux")
        check(0 <= r["post_div"] <= 1.e-10 and 0 <= r["cn_residual"] <= 1.e-12, "CN/projection")
        if mode in ("layer", "both", "combined"):
            check(r["balance_iterations"] > 0 and r["balance_residual"] <= 5.e-13,
                  "forced layer failed to converge")
            check(r["fixed_forced"] <= 1.e-10 and r["post_interface"] > 0,
                  "invalid corrected layer or closed outer interface")
        else:
            check(r["balance_iterations"] == r["peak_change"] == 0, "unexpected correction")
        if mode == "control" and reference is not None:
            base = reference[k-1][-1] if k else reference[0][0]
            for axis in "xyz":
                for group in ("pressure", "viscous"):
                    field = group+"_"+axis
                    expected = (base["startup_impulse_"+axis]/DT if group == "pressure" and not k
                                else base[field])
                    close(r[field], expected, 1.e-8 if group == "pressure" else 1.e-11, "control force")
                    peak_error = max(peak_error, abs(r[field]-expected))
            for now, old in (("post_div", "regular_div"), ("post_forced", "forced_div"),
                             ("post_wall", "wall"), ("post_interface", "interface_abs"),
                             ("post_asymmetry", "asymmetry")):
                close(r[now], base[old], 1.e-10, "control "+now)
        r["Cd"] = 4*((r["pressure_x"] if k else 0)+r["viscous_x"])
        r["Cl"] = 4*((r["pressure_y"] if k else 0)+r["viscous_y"])

    max_lift = max(abs(r["Cl"])/max(1., abs(r["Cd"])) for r in rows)
    peak = {k: max(abs(r[k]) for r in rows) for k in
            ("post_div", "post_forced", "post_wall", "post_asymmetry", "post_near", "post_exit",
             "balance_iterations", "balance_residual", "peak_change", "cn_residual", "net")}
    total = {key: [math.fsum(row[key+"_"+axis] for row in rows) for axis in "xyz"]
             for key in ("regular_impulse", "layer_impulse")}
    total["startup_pressure"] = [DT*rows[0]["pressure_"+d] for d in "xyz"]
    total["positive_time_pressure"] = [DT*math.fsum(r["pressure_"+d] for r in rows[1:]) for d in "xyz"]
    total["positive_time_viscous"] = [DT*math.fsum(r["viscous_"+d] for r in rows[1:]) for d in "xyz"]
    checks = dict(regular=peak["post_div"] <= 1.e-10, forced=peak["post_forced"] <= 1.e-10,
                  wall=peak["post_wall"] <= 1.e-14, lift=max_lift <= 1.e-10)
    print(mode, "physical", checks, "peak_lift_ratio", max_lift, "maximum", peak, flush=True)
    print(mode, "impulses", total, flush=True)
    for k in (0, 1, 2, 12, 24):
        r = rows[k]
        print(mode, k, *(key+"="+format(r[key], ".9g") for key in (
            "Cd", "Cl", "fixed_div", "post_forced", "predict_asymmetry", "predict_exit",
            "post_near", "post_interface", "pressure_x", "viscous_x")), flush=True)
    return dict(maximum=peak, peak_lift_ratio=max_lift, checks=checks,
                minimum_outer_flux_l1=min(r["post_interface"] for r in rows),
                loads_and_diagnostics=total, samples=[rows[k] for k in (0, 1, 2, 12, 24)],
                previous_force_error=peak_error if mode == "control" and reference is not None else None)


def compare_previous(path, groups):
    checked = {m: 0 for m in PREVIOUS}
    peak = 0.
    with (path/"balance.csv").open(newline="") as stream:
        for raw in csv.DictReader(stream):
            mode = raw.pop("mode")
            row = groups[mode][checked[mode]]
            check(set(row) == set(raw), "previous column mismatch")
            for key, value in raw.items():
                tol = 1.e-8 if key.startswith("pressure_") else 1.e-10
                close(row[key], float(value), tol, "previous "+mode+" "+key)
                peak = max(peak, abs(row[key]-float(value)))
            checked[mode] += 1
    check(all(k == 25 for k in checked.values()), "missing previous steps")
    print("previous maximum absolute difference", peak, flush=True)
    return peak


def groups_from(path, modes):
    groups = {m: [] for m in modes}
    with path.open(newline="") as stream:
        for raw in csv.DictReader(stream):
            mode = raw.pop("mode")
            groups[mode].append({k: float(x) for k, x in raw.items()})
    return groups


def refine(args, work, reference):
    modes = ("control", "combined")
    levels = LEVELS["space"]
    names = ("Cd", "Cl")+tuple(s+"_"+d for s in ("pressure", "viscous", "force") for d in "xyz")
    report = dict(status="INCOMPLETE", levels={}, window=[START, END], trace_rms={})
    histories = {m: [] for m in modes}
    if args.exe:
        work.mkdir()
        run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "mesh")
        check((work/"cylinder.ucd").read_bytes() == (args.space/"cylinder.ucd").read_bytes(),
              "different coarse cylinder")
    try:
        for n, steps in levels:
            check(steps == 24 and DT*steps == END, "wrong time alignment")
            directory = work/f"d{n}"
            if args.exe:
                directory.mkdir()
                if n == 8:
                    shutil.copyfile(args.space/"balance.csv", directory/"balance.csv")
                else:
                    shutil.copyfile(work/"cylinder.ucd", directory/"cylinder.ucd")
                    start = time.monotonic()
                    run([str(args.exe.resolve()), f"study.diameter={n}"], directory, "balance")
                    print("diameter", n, "elapsed", time.monotonic()-start, flush=True)
            groups = groups_from(directory/"balance.csv", MODES if n == 8 else modes)
            samples = report["levels"][n] = {}
            for mode in modes:
                rows = groups[mode]
                samples[mode] = analyze(mode, rows, reference if n == 8 else None)
                for r in rows:
                    for d in "xyz":
                        r["force_"+d] = r["pressure_"+d]+r["viscous_"+d]
                times = [r["time"] for r in rows]
                points = window_points(times, START, END)
                data = {key: [interpolate(times, [r[key] for r in rows], t) for t in points]
                        for key in names}
                histories[mode].append((points, data))
        ratio = levels[1][0]/levels[0][0]
        close(levels[2][0]/levels[1][0], ratio, 1.e-14, "spacing ratio")
        for mode, history in histories.items():
            diffs = []
            for (ta, a), (tb, b) in zip(history, history[1:]):
                check(ta == tb, "spatial samples are misaligned")
                diffs.append({key: rms(ta, [x-y for x, y in zip(a[key], b[key])]) for key in names})
            trace = report["trace_rms"][mode] = {
                k: refinement_triplet([v[k] for v in diffs], ratio, nonnegative=True) for k in names}
            for key in ("Cd", "Cl", "pressure_x", "viscous_x"):
                print("space", mode, key, trace[key], flush=True)
        report["status"] = "DIAGNOSTIC_ONLY"
    finally:
        with (work/("space.json" if args.exe else "space_recheck.json")).open("x") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="regular_flux_stage.py work")
    parser.add_argument("--previous", type=Path, help="four-case balance.csv directory before centered difference")
    parser.add_argument("--space", type=Path, help="refine d12 and d18 using an existing d8 balance directory")
    args = parser.parse_args()
    if args.space and args.previous:
        parser.error("--previous applies to the d8 controls only")
    work = args.work.resolve()
    reference = parse(args.reference/"stages.csv")["clear"]
    if args.space:
        refine(args, work, reference)
        return
    if args.exe:
        work.mkdir()
        run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "mesh")
        check((work/"cylinder.ucd").read_bytes() == (args.reference/"cylinder.ucd").read_bytes(),
              "different cylinder")
        start = time.monotonic()
        run([str(args.exe.resolve())], work, "balance")
        print("wall controls elapsed", time.monotonic()-start, flush=True)
    groups = groups_from(work/"balance.csv", MODES)
    error = compare_previous(args.previous, groups) if args.previous else None
    result = {mode: analyze(mode, rows, reference) for mode, rows in groups.items()}
    for a, b in (("control", "corner"), ("layer", "both"),
                 ("corner", "centered"), ("both", "combined")):
        for key in groups[a][0]:
            close(groups[a][0][key], groups[b][0][key], 1.e-11, "corner changed valid seed "+key)
    path = work/("balance.json" if args.exe else "recheck.json")
    with path.open("x") as out:
        json.dump(dict(status="DIAGNOSTIC_ONLY", modes=result, previous_error=error), out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
