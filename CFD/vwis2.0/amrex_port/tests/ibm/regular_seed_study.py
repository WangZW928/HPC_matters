"""Static CN startup study. Compare pressure histories at one shared projected state."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time

from cylinder_audit import CASES, EPS_DIVERGENCE, check, close, run
from face_cli_audit import read
from load_audit import (LOAD_COLUMNS, MASS_BALANCE_TOLERANCE, interpolate,
                        rms, statistics, window_points)
from regular_refinement import END, KEYS, LEVELS, START, TOTALS, compare, inspect

MODES = ("uniform", "keep", "clear")
STRESS = LOAD_COLUMNS[2:]
X = ("Cd", "pressure_force_x", "viscous_force_x")


def paired(path, steps, baseline):
    pair = {mode: [] for mode in MODES[1:]}
    with path.open(newline="") as f:
        for raw in csv.DictReader(f):
            branch = raw.pop("branch")
            r = {k: float(v) for k, v in raw.items()}
            pair[branch].append(r)
    dt = END/steps
    for mode, data in pair.items():
        check(len(data) == steps+1, "incomplete projected history")
        for k, r in enumerate(data):
            context = f"{path.name} {mode} step {k}"
            check(all(math.isfinite(v) for v in r.values()), context+" nonfinite")
            close(r["step"], k, 0, context+" step")
            close(r["time"], k*dt, 2.e-14, context+" time")
            close(r["wetted_area"], baseline[0]["wetted_area"], 1.e-12, context+" area")
            close(r["inlet_flux"], 2., 1.e-13, context+" inlet")
            close(r["outlet_flux"], r["inlet_flux"], MASS_BALANCE_TOLERANCE, context+" outlet")
            close(r["regular_net"], 0., 1.e-12, context+" compatibility")
            close(r["regular_corrected_flux"], 0., 1.e-12, context+" interface")
            check(0 <= r["divergence"] <= EPS_DIVERGENCE and
                  r["initial_divergence"] >= r["divergence"] and
                  0 <= r["projection_iterations"] <= 1000 and r["wall_flux_error"] >= 0,
                  context+" projection")
            check(0 <= r["momentum_residual"] <= 1.e-12 and
                  (1 <= r["momentum_iterations"] <= 40 if k else
                   r["momentum_iterations"] == r["momentum_residual"] == 0), context+" CN")
            check(r["dp_rms"] >= 0, context+" centered pressure difference")
        close(data[0]["wall_flux_error"], baseline[0]["wall_flux_error"], 1.e-14, "seed wall flux")
    keep, clear = pair["keep"][0], pair["clear"][0]
    check(keep["dp_rms"] > 0 and keep["pressure_force_x"] != 0, "no startup impulse")
    for key in STRESS:
        if key.startswith("pressure_"):
            close(clear[key], 0., 0., "nonzero cleared pressure load")
        else:
            close(keep[key], clear[key], 1.e-13, "seed shear changed")
    return pair


def summarize(data, name, startup):
    dt = END/(len(data)-1)
    for r in data:
        for key in TOTALS:
            r[key] = r["pressure_"+key]+r["viscous_"+key]
        r.update(Cd=r["force_x"]/.25, Cl=r["force_y"]/.25)
    times = [r["time"] for r in data]
    points = window_points(times, START, END)
    traces = {k: [interpolate(times, [r[k] for r in data], t) for t in points] for k in KEYS}
    peak = max(abs(r["Cl"])/max(1., abs(r["Cd"])) for r in data)
    wall = max(r["wall_flux_error"] for r in data)
    # In both projected runs the same impulse was applied before t=0.
    # Keep this separate from right-endpoint sums over positive-time steps.
    integral = {k: dt*math.fsum(r[k] for r in data[1:]) for k in STRESS}
    summary = dict(csv=name, dt=dt, startup_impulse=startup, positive_time_integral=integral,
                   integral_with_startup={k: integral[k]+startup.get(k, 0.) for k in STRESS},
                   seed_divergence=data[0]["divergence"], max_wall_flux_error=wall,
                   max_projected_divergence=max(r["divergence"] for r in data[1:]),
                   max_mass_error=max(abs(r["inlet_flux"]-r["outlet_flux"]) for r in data),
                   max_momentum_residual=max(r["momentum_residual"] for r in data),
                   max_wall_after_seed=max(r["wall_flux_error"] for r in data[1:]),
                   peak_normalized_lift=peak, final_wall=data[-1]["wall_flux_error"],
                   default_checks=dict(seed_divergence=data[0]["divergence"] <= EPS_DIVERGENCE,
                                       wall_flux=wall <= 1.e-14, lift_symmetry=peak <= 1.e-10),
                   statistics={k: statistics(points, seq) for k, seq in traces.items()})
    summary["samples"] = [{k: r[k] for k in ("time",)+KEYS}
                          for r in (data[0], data[1], data[round(.005/dt)], data[len(data)//2], data[-1])]
    return summary, points, traces


def study(exe, work, reference, report):
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "mesh")
    check((work/"cylinder.ucd").read_bytes() == (reference/"cylinder.ucd").read_bytes(),
          "different cylinder geometry")
    run([str(exe), "seed.steps=1"], work, "invalid", "unexpected time refinement level")
    histories = {mode: {} for mode in MODES}
    for level in LEVELS["time"]:
        n, steps = level
        label = f"d{n}-s{steps}"
        original = reference/f"on-legacy_cn-{label}.csv"
        inspect(original, n, steps, "legacy_cn", refresh=True)
        baseline = read(original, 0, steps, True)
        start = time.monotonic()
        path = work/(label+".csv")
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            root = Path(tmp)
            shutil.copyfile(work/"cylinder.ucd", root/"cylinder.ucd")
            try:
                run([str(exe), f"seed.steps={steps}"], root, label)
            finally:
                log = root/(label+".log")
                if log.exists():
                    log.rename(work/log.name)
            check("MATCHED_SEED_PAIR REJECTED_REFRESH_MISMATCH" in (work/log.name).read_text(),
                  "missing startup checks")
            (root/"pair.csv").rename(path)
        elapsed = time.monotonic()-start
        rows = paired(path, steps, baseline)
        rows["uniform"] = baseline
        dt = END/steps
        impulse = {k: dt*rows["keep"][0][k] for k in STRESS if k.startswith("pressure_")}
        info = report["levels"][label] = {"elapsed_seconds": elapsed}
        for mode in MODES:
            uniform = mode == "uniform"
            result = summarize(rows[mode], str(original) if uniform else path.name,
                               {} if uniform else impulse)
            histories[mode][level] = result
            info[mode] = result[0]
            print(label, mode, "Jp_x", info[mode]["integral_with_startup"]["pressure_force_x"],
                  "Cd", [r["Cd"] for r in info[mode]["samples"]], info[mode]["default_checks"], flush=True)
        _, points, keep = histories["keep"][level]
        clear = histories["clear"][level][2]
        info["keep_minus_clear"] = dict(
            centered_field_rms=[(r["time"], r["dp_rms"]) for r in rows["keep"]],
            max_abs_pressure_offset=max(abs(r["dp_mean"]) for r in rows["keep"]),
            trace_rms={k: rms(points, [a-b for a, b in zip(keep[k], clear[k])]) for k in KEYS})
        print(label, "seconds", elapsed, "startup Jp_x", impulse["pressure_force_x"],
              "paired RMS", [info["keep_minus_clear"]["trace_rms"][k] for k in X], flush=True)
    for mode, case in histories.items():
        result = report["time"][mode] = compare(case, "time")
        for k in X:
            print(mode, k, result["trace_rms"][k], flush=True)


def rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def compare_backends(job):
    directories = [job/f"{backend}-seed-data" for backend in ("cpu", "cuda")]
    reports = [json.loads((d/"seed.json").read_text()) for d in directories]
    check(all(r["status"] == "DIAGNOSTIC_ONLY" for r in reports), "incomplete startup study")
    peak = {}

    def measure(a, b, field, tolerance):
        error = abs(a-b)
        close(a, b, tolerance, field)
        peak[field] = max(peak.get(field, 0.), error)

    for n, steps in LEVELS["time"]:
        label = f"d{n}-s{steps}"
        cpu, gpu = [rows(d/(label+".csv")) for d in directories]
        check(len(cpu) == len(gpu) == 2*(steps+1), "different accepted step count")
        for a, b in zip(cpu, gpu):
            check(a["branch"] == b["branch"] and a["step"] == b["step"], "different pair order")
            for key in STRESS+("dp_rms", "dp_mean"):
                measure(float(a[key]), float(b[key]), key, 1.e-8)
            for key in ("time", "wall_flux_error", "inlet_flux", "outlet_flux"):
                measure(float(a[key]), float(b[key]), key, 1.e-10)
        for mode in MODES:
            a, b = [r["levels"][label][mode] for r in reports]
            check(a["default_checks"] == b["default_checks"], "different physical checks")
            for key in ("startup_impulse", "positive_time_integral", "integral_with_startup"):
                check(set(a[key]) == set(b[key]), "different accounting fields")
                for component in a[key]:
                    measure(a[key][component], b[key][component], key, 1.e-9)
    print(json.dumps({"comparison": "CPU_CUDA", "maximum_absolute_difference": peak}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-backends", type=Path, help="only compare CPU and CUDA job output")
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--reference", type=Path, help="regular_refresh_audit output")
    parser.add_argument("--work", type=Path, help="fresh directory")
    args = parser.parse_args()
    if args.compare_backends:
        if args.exe or args.reference or args.work:
            parser.error("--compare-backends takes the job directory only")
        compare_backends(args.compare_backends)
        return
    if not (args.exe and args.reference and args.work):
        parser.error("require --exe, --reference and --work")
    work = args.work.resolve()
    work.mkdir()
    report = dict(status="INCOMPLETE", levels={}, time={}, window=[START, END])
    try:
        study(args.exe.resolve(), work, args.reference.resolve(), report)
        report["status"] = "DIAGNOSTIC_ONLY"
    finally:
        with (work/"seed.json").open("x") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")


if __name__ == "__main__":
    main()
