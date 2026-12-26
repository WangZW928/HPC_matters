"""Attribute the regular CN pressure increment using independently projected stage copies."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time

from cylinder_audit import CASES, check, close, run
from face_cli_audit import read
from load_audit import MASS_BALANCE_TOLERANCE

STEPS = {"uniform": 24, "clear": 24, "frozen": 4, "sealed": 4}
PHASES = ("old", "refresh", "predict", "project")
DT = .005


def parse(path):
    cases = {m: [] for m in STEPS}
    with path.open(newline="") as source:
        for raw in csv.DictReader(source):
            mode, phase = raw.pop("mode"), raw.pop("phase")
            row = {k: float(v) for k, v in raw.items()}
            check(all(math.isfinite(v) for v in row.values()), "nonfinite flow diagnostic")
            seq = cases[mode]
            check(phase == PHASES[len(seq) % 4] and row["step"] == len(seq)//4+1, "stage order")
            close(row["regular_div"], row["divergence"], 1.e-13, "independent divergence")
            close(row["wall"], row["wall_flux_error"], 1.e-14, "independent inner flux")
            close(row["inlet"], 2., 1.e-13, "inlet flux")
            check(0 <= row["cn_residual"] <= 1.e-12, "momentum solve")
            if phase == "project":
                close(row["net"], 0., 1.e-12, "regular compatibility")
                close(row["inlet"], row["outlet"], MASS_BALANCE_TOLERANCE, "mass balance")
                check(row["regular_div"] <= 1.e-10, "regular pressure projection")
            seq.append(row)
            if mode == "sealed":
                check(row["wall"] == row["interface_abs"] == row["forced_div"] == 0,
                      "legacy_imm=3 opened a forced face")
    for mode, rows in cases.items():
        check(len(rows) == 4*STEPS[mode], "missing stage")
        cases[mode] = [rows[k:k+4] for k in range(0, len(rows), 4)]
    return cases


def forces(r, part):
    return [r[part+"_"+axis] for axis in "xyz"]


def decompose(case):
    # P(q) is the increment force from a separate regular pressure solve
    # (including its own volume repair). Keep the observed order of stages,
    # as clipped faces can change. Do not add any probe to the time integral.
    parts = []
    for old, refresh, predict, post in case:
        step = int(post["step"])
        split = {}
        for axis in "xyz":
            c = [r["increment_"+axis] for r in (old, refresh, predict)]
            values = [c[0], c[1]-c[0], c[2]-c[1]]
            total = post["pressure_"+axis]-old["pressure_"+axis]
            close(math.fsum(values), total, 1.e-8, "pressure load increment "+axis)
            split[axis] = values
        parts.append(dict(step=step, time=DT*step, increments=split))
    last = [c[-1] for c in case]
    peak = max(abs(r["pressure_y"]+r["viscous_y"])/max(.25, abs(r["pressure_x"]+r["viscous_x"]))
               for r in [case[0][0]]+last)
    start = forces(last[0], "startup_impulse")
    positive = [DT*math.fsum(r["pressure_"+d] for r in last) for d in "xyz"]
    wall = max(r["wall"] for r in [case[0][0]]+last)
    return dict(contributions=parts, startup_impulse=start, positive_time_pressure_integral=positive,
                pressure_integral_with_startup=[a+b for a, b in zip(start, positive)],
                peak_normalized_lift=peak, peak_wall_flux=wall, wall_pass=wall <= 1.e-14,
                symmetry_pass=peak <= 1.e-10, seed_pass=case[0][0]["regular_div"] <= 1.e-10,
                max_post={k: max(abs(r[k]) for r in last) for k in (
                    "regular_div", "forced_div", "net", "cn_residual", "u_error", "q_error", "p_error")})


def existing(case, reference):
    history = [case[0][0]]+[c[-1] for c in case]
    check(len(history) == len(reference), "wrong reference length")
    peak = 0.
    for step, (r, previous) in enumerate(zip(history, reference)):
        close(float(previous["time"]), DT*step, 2.e-14, "reference time")
        for part in ("pressure", "viscous"):
            for d in "xyz":
                a, b = r[part+"_"+d], float(previous[part+"_force_"+d])
                close(a, b, 1.e-8, "previous accepted load")
                peak = max(peak, abs(a-b))
        close(r["wall"], float(previous["wall_flux_error"]), 1.e-12, "previous wall flux")
    return peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, help="omit to recheck existing stages.csv")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--baseline", type=Path, help="regular_refresh_audit.py work directory")
    parser.add_argument("--seed", type=Path, help="regular_seed_study.py work directory")
    args = parser.parse_args()
    work = args.work.resolve()
    if args.exe:
        work.mkdir()
        run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "mesh")
        start = time.monotonic()
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            root = Path(tmp)
            shutil.copyfile(work/"cylinder.ucd", root/"cylinder.ucd")
            try:
                run([str(args.exe.resolve())], root, "replay")
            finally:
                log = root/"replay.log"
                if log.exists():
                    log.rename(work/log.name)
            (root/"stages.csv").rename(work/"stages.csv")
        print("paired stage replay elapsed", time.monotonic()-start, flush=True)
    cases = parse(work/"stages.csv")
    report = {"status": "DIAGNOSTIC_ONLY", "dt": DT, "pressure_terms": ["old", "refresh", "predict"]}
    for mode, case in cases.items():
        item = report[mode] = decompose(case)
        if args.baseline and mode in ("uniform", "frozen"):
            flag = "on" if mode == "uniform" else "off"
            rows = read(args.baseline/f"{flag}-legacy_cn-d8-s24.csv", 0, 24, True)
            item["max_previous_load_error"] = existing(case, rows[:len(case)+1])
        if args.seed and mode == "clear":
            with (args.seed/"d8-s24.csv").open(newline="") as source:
                rows = [row for row in csv.DictReader(source) if row["branch"] == "clear"]
            item["max_previous_load_error"] = existing(case, rows)
        for k in sorted(set((0, 1, len(case)-1))):
            stages = case[k]
            print(mode, k+1, "Fx increments", item["contributions"][k]["increments"]["x"])
            for key in ("regular_div", "forced_div", "wall", "asymmetry", "near_asymmetry", "exit_asymmetry"):
                print(key, *(f"{s[key]:.8g}" for s in stages))
        print(mode, "peak_lift_ratio", item["peak_normalized_lift"], item["max_post"], flush=True)
    path = work/("stages.json" if args.exe else "recheck.json")
    with path.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
