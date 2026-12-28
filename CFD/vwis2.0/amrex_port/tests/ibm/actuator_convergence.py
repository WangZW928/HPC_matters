"""Compare tip vortices at matched positions, phase, kernel width and time step.

Each path comes from the NREL run.py with --model line --tip --vortex.
Use --axis time with increasing steps per revolution to isolate time sensitivity.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from actuator_audit import check, close, history
from actuator_grid import profile_differences, richardson, self_test as grid_test
from actuator_reference import OMEGA
from actuator_tip_section import X_D, sample, self_test as section_test
from actuator_vortex import D, read_plot, write_table


# Engineering screens for two successive, decreasing relative differences.
# No screen proves an asymptotic error model. Never compare unequal fit windows.
LIMIT = dict(ct=.01, cp=.01, pitch_D=.02, mean_positive_q=.05, peak_q=.05,
             q=.05, omega_theta=.05, q_pos_area=.05, c3=.05, omega_theta_dr=.05, q_peak_width_D=.05)
SCALARS = ("ct", "cp", "pitch_D", "mean_positive_q", "peak_q")
END = np.searchsorted(X_D, .25, side="right")
DOMAINS = {
    ("0", "0"): ((-1.5,)*3, (2.5, 1.5, 1.5)),
    ("1", "0"): ((-1.,)*3, (2., 1., 1.)),
    ("0", "1"): ((-3.,)*3, (5., 3., 3.)),
}


def controls(path):
    with (path / "turns.csv").open() as stream:
        turns = list(csv.DictReader(stream))
    check(turns and all(t["model"] == "line" and t["tip"] == "1" and int(t["turn"]) == i
                        for i, t in enumerate(turns, 1)), f"{path}: single corrected line runs only")
    keys = ("cells_per_diameter", "steps_per_turn", "width_m", "wide", "focus", "advection",
            "subdivisions", "pressure_solver", "coupling")
    check(all(all(t[k] == turns[0][k] for k in keys) for t in turns), f"{path}: inconsistent turns")
    options = {key: turns[0][key] for key in keys}
    options["turns"] = len(turns)
    hashes = json.loads((path / "inputs.json").read_text())
    check(set(hashes) == {"airfoils.dat", "elements.dat", "rotor.in", "tip_ratios.dat"} and
          all(len(bytes.fromhex(h)) == 32 for h in hashes.values()), "incomplete input identities")
    ratios = (path / "bem" / "tip_ratios.dat").read_bytes()
    check(hashlib.sha256(ratios).hexdigest() == hashes["tip_ratios.dat"], f"{path}: edited tip ratios")
    options["inputs"] = hashes
    # Check the actual command independently of the summary written by run.py.
    lines = (path / "line.log").read_text().splitlines()
    cmd = dict(line[9:].split("=", 1) for line in lines if line.startswith("actuator.") and "=" in line)
    n, k = int(options["cells_per_diameter"]), int(options["steps_per_turn"])
    check(n > 0 and k > 0 and (options["focus"], options["wide"]) in DOMAINS, "invalid grid or time step")
    check(cmd.get("model") == "line" and cmd.get("plot_vortex") == "1" and "tip_ratios" in cmd and
          int(cmd["steps"]) == len(turns)*k and cmd.get("pressure_solver", "cg") == options["pressure_solver"] and
          all(cmd[key] == options[key] for key in ("coupling", "subdivisions", "advection")),
          f"{path}: command and summary disagree")
    close(float(cmd["dt"]), math.tau/k/OMEGA, "time increment")
    close(float(cmd["kernel_width"]) or D/n, float(options["width_m"]), "physical width")
    lo, hi = DOMAINS[options["focus"], options["wide"]]
    check(list(map(int, cmd["n_cell"].split())) == [round((b-a)*n) for a, b in zip(lo, hi)],
          f"{path}: grid size and domain disagree")
    return options, turns[-1]


def verify_series(entries, axis):
    varying = "cells_per_diameter" if axis == "grid" else "steps_per_turn"
    sizes = [int(opts[varying]) for opts in entries]
    check(len(sizes) >= (3 if axis == "grid" else 2) and sizes[0] > 0 and
          all(a < b for a, b in zip(sizes, sizes[1:])), f"expected increasing {varying}")
    for opts in entries[1:]:
        for key in entries[0]:
            if key != varying:
                check(entries[0][key] == opts[key], f"unmatched {key} across {axis} series")
    return sizes


def measure(path, options, last):
    n, k = (int(options[key]) for key in ("cells_per_diameter", "steps_per_turn"))
    steps = options["turns"]*k
    rows = history(path / "line.csv")
    check(len(rows) == steps+1 and k > 0 and n > 0, f"{path}: incomplete trajectory")
    for i, row in enumerate(rows):
        check(row["step"] == i and row["n_points"] == 51*int(options["subdivisions"]) and
              0 <= row["divergence"] <= 1.e-9, f"{path}: invalid state at step {i}")
        close(row["omega"], OMEGA, "speed")
        close(row["angle"], math.tau*i/k, "phase")
        close(row["time"], math.tau*i/k/OMEGA, "time")
    summary = dict(n=n, steps_per_turn=k, turns=options["turns"], width_m=float(options["width_m"]),
                   max_divergence=max(r["divergence"] for r in rows))
    for key in ("ct", "cp"):
        summary[key] = np.trapz([r[key] for r in rows[-k-1:]])/k
        close(summary[key], float(last[key]), "last turn "+key)
    plot = path / "line-fields" / f"plt{steps:05d}"
    coords, cells = read_plot(plot, n, steps, rows[-1]["time"])
    lo, hi = DOMAINS[options["focus"], options["wide"]]
    for x, a, b in zip(coords, lo, hi):
        close(x[0], a+.5/n, "lower cell centre")
        close(x[-1], b-.5/n, "upper cell centre")
    state = sample(coords, cells)
    count = int(state["n_winding"])
    pitch = np.nan
    if count >= END:
        slope = np.polyfit(X_D[:END], state["phase_unwrapped_rad"][:END], 1)[0]
        if abs(slope) > 1.e-8:
            pitch = math.tau/abs(slope)
    widths = state["q_peak_width_D"]
    valid = widths[np.isfinite(widths)]
    summary.update(dx_m=D/n, n_strong_prefix=count, pitch_D=pitch, mean_f3=state["f3"].mean(),
                   width_count=len(valid), median_width_cells=n*np.median(valid) if len(valid) else np.nan,
                   mean_positive_q=np.trapz(state["q_pos_area"], X_D)/(X_D[-1]-X_D[0]),
                   peak_q=state["q_peak"].max())
    return summary, state


def diagnostics(sizes, summaries, states, axis):
    changes, estimates, tests = [], [], []
    for name, limit in LIMIT.items():
        if name in SCALARS:
            values = [row[name] for row in summaries]
            if axis == "grid":
                for row in richardson(sizes, values):
                    estimates.append(dict(metric=name, **row))
        else:
            values = [state[name] for state in states]
        pairs = profile_differences(sizes, values)
        changes.extend(dict(metric=name, **pair) for pair in pairs)
        if axis == "grid":
            a, b = (row["l2_relative"] for row in pairs[-2:])
            valid = a is not None and b is not None
            passed = valid and b < a < limit
            tests.append(dict(metric=name, limit=limit, previous=a, last=b,
                              status="pass" if passed else "fail" if valid else "unavailable"))

    # Only absolute errors have a physical meaning for an arbitrary phase origin.
    phase = [np.rad2deg(s["phase_rad"][:END]) for s in states]
    for pair in profile_differences(sizes, phase, period=120.):
        pair["l2_relative"] = None
        if pair["status"] == "zero_reference":
            pair["status"] = "ok"
        changes.append(dict(metric="phase_deg", **pair))
    return changes, estimates, tests


def analyze(paths, axis, out):
    entries, turns = zip(*(controls(path) for path in paths))
    sizes = verify_series(entries, axis)
    summaries, states, stations, profiles = [], [], [], []
    for path, opts, last in zip(paths, entries, turns):
        result, state = measure(path, opts, last)
        summaries.append(result)
        states.append(state)
        print(result, flush=True)
        for i, x in enumerate(X_D):
            fields = {key: state[key][i] for key in ("q_peak", "q_peak_r_R", "q_peak_theta_rad", "q_pos_area",
                                                     "q_peak_width_D", "omega_theta_dr", "q_ring_mean", "f3",
                                                     "strong", "phase_rad")}
            stations.append(dict(n=result["n"], steps_per_turn=result["steps_per_turn"], x_D=x,
                                 a3=abs(state["c3"][i]), **fields))
        # For display only. Field errors above always use the same physical coordinates.
        i = END//2
        theta = state["q_peak_theta_rad"][i]
        if np.isfinite(theta):
            az = np.argmin(abs(state["theta_rad"]-theta))
            for r, q in zip(state["r_R"], state["q"][i, :, az]):
                profiles.append(dict(n=result["n"], steps_per_turn=result["steps_per_turn"], x_D=X_D[i],
                                     theta_rad=theta, r_R=r, q=q))
    changes, estimates, tests = diagnostics(sizes, summaries, states, axis)
    out.mkdir(parents=True, exist_ok=False)
    (out / "controls.json").write_text(json.dumps(dict(axis=axis, cases=entries), indent=2)+"\n")
    for label, rows in (("summary", summaries), ("stations", stations), ("profiles", profiles), ("changes", changes),
                        ("estimates", estimates), ("screens", tests)):
        if rows:
            write_table(out / (label+".csv"), rows)


def self_test():
    grid_test()
    section_test()
    cases = [dict(cells_per_diameter=n, width_m=4., steps_per_turn=432, turns=3, inputs={"a": "1"})
             for n in (32, 48, 72)]
    sizes = verify_series(cases, "grid")
    for key, value in (("width_m", 3.), ("steps_per_turn", 864), ("turns", 2), ("inputs", {"a": "2"}),
                       ("cells_per_diameter", 48)):
        with np.testing.assert_raises(AssertionError):
            verify_series([*cases[:2], {**cases[2], key: value}], "grid")
    verify_series([cases[0], dict(cases[0], steps_per_turn=864)], "time")
    summaries = [dict.fromkeys(SCALARS, 1.+1./n**2) for n in sizes]
    summaries[0]["pitch_D"] = np.nan
    summaries[1]["cp"] = 1.
    states = [dict.fromkeys(set(LIMIT)-set(SCALARS), np.full(3, value)) for value in (1., 1.01, 1.2)]
    for state, deg in zip(states, (59., -59., -58.)):
        state["phase_rad"] = np.full(END, math.radians(deg))
    pairs, estimates, tests = diagnostics(sizes, summaries, states, "grid")
    close(pairs[-2]["linf_absolute"], 2., "periodic phase")
    check(estimates[1]["status"] == "oscillatory", "oscillatory CP")
    result = {test["metric"]: test["status"] for test in tests}
    check(result["ct"] == "pass" and result["pitch_D"] == "unavailable" and result["q"] == "fail",
          "invalid engineering screens")
    print("Grid controls, interpolation and convergence diagnostics passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--runs", nargs="+", type=Path)
    parser.add_argument("--axis", choices=("grid", "time"), default="grid")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.runs or not args.out:
        parser.error("provide --runs and --out")
    analyze(args.runs, args.axis, args.out)


if __name__ == "__main__":
    main()
