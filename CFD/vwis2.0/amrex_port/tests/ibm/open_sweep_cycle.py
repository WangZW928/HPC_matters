"""Exercise full-amplitude 3-D motion and same-offset controls below the first switch."""
import argparse
import json
import math
from pathlib import Path
import sys

from cylinder_audit import AMPLITUDE, CASES, PERIOD, run
from load_audit import read_history, require
from mask_threshold import first_transition
from open_sweep_audit import MODES
from swept_flow_audit import EPS
from transition_audit import analyze, verify_motion


def run_mode(args, work, mode):
    work.mkdir()
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "surface")
    steps = args.steps
    dt = PERIOD/steps
    launch = ["mpiexec", "-n", str(args.ranks)] if args.ranks > 1 else []
    command = launch+[str(args.exe.resolve()), str(CASES/"oscillating_cylinder.in"), f"ibm.dt={dt}"]

    def solve(name, amplitude, n):
        path = work/(name+".csv")
        run(command+[f"ibm.steps={n}", f"ibm.motion_amplitude=0 {amplitude} 0",
                     f"ibm.output={path.name}", *MODES[mode]], work, name)
        history = read_history(path)[0]
        require(len(history) == n+1, f"{mode}/{name}: incomplete accepted trajectory")
        return history, verify_motion(history, steps, amplitude)

    # Two pairs of equal amplitude separation. Only one pair crosses the
    # threshold. Their difference cancels the local linear response to the
    # prescribed motion, without presuming a known exact load.
    turn = steps//4
    threshold = first_transition()
    probe = []
    for name, factor in (("below", -3), ("low", -1), ("high", 1)):
        history, events = solve(name, threshold+factor*EPS, turn+1)
        expected = [turn, turn+1] if name == "high" else []
        require([n for n, flag in enumerate(events) if flag] == expected, "invalid threshold controls")
        probe.append(history)
    control = {}
    for key in ("pressure_force_y", "viscous_force_y", "Cl", "Cd"):
        control[key] = []
        for n in (turn-1, turn, turn+1):
            a, b, c = [history[n][key] for history in probe]
            control[key].append(dict(step=n, smooth=b-a, switching=c-b, excess=(c-b)-(b-a)))

    # Only the second complete cycle contributes to force and work
    # statistics. The full history including startup is kept for reanalysis.
    history, events = solve("cycles", AMPLITUDE, 2*steps)
    result = analyze(work/"cycles.csv", 1)
    require(result["changed_steps"] > 0, "no mask changes during full-amplitude run")
    window = history[steps+1:]
    for key in ("pressure_force_y", "viscous_force_y", "Cl", "Cd"):
        values = [r[key] for r in window]
        changes = [(abs(history[n][key]-history[n-1][key]), n) for n in range(steps+1, 2*steps+1)]
        crossing = [(x, n) for x, n in changes if events[n] or events[n-1]]
        peak, sample = max(crossing)
        result[key].update(mean=math.fsum(values)/steps, rms=math.sqrt(math.fsum(x*x for x in values)/steps),
                           crossing_peak=peak, crossing_step=sample)
    # Surface force on the body times the prescribed wall speed, evaluated
    # at accepted step ends. This does not measure the full fluid energy budget.
    for key in ("pressure_force_y", "viscous_force_y"):
        result[key]["body_work"] = dt*math.fsum(r[key]*r["velocity_y"] for r in window)
    result["max_divergence"] = max(r["divergence"] for r in history)
    result["threshold"] = control
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--steps", type=int, choices=(64, 128), default=64)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--modes", nargs="+", choices=tuple(MODES),
                        default=tuple(MODES))
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("require positive ranks")
    root = args.work.resolve()
    root.mkdir(parents=True)
    results = {}
    for name in args.modes:
        data = run_mode(args, root/name, name)
        results[name] = data
        (root/"summary.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
        print(name, "switch", data["threshold"]["pressure_force_y"], flush=True)
        print(name, "cycle", {k: data[k] for k in ("pressure_force_y", "viscous_force_y", "Cl", "Cd")},
              flush=True)

    if "coupled" in results:
        observed = results["coupled"]
        for row in observed["threshold"]["pressure_force_y"]:
            require(abs(row["excess"]) < 1.e-6, "non-smooth response at first mask change")
        require(observed["viscous_force_y"]["body_work"] < 0, "viscous work changed sign")
        if "mirror" in results:
            control = results["mirror"]
            for key in ("pressure_force_y", "Cd", "Cl"):
                require(observed[key]["peak"] <= control[key]["peak"], f"larger full-cycle {key} jump")
            for key in ("pressure_force_y", "viscous_force_y"):
                reference = control[key]["body_work"]
                require(abs(observed[key]["body_work"]-reference) < 0.02*abs(reference),
                        f"large full-cycle work change in {key}")
