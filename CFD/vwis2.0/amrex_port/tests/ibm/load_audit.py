"""Compare IBM cylinder loads on a common, explicitly selected time window."""

import argparse
from bisect import bisect_left, bisect_right
import json
import math
from pathlib import Path
import sys

from cylinder_audit import EPS_DIVERGENCE, H, NX, NY, NZ, rows


LOAD_COLUMNS = ("Cd", "Cl") + tuple(
    f"{stress}_{kind}_{axis}"
    for stress in ("pressure", "viscous")
    for kind in ("force", "moment")
    for axis in "xyz"
)
MIN_MEASURED_CYCLES = 4
MIN_SAMPLES_PER_PERIOD = 12
DOMAIN_VOLUME = NX * NY * NZ * H**3
MASS_BALANCE_TOLERANCE = DOMAIN_VOLUME * EPS_DIVERGENCE + 1e-13


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_history(path):
    try:
        history = rows(path)
    except (ValueError, RuntimeError) as error:
        raise ValueError(f"{path}: {error}") from error
    require(len(history) >= 2, f"{path}: need initialization and an accepted step")
    require(history[0]["time"] == 0, f"{path}: expected initialization at time zero")
    times = [row["time"] for row in history]
    require(all(row["step"] == step for step, row in enumerate(history)),
            f"{path}: missing, repeated, or out-of-order accepted step")
    require(all(left < right for left, right in zip(times, times[1:])),
            f"{path}: times must be strictly increasing")
    count = history[0]["fluid"] + history[0]["forced"] + history[0]["solid"]
    require(count > 0, f"{path}: no grid cells recorded")
    for row in history:
        context = f"{path}: step {row['step']}"
        cell_counts = [row[key] for key in ("fluid", "forced", "solid")]
        require(min(cell_counts) >= 0 and sum(cell_counts) == count, f"{context}: cell counts")
        for component, key in (("x", "Cd"), ("y", "Cl")):
            force = row[f"pressure_force_{component}"] + row[f"viscous_force_{component}"]
            require(math.isclose(row[key], force/0.25, rel_tol=2e-15, abs_tol=1e-13),
                    f"{context}: {key} normalization")
        require(0 <= row["projection_iterations"] <= 1000, f"{context}: projection iterations")
        require(0 <= row["divergence"] <= EPS_DIVERGENCE, f"{context}: fluid divergence exceeds tolerance")
        require(row["initial_divergence"] >= row["divergence"], f"{context}: divergence increased")
        require(0 <= row["wall_flux_error"] <= 1e-14, f"{context}: wall flux error")
        require(abs(row["inlet_flux"] - 2) <= 1e-13, f"{context}: cylinder inlet flux")
        require(abs(row["outlet_flux"] - row["inlet_flux"]) <= MASS_BALANCE_TOLERANCE,
                f"{context}: global mass balance")
    return history, times, count


def window_points(times, start, end):
    # Snap endpoint roundoff only. A genuinely unfinished run cannot supply
    # the common time window through extrapolation.
    tolerance = 64 * sys.float_info.epsilon * max(abs(start), abs(end), abs(times[-1]))
    require(times[0] - tolerance <= start < end <= times[-1] + tolerance,
            f"window [{start}, {end}] outside CSV interval [{times[0]}, {times[-1]}]")
    left = bisect_left(times, start - tolerance)
    right = bisect_right(times, end + tolerance)
    require(right - left >= 2, "statistics window must contain at least two recorded times")
    interior = times[bisect_right(times, start + tolerance):bisect_left(times, end - tolerance)]
    return [start, *interior, end]


def interpolate(times, values, time):
    index = bisect_left(times, time)
    if index == 0:
        return values[0]
    if index == len(times):
        return values[-1]
    fraction = (time - times[index-1]) / (times[index] - times[index-1])
    return (1 - fraction) * values[index-1] + fraction * values[index]


def rms(times, values):
    duration = times[-1] - times[0]
    # Integrate the square of each linear segment.
    integral = math.fsum((t1-t0) * (a*a + a*b + b*b) / 3
                         for t0, t1, a, b in zip(times, times[1:], values, values[1:]))
    return math.sqrt(integral / duration)


def statistics(times, values):
    duration = times[-1] - times[0]
    mean = math.fsum((t1-t0) * (a+b) / 2
                     for t0, t1, a, b in zip(times, times[1:], values, values[1:])) / duration
    return {
        "mean": mean,
        "rms": rms(times, values),
        "fluctuation_rms": rms(times, [value-mean for value in values]),
        "peak_to_peak": max(values) - min(values),
    }


def lift_frequency(times, lift, mean, drag_mean, max_sample_interval):
    """Estimate frequency from upward crossings of the window mean."""
    centered = [value - mean for value in lift]
    amplitude = max(centered) - min(centered)
    # The cylinder regression treats lift within its symmetry tolerance
    # as unresolved. A nearly symmetric trace can still cross its mean.
    if amplitude <= 2 * EPS_DIVERGENCE * max(1.0, abs(mean), abs(drag_mean)):
        return {"status": "unresolved_signal", "frequency": None, "measured_cycles": 0}
    crossings = [left - a * (right-left) / (b-a)
                 for left, right, a, b in zip(times, times[1:], centered, centered[1:])
                 if a < 0 <= b]
    periods = [b-a for a, b in zip(crossings, crossings[1:])]
    result = {"frequency": None, "measured_cycles": len(periods)}
    if len(periods) < MIN_MEASURED_CYCLES:
        return dict(result, status="insufficient_cycles")
    period = math.fsum(periods) / len(periods)
    variation = max(abs(sample-period) for sample in periods) / period
    result.update(period_variation=variation)
    if min(periods) < MIN_SAMPLES_PER_PERIOD * max_sample_interval:
        return dict(result, status="underresolved_period")
    if variation > 0.10:
        return dict(result, status="irregular_period")
    return dict(result, status="estimated", frequency=1/period)


def refinement_triplet(values, ratio, nonnegative=False):
    if nonnegative:
        coarse_delta, fine_delta = values
    else:
        coarse_delta, fine_delta = (b-a for a, b in zip(values, values[1:]))
    floor = 64 * sys.float_info.epsilon * max(1.0, *(abs(value) for value in values))
    resolved = min(abs(coarse_delta), abs(fine_delta)) > floor
    order = None
    if not resolved:
        trend = "unresolved_difference"
    elif abs(fine_delta) >= abs(coarse_delta):
        trend = "nondecreasing_difference"
    elif coarse_delta * fine_delta < 0:
        trend = "oscillatory_decrease"
    else:
        trend = "decreasing_difference"
        order = math.log(abs(coarse_delta) / abs(fine_delta)) / math.log(ratio)
    return {"coarse_to_middle": coarse_delta, "middle_to_fine": fine_delta,
            "trend": trend, "observed_order": order}


def forced_response(times, lift, period):
    """Project piecewise linear lift onto the prescribed mode over whole cycles."""
    omega = math.tau / period
    if max(b-a for a, b in zip(times, times[1:])) * MIN_SAMPLES_PER_PERIOD > period:
        return {"status": "underresolved_forcing"}
    # Integrate by parts on each segment, keeping the endpoint terms.
    sine, cosine = [], []
    for a, b, u, v in zip(times, times[1:], lift, lift[1:]):
        slope = (v-u)/(b-a)
        sa, sb = math.sin(omega*a), math.sin(omega*b)
        ca, cb = math.cos(omega*a), math.cos(omega*b)
        sine.append((u*ca-v*cb)/omega + slope*(sb-sa)/omega**2)
        cosine.append((v*sb-u*sa)/omega + slope*(cb-ca)/omega**2)
    scale = 2/(times[-1]-times[0])
    s, c = scale*math.fsum(sine), scale*math.fsum(cosine)
    return {"status": "projected", "sine": s, "cosine": c, "amplitude": math.hypot(s, c)}


def cycle_work(history, times, start, period, cycles):
    """Integrate fluid force dotted with body velocity over complete cycles."""
    result = []
    for cycle in range(cycles):
        points = window_points(times, start+cycle*period, start+(cycle+1)*period)
        work = {}
        for kind in ("pressure", "viscous"):
            terms = []
            for axis in "xyz":
                forces = [row[f"{kind}_force_{axis}"] for row in history]
                speeds = [row[f"velocity_{axis}"] for row in history]
                force = [interpolate(times, forces, t) for t in points]
                speed = [interpolate(times, speeds, t) for t in points]
                # Exact integral of the product of the two linear interpolants.
                for i, (a, b) in enumerate(zip(points, points[1:])):
                    terms.append((b-a)/6 * (force[i]*(2*speed[i]+speed[i+1])
                                             + force[i+1]*(speed[i]+2*speed[i+1])))
            work[kind] = math.fsum(terms)
        result.append(work)
    return result


def audit(levels, start, end, forcing_period=None, axis="space"):
    require(axis in ("space", "time"), "refinement axis must be space or time")
    require(math.isfinite(start) and math.isfinite(end) and 0 <= start < end,
            "require finite times with 0 <= start < end")
    require(len(levels) >= 3, "at least three grid levels are required")
    require(len({path.resolve() for _, path in levels}) == len(levels),
            "each grid level requires a separate CSV")
    scale_key = "h" if axis == "space" else "dt_requested"
    scales = [scale for scale, _ in levels]
    require(all(math.isfinite(h) and h > 0 for h in scales),
            "refinement values must be positive and finite")
    ratios = [a/b for a, b in zip(scales, scales[1:])]
    ratio = ratios[0]
    require(all(math.isfinite(r) and r > 1 and math.isclose(r, ratio, rel_tol=1e-9)
                for r in ratios), "provide levels coarse to fine at a common refinement ratio")
    forcing = None
    if forcing_period is not None:
        require(math.isfinite(forcing_period) and forcing_period > 0, "invalid forcing period")
        cycles = (end-start) / forcing_period
        require(math.isfinite(cycles), "nonfinite forcing cycle count")
        forcing = {"period": forcing_period, "frequency": 1/forcing_period, "window_cycles": cycles,
                   "whole_cycle_window": math.isclose(cycles, round(cycles), rel_tol=0, abs_tol=1e-8)}

    summaries = []
    traces = []
    cell_counts = []
    for scale, path in levels:
        history, times, cell_count = read_history(path)
        cell_counts.append(cell_count)
        if axis == "space":
            require(math.isclose(cell_count*scale**3, DOMAIN_VOLUME, rel_tol=1e-9),
                    f"{path}: declared h does not match cell count and cylinder domain")
        if axis == "time":
            # Cumulative timestamps carry roundoff proportional to time,
            # even when the supplied numerical timestep is constant.
            roundoff = 64 * sys.float_info.epsilon * times[-1]
            require(all(math.isclose(right-left, scale, rel_tol=1e-9, abs_tol=roundoff)
                        for left, right in zip(times, times[1:])),
                    f"{path}: data time intervals differ from declared dt {scale}")
        try:
            points = window_points(times, start, end)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        intervals = [right-left for left, right in zip(times, times[1:]) if left < end and right > start]
        statistics_by_field = {}
        sampled = {}
        for key in LOAD_COLUMNS:
            values = [row[key] for row in history]
            sampled[key] = [interpolate(times, values, time) for time in points]
            statistics_by_field[key] = statistics(points, sampled[key])
        frequency = lift_frequency(points, sampled["Cl"], statistics_by_field["Cl"]["mean"],
                                   statistics_by_field["Cd"]["mean"], max(intervals))
        if forcing and frequency["frequency"] is not None:
            frequency["relative_difference_from_forcing"] = abs(frequency["frequency"] * forcing_period - 1)
        traces.append((points, sampled))
        summaries.append({scale_key: scale, "csv": str(path), "cells": cell_count,
                          "total_accepted_steps": len(history)-1,
                          "max_divergence": max(row["divergence"] for row in history),
                          "max_wall_flux_error": max(row["wall_flux_error"] for row in history),
                          "max_global_flux_error": max(abs(row["inlet_flux"] - row["outlet_flux"])
                                                       for row in history),
                          "window_points": len(points), "dt_min": min(intervals), "dt_max": max(intervals),
                          "statistics": statistics_by_field, "lift_frequency": frequency})

        if forcing and forcing["whole_cycle_window"]:
            require(1 <= round(cycles) < len(points), "unresolved prescribed periods")
            summaries[-1]["forced_lift"] = forced_response(points, sampled["Cl"], forcing_period)
            summaries[-1]["cycle_work_on_body"] = cycle_work(history, times, start, forcing_period,
                                                             round(cycles))
    if axis == "time":
        require(len(set(cell_counts)) == 1, "time refinement requires the same grid cell count")
    adjacent = []
    for (t0, f0), (t1, f1) in zip(traces, traces[1:]):
        points = sorted(set(t0) | set(t1))
        adjacent.append({
            key: rms(points, [interpolate(t0, f0[key], time) - interpolate(t1, f1[key], time)
                              for time in points])
            for key in ("Cd", "Cl")
        })
    comparisons = []
    for i in range(len(summaries)-2):
        group = summaries[i:i+3]
        comparisons.append({
            scale_key: scales[i:i+3],
            "statistics": {
                key: {name: refinement_triplet([run["statistics"][key][name] for run in group], ratio)
                      for name in group[0]["statistics"][key]}
                for key in LOAD_COLUMNS
            },
            "trace_rms": {
                key: refinement_triplet([adjacent[i][key], adjacent[i+1][key]], ratio, nonnegative=True)
                for key in ("Cd", "Cl")
            },
        })
    sufficient_cycles = all(run["lift_frequency"]["status"] == "estimated" for run in summaries)
    if forcing:
        sufficient_cycles = (sufficient_cycles and forcing["whole_cycle_window"]
                             and forcing["window_cycles"] >= MIN_MEASURED_CYCLES)
    return {
        "schema": "avwis-ibm-load-audit-v1",
        "window": {"start": start, "end": end},
        "evidence": "resolved_multicycle_window" if sufficient_cycles else "short_or_unresolved_window",
        "scope": "Descriptive only. CSVs do not identify case inputs or establish stationarity. "
                 "Use matched physical settings. Changing dt with h gives combined refinement.",
        "forcing": forcing,
        "refinement_axis": axis,
        "refinement_ratio": ratio,
        "levels": summaries,
        "comparisons": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis", choices=("space", "time"), default="space",
                        help="interpret each refinement value as a grid spacing or a timestep")
    parser.add_argument("--level", action="append", nargs=2, metavar=("H_OR_DT", "CSV"), required=True,
                        help="repeat for at least three levels in coarse-to-fine order")
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--forcing-period", type=float, help="prescribed motion period when applicable")
    parser.add_argument("--output", type=Path, help="write to a new JSON file instead of stdout")
    args = parser.parse_args()
    try:
        levels = [(float(h), Path(path)) for h, path in args.level]
        report = json.dumps(audit(levels, args.start, args.end, args.forcing_period, args.axis),
                            indent=2, allow_nan=False) + "\n"
        if args.output is None:
            sys.stdout.write(report)
        else:
            with args.output.open("x", encoding="utf-8") as output:
                output.write(report)
    except (OSError, ValueError, RuntimeError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
