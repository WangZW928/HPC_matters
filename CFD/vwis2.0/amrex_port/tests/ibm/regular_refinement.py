"""Run matched stationary legacy_regular refinement and record every load component.

This is a diagnostic. The original uniform restart has no initial
projection and retains finite forcing-to-solid face fluxes. Report the
standard wall and symmetry checks unchanged, even when they fail.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

from cylinder_audit import (CASES, CENTER_Z, COLUMNS, EPS_DIVERGENCE, RADIUS,
                            SIDES, check, close, run, vector)
from face_cli_audit import RAW, read
from load_audit import (LOAD_COLUMNS, MASS_BALANCE_TOLERANCE, interpolate, refinement_triplet,
                        rms, statistics, window_points)
from regular_flow_audit import CASE, EXTRA, LOADS, REGULAR

START, END = .06, .12
# Match cylinder_refinement.py. One coarse history serves both series.
LEVELS = {"time": ((8, 24), (8, 48), (8, 96)), "space": ((8, 24), (12, 24), (18, 24))}
TOTALS = tuple(k+"_"+d for k in ("force", "moment") for d in "xyz")
KEYS = LOAD_COLUMNS+TOTALS


def mask(n):
    """Independent half-plane test of the 64-gon and 3x3x3 forcing layer."""
    check(n % 2 == 0, "periodic span must contain an integer number of cubes")
    apothem = RADIUS*math.cos(math.pi/SIDES)
    angles = [math.tau*(i+.5)/SIDES for i in range(SIDES)]
    normals = [(math.cos(a), math.sin(a)) for a in angles]
    solid = {(i, j) for j in range(4*n) for i in range(6*n)
             if all(x*((i+.5)/n-2)+y*((j+.5)/n-2) <= apothem for x, y in normals)}
    layer = {(i+a, j+b) for i, j in solid for a in (-1, 0, 1) for b in (-1, 0, 1)}
    forced = layer-solid
    counts = (24*n*n-len(layer), len(forced), len(solid))
    faces = sum((i+a, j+b) not in layer for i, j in forced
                for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1)))
    return tuple(v*(n//2) for v in counts), faces*(n//2)/n**2


def inspect(path, n, steps, scheme, *, refresh=False):
    rows = read(path, 0, steps, True)
    cn = scheme == "legacy_cn"
    extra = {"momentum_iterations", "momentum_residual"} if cn else set()
    check(set(rows[0]) == COLUMNS | RAW | EXTRA | extra, "wrong regular history columns")
    counts, area = mask(n)
    dt = END/steps
    for k, r in enumerate(rows):
        context = f"{path.name} step {k}"
        close(r["time"], k*dt, 2.e-14, context+" time")
        check(tuple(r[f] for f in ("fluid", "forced", "solid")) == counts, context+" grid or mask")
        check(vector(r, "position") == (0., 0., CENTER_Z) and vector(r, "velocity") == (0.,)*3,
              context+" unexpected motion")
        check(r["newly_covered"] == r["newly_revealed"] == r["fallback_stencils"] == 0,
              context+" changed mask or mirror fallback")
        close(r["wetted_area"], area, 1.e-12, context+" exposed Cartesian area")
        close(r["regular_projected"], int(k > 0), 0, context+" projection flag")
        if refresh and k:
            close(r["regular_rejected_stencils"], rows[0]["regular_rejected_stencils"],
                  0, context+" fixed triangle count")
        else:
            check(0 <= r["regular_rejected_stencils"] <= (counts[1] if k == 0 else 0),
                  context+" rejected triangles")
        close(r["inlet_flux"], 2., 1.e-13, context+" inlet")
        close(r["outlet_flux"], r["inlet_flux"], MASS_BALANCE_TOLERANCE, context+" outlet")
        check(r["wall_flux_error"] >= 0, context+" negative wall error")
        if not refresh:
            close(r["wall_flux_error"], rows[0]["wall_flux_error"], 1.e-14, context+" inner flux drift")
        if k:
            check(0 <= r["divergence"] <= EPS_DIVERGENCE and
                  r["initial_divergence"] >= r["divergence"] and
                  0 <= r["projection_iterations"] <= 1000, context+" pressure projection")
            close(r["regular_net"], 0., 1.e-12, context+" regular compatibility")
            close(r["regular_corrected_flux"], 0., 1.e-12, context+" interface flux")
            if cn:
                check(1 <= r["momentum_iterations"] <= 40 and r["momentum_iterations"].is_integer()
                      and 0 <= r["momentum_residual"] <= 1.e-12, context+" CN convergence")
        else:
            check(r["projection_iterations"] == 0 and r["divergence"] == r["initial_divergence"] > 0,
                  context+" uniform restart")
            if cn:
                check(r["momentum_iterations"] == r["momentum_residual"] == 0, context+" seed solve")
        for key in TOTALS:
            r[key] = r["pressure_"+key]+r["viscous_"+key]
        for key, d in (("Cd", "x"), ("Cl", "y")):
            close(r[key], r["force_"+d]/.25, 1.e-13, context+" "+key, 2.e-15)

    times = [r["time"] for r in rows]
    points = window_points(times, START, END)
    data = {key: [interpolate(times, [r[key] for r in rows], t) for t in points] for key in KEYS}
    summary = dict(csv=path.name, n_cell=[6*n, 4*n, n//2], h=1/n, dt=dt, steps=steps,
                   regular_forced_solid=counts, wetted_area=area, window_points=len(points),
                   rejected_triangles=rows[0]["regular_rejected_stencils"],
                   seed_divergence=rows[0]["divergence"], seed_net=rows[0]["regular_net"],
                   max_projected_divergence=max(r["divergence"] for r in rows[1:]),
                   max_projection_iterations=max(r["projection_iterations"] for r in rows),
                   max_wall_flux_error=max(r["wall_flux_error"] for r in rows),
                   max_mass_error=max(abs(r["inlet_flux"]-r["outlet_flux"]) for r in rows),
                   max_corrected_flux=max(abs(r["regular_corrected_flux"]) for r in rows[1:]),
                   max_compatibility_error=max(abs(r["regular_net"]) for r in rows[1:]),
                   first_advance={key: rows[1][key] for key in KEYS},
                   statistics={key: statistics(points, values) for key, values in data.items()})
    if cn:
        summary.update(max_momentum_iterations=max(r["momentum_iterations"] for r in rows),
                       max_momentum_residual=max(r["momentum_residual"] for r in rows))
    # Do not reinterpret a passed regular-cell projection as impermeability.
    # Keep the default cylinder thresholds as separate physical diagnostics.
    peak = max(abs(r["Cl"])/max(1., abs(r["Cd"])) for r in rows)
    summary["default_checks"] = dict(seed_divergence=rows[0]["divergence"] <= EPS_DIVERGENCE,
                                     wall_flux=summary["max_wall_flux_error"] <= 1.e-14,
                                     lift_symmetry=peak <= 1.e-10)
    summary["peak_normalized_lift"] = peak
    return summary, points, data


def compare(case, axis, *, levels=None):
    ordered = [case[level] for level in (LEVELS[axis] if levels is None else levels)]
    scale = "h" if axis == "space" else "dt"
    values = [row[0][scale] for row in ordered]
    ratio = values[0]/values[1]
    close(ratio, values[1]/values[2], 1.e-14, axis+" refinement ratio")
    diffs = []
    for (_, t0, a), (_, t1, b) in zip(ordered, ordered[1:]):
        points = sorted(set(t0) | set(t1))
        diffs.append({key: rms(points, [interpolate(t0, a[key], t)-interpolate(t1, b[key], t)
                                        for t in points]) for key in KEYS})
    traces = {key: refinement_triplet([d[key] for d in diffs], ratio, nonnegative=True)
              for key in KEYS}
    means = {key: refinement_triplet([s["statistics"][key]["mean"] for s, _, _ in ordered], ratio)
             for key in KEYS}
    return dict(refinement_ratio=ratio, levels=[s["csv"] for s, _, _ in ordered],
                trace_rms=traces, mean_differences=means)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, help="avwis_ibm_flow, omit to recheck existing CSVs")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--report", type=Path, help="fresh JSON file for a repeat audit")
    parser.add_argument("--axis", choices=("time", "space", "both"), default="both")
    parser.add_argument("--momentum", choices=("legacy_cn", "explicit", "both"), default="both")
    args = parser.parse_args()
    work = args.work.resolve()
    output = args.report.resolve() if args.report else work/"audit.json"
    axes = list(LEVELS) if args.axis == "both" else [args.axis]
    schemes = ["legacy_cn", "explicit"] if args.momentum == "both" else [args.momentum]
    if args.exe:
        work.mkdir()
        run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "surface")
    check(not output.exists(), "use a fresh report path")
    report = dict(status="INCOMPLETE", window=[START, END], projection="legacy_regular",
                  start="uniform", loads="legacy_faces", schemes={})
    try:
        for scheme in schemes:
            entry = dict(levels=[], comparisons={})
            report["schemes"][scheme] = entry
            case = {}
            for axis in axes:
                for n, steps in LEVELS[axis]:
                    if (n, steps) in case:
                        continue
                    name = f"{scheme}-d{n}-s{steps}"
                    path = work/(name+".csv")
                    options = [REGULAR, LOADS, "ibm.regular_start=uniform", f"ibm.momentum_scheme={scheme}",
                               f"ibm.n_cell={6*n} {4*n} {n//2}", f"ibm.steps={steps}",
                               f"ibm.dt={END/steps}", f"ibm.output={path.name}"]
                    command = work/(name+".json")
                    if args.exe:
                        command.write_text(json.dumps(options)+"\n")
                        start = time.monotonic()
                        run([str(args.exe.resolve()), str(CASE), *options], work, name)
                        print(name, "elapsed", time.monotonic()-start, flush=True)
                    check(json.loads(command.read_text()) == options, "wrong settings for "+name)
                    sample = inspect(path, n, steps, scheme)
                    case[(n, steps)] = sample
                    entry["levels"].append(sample[0])
                    print(name, sample[0]["default_checks"], flush=True)
                report_axis = compare(case, axis)
                entry["comparisons"][axis] = report_axis
                for key in ("Cd", "Cl", "pressure_force_x", "viscous_force_x", "moment_z"):
                    print(scheme, axis, key, report_axis["trace_rms"][key], flush=True)
        report["status"] = "DIAGNOSTIC_ONLY"
    finally:
        with output.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
