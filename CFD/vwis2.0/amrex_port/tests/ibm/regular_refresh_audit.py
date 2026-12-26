"""Fixed-cylinder forcing refresh, controls, restart and matched refinement."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

from cylinder_audit import CASES, H, check, close, run
from face_cli_audit import compare as compare_rows, read
from regular_flow_audit import CASE, LOADS, REGULAR
from regular_momentum_audit import CN
from regular_refinement import END, LEVELS, compare, inspect
from regular_shear import fields


def replay(velocity, previous, tags, instrumented):
    """Evaluate all -fsi 0 stencils on the previous accepted velocity."""
    def cell(ids):
        i, j, k = ids.astype(int)
        return (k-1, j-1, (4-i) % 4)

    data = (instrumented/"native"/"original.log").read_text()
    used = np.zeros_like(tags, dtype=bool)
    peak = 0.
    for line in data.splitlines():
        if not line.startswith("REPLAY_IBM_POINT "):
            continue
        row = np.array(line.split()[1:], dtype=float)
        check(len(row) == 29 and np.isfinite(row).all(), "invalid native stencil")
        p = cell(row[2:5])
        check(not used[p] and tags[p] == 1, "wrong native forcing point")
        used[p] = True
        image = row[11:23].reshape(3, 4)
        indices = [cell(point[:3]) for point in image]
        expected = np.zeros(3)
        if all(tags[q] == 0 for q in indices):
            expected = row[6]/row[7]*(image[:, 3] @ previous[tuple(np.array(indices).T)])
        peak = max(peak, float(abs(expected-velocity[p]).max()))
    check(np.array_equal(used, tags == 1) and peak < 2.e-13, "wrong accepted-state stencil velocity")
    return peak


def control(exe, work, instrumented):
    def solve(label, steps=4, first=0, error=None, **changes):
        args = dict(load_scheme="legacy_faces", projection_scheme="legacy_regular",
                    momentum_scheme="legacy_cn", regular_refresh=1, max_grid_size=64)
        args.update(changes)
        run([str(exe), str(CASE), "ibm.output="+label+".csv", f"ibm.steps={steps}"]+
            [f"ibm.{k}={v}" for k, v in args.items() if v is not None], work, label, error)
        if not error:
            return read(work/(label+".csv"), first, steps, True)

    baseline = solve("baseline", regular_refresh=None, plot_interval=1, plot_dir="base")
    disabled = solve("disabled", regular_refresh=0, plot_interval=1, plot_dir="off")
    compare_rows(baseline, disabled)
    refreshed = solve("refresh", plot_interval=1, plot_dir="on")
    compare_rows(baseline[:1], refreshed[:1])
    controls = []
    for k, row in enumerate(refreshed):
        base = fields(work/"base", 8, k)
        off = fields(work/"off", 8, k)
        on = fields(work/"on", 8, k)
        for a, b in zip(base, off):
            check(float(abs(a-b).max()) <= 1.e-10, "explicit off changed the original fields")
        if k == 0:
            for a, b in zip(base, on):
                check(np.array_equal(a, b), "refresh changed the initial field")
            rejected = (on[2] == 1) & (on[0][..., 0] == 0)
            check(rejected.sum() == 32, "wrong seed rejection count")
        velocity, _, tags = on
        check(np.array_equal(tags, base[2]), "mask changed")
        check((velocity[(tags == 3) | rejected] == 0).all(), "solid or rejected point moved")
        check(row["regular_rejected_stencils"] == rejected.sum(), "wrong cached rejection count")
        # At startup the uniform solid still participates in face formation.
        peak = 0.
        for d in range(3):
            for shift in (-1, 1):
                take = (tags == 1) & (np.roll(tags, shift, axis=d) == 3)
                solid = float(k == 0 and d == 0)
                peak = max(peak, .5*H**2*float(abs(velocity[..., d][take]+solid).max(initial=0.)))
        close(row["wall_flux_error"], peak, 1.e-14, "forced-to-solid flux")
        diff = float(abs(velocity-base[0])[tags == 1].max())
        if k:
            check(diff > 1.e-5, "forcing refresh did not change velocities")
        error = replay(velocity, previous, tags, instrumented) if k and instrumented else None
        previous = velocity
        controls.append(dict(step=k, forced_change=diff, replay_error=error, inner_flux=peak))
    for k in (0, 2):
        name = "state"+str(k)
        prefix = solve(name+"prefix", steps=k, checkpoint=name)
        suffix = solve(name+"suffix", restart=name, first=k+1, max_grid_size=8)
        compare_rows(refreshed, prefix+suffix)
        solve(name+"cross", regular_refresh=0, restart=name, error="incompatible format")
    solve("invalid", regular_refresh=2, error="regular_refresh requires 0 or 1")
    solve("explicit", momentum_scheme="explicit", error="regular_refresh requires stationary")
    solve("fluid", projection_scheme="fluid", momentum_scheme="explicit",
          error="regular_refresh requires stationary")
    solve("projected", regular_start="projected", error="regular_refresh requires stationary")
    solve("fsi", fsi=1, red_vel=2., damp=.1, mu_s=.01, dgf="1 0 0", str=1,
          regular_translation="moving_wall", error="regular_refresh requires a stationary body")
    solve("failed", momentum_max_iterations=1, checkpoint="failed",
          error="legacy_cn momentum did not converge")
    check(not (work/"failed").exists(), "failed step published checkpoint")
    compare_rows(refreshed[:1], read(work/"failed.csv", 0, 0, True))
    print("Refresh control", controls, flush=True)
    return controls


def refine(exe, work, refresh, reference):
    samples, levels, elapsed = {}, [], []
    for n, steps in dict.fromkeys(LEVELS["time"]+LEVELS["space"]):
        label = f"legacy_cn-d{n}-s{steps}"
        name = ("on-" if refresh else "off-")+label
        path = work/(name+".csv")
        start = time.monotonic()
        run([str(exe), str(CASE), REGULAR, CN, LOADS, "ibm.regular_start=uniform",
             f"ibm.regular_refresh={int(refresh)}", f"ibm.n_cell={6*n} {4*n} {n//2}",
             f"ibm.steps={steps}", f"ibm.dt={END/steps}", "ibm.output="+path.name], work, name)
        elapsed.append(time.monotonic()-start)
        rows = read(path, 0, steps, True)
        if reference:
            old = read(reference/(label+".csv"), 0, steps, True)
            compare_rows(old[:1], rows[:1]) if refresh else compare_rows(old, rows)
        result = inspect(path, n, steps, "legacy_cn", refresh=refresh)
        info = result[0]
        info["wall_flux_after_seed"] = max(r["wall_flux_error"] for r in rows[1:])
        info["wall_flux_final"] = rows[-1]["wall_flux_error"]
        info["max_divergence_before_projection"] = max(r["initial_divergence"] for r in rows[1:])
        levels.append(info)
        samples[(n, steps)] = result
        print(name, "seconds", elapsed[-1], "checks", info["default_checks"], flush=True)
    comparisons = {axis: compare(samples, axis) for axis in LEVELS}
    for axis, comparison in comparisons.items():
        for key in ("Cd", "Cl", "pressure_force_x", "viscous_force_x"):
            print("refresh", int(refresh), axis, key, comparison["trace_rms"][key], flush=True)
    return dict(elapsed_seconds=elapsed, levels=levels, comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--work", type=Path, help="new directory for retained histories and fields")
    target.add_argument("--work-root", type=Path, help="parent directory for temporary test data")
    parser.add_argument("--reference", type=Path, help="previous regular_refinement CSVs")
    parser.add_argument("--instrumented", type=Path, help="native --ibm-interpolation-trace pair")
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    if args.work_root:
        with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as tmp:
            audit(args, Path(tmp))
    else:
        work = args.work.resolve()
        work.mkdir()
        audit(args, work)


def audit(args, work):
    exe = args.exe.resolve()
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "mesh")
    result = {"status": "INCOMPLETE"}
    try:
        result["controls"] = control(exe, work, args.instrumented)
        if not args.controls_only:
            for mode in ("off", "on"):
                result[mode] = refine(exe, work, mode == "on", args.reference)
        result["status"] = "DIAGNOSTIC_ONLY"
    finally:
        with (work/"refresh.json").open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
