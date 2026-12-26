#!/usr/bin/env python3
"""Match IBM fields and face loads at equal physical times on a fixed mask.

This audit measures the full driver differences. It is separate from the
exact stencil and recovery replay in ibm_interpolation.py.
"""

import argparse
import csv
import json
from pathlib import Path
import shutil
from regular_cn_checks import assess
import subprocess

import numpy as np

from ibm_interpolation import Fields, LIMIT, peak
from ibm_replay import (ADVANCES, DT, TO_NATIVE, amrex_fields, check, compare_fields,
                        native_loads, read_fab, write_json)


def rotate(field):
    return field.swapaxes(0, 2)[::-1]


def native_state(fields, n):
    # VWiS saves the force before advance n and the pressure after n+1.
    vel = (fields.cell("stage-velocity-old", n) if n < ADVANCES
           else fields.cell("ufield", n-1))
    p = fields.cell("stage-pressure", n-1, 1) if n else fields.cell("pfield", 0, 1)
    return rotate(vel) @ TO_NATIVE, rotate(p), rotate(fields.tags)


def final_flux(fields, case):
    q = fields.raw("stage-flux-corrected", ADVANCES-1)
    ref = [q[:-1, 1:-1, 1:-1, 2], q[1:-1, :-1, 1:-1, 1], -q[1:-1, 1:-1, :-1, 0]]
    ref[2][:, :, 0] = ref[2][:, :, -1]
    result = {}
    for d, name in enumerate(("Fx", "Fy", "Fz")):
        data = read_fab(case/"final.chk", name, 1, tuple(int(i == d) for i in range(3)))[0]
        delta = data-rotate(ref[d])
        result[name] = {"linf": peak(delta), "rms": float(np.sqrt(np.mean(delta**2)))}
    return result


def evaluate(root, mode, fields, forces):
    case = root/mode
    with (case/"static_cylinder.csv").open() as data:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(data)]
    check(len(rows) == ADVANCES+1, f"{mode}: missing time step")
    steps = []
    for n, entry in enumerate(rows):
        check(np.isfinite(list(entry.values())).all() and entry["step"] == n and
              abs(entry["time"]-n*DT) < 2e-15 and abs(entry["inlet_flux"]-2) < 1e-12 and
              abs(entry["outlet_flux"]-2) < 1e-10, f"{mode}: invalid budget at {n}")
        if mode not in ("uniform", "cn") or n:
            check(0 <= entry["divergence"] <= 1e-10, f"{mode}: projection failure at {n}")
        u, p, tags = native_state(fields, n)
        v, q, other = amrex_fields(case, n)
        check(np.array_equal(tags, other), f"{mode}: mismatched tag mask")
        stats = compare_fields((u, p, tags), (v, q, other))
        stats["forced_velocity_linf"] = peak((v-u)[tags == 1])
        stats["solid_speed_linf"] = peak(v[tags == 3])
        if mode != "fluid":
            check(stats["forced_velocity_linf"] < LIMIT, f"{mode}: forced point drift")
        if n == 0 and mode in ("uniform", "cn"):
            check(peak(v-u) < LIMIT and peak(q-p) < LIMIT, "uniform initial state mismatch")
        step = {"step": n, "time": n*DT, "fields": stats,
                "budgets": {name: entry[name] for name in
                            ("inlet_flux", "outlet_flux", "divergence", "wall_flux_error")}}
        if mode == "cn":
            step["momentum"] = {"iterations": entry["momentum_iterations"],
                                "residual": entry["momentum_residual"]}
        if n < ADVANCES:
            def vector(key):
                return np.array([entry[f"{key}_{d}"] for d in "xyz"])
            fp, fv = vector("pressure_force"), vector("viscous_force")
            m = vector("pressure_moment")+vector("viscous_moment")
            check(peak(m+vector("native_raw_moment")) < 1.e-12, "moment sign mismatch")
            step["loads"] = {}
            for key, value in (("force", fp+fv), ("pressure_force", fp), ("viscous_force", fv),
                               ("moment", m)):
                target = forces[key][n]
                step["loads"][key] = {"native": target.tolist(), "amrex": value.tolist(),
                                      "delta": (value-target).tolist()}
        steps.append(step)
    return {"steps": steps, "final_integrated_flux": final_flux(fields, case)}


def execute(pair, work, mode, exe):
    case = work/mode
    case.mkdir()
    for name in ("static_cylinder.in", "cylinder.ucd"):
        shutil.copyfile(pair/"amrex"/name, case/name)
    cmd = [str(exe), "static_cylinder.in", "ibm.max_grid_size=64", f"ibm.steps={ADVANCES}",
           "ibm.load_scheme=legacy_faces", "ibm.plot_interval=1", "ibm.plot_dir=frames",
           "ibm.checkpoint=final.chk"]
    if mode != "fluid":
        cmd += ["ibm.projection_scheme=legacy_regular", "ibm.regular_start="+("uniform" if mode == "cn" else mode)]
    if mode == "cn":
        cmd += ["ibm.momentum_scheme=legacy_cn"]
    write_json(case/"command.json", cmd)
    with (case/"run.log").open("x") as log:
        proc = subprocess.run(cmd, cwd=case, timeout=300, stdout=log, stderr=subprocess.STDOUT)
    check(proc.returncode == 0, f"{mode}: failed, see {case/'run.log'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, required=True, help="uniform native channel stage trace")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--exe", type=Path, help="serial or single-GPU avwis_ibm_flow")
    parser.add_argument("--cn", action="store_true", help="also run legacy_cn")
    parser.add_argument("--report", type=Path, help="separate JSON when rechecking an existing run")
    args = parser.parse_args()
    pair, work = args.pair.resolve(), args.work.resolve()
    check(pair != work and pair not in work.parents, "trace directories are read-only")
    output = args.report.resolve() if args.report else work/"comparison.json"
    check(pair not in output.parents and output.suffix == ".json", "write a JSON report outside the trace")
    original = json.loads((pair/"audit.json").read_text())
    check(original["status"] == "DIAGNOSTIC_ONLY" and not original["problems"],
          "invalid native trace")
    fields = Fields(pair)
    forces = native_loads(fields.root)
    if args.exe:
        work.mkdir(parents=True, exist_ok=False)
    report = {"status": "INCOMPLETE", "cases": {},
              "load_units": "physical force and Cartesian moment, AMReX minus native",
              "pressure_gauge": "separate means over the same 5792 regular cells"}
    try:
        for mode in ("fluid", "uniform", "projected") + (("cn",) if args.cn else ()):
            if args.exe:
                execute(pair, work, mode, args.exe.resolve())
            result = evaluate(work, mode, fields, forces)
            report["cases"][mode] = result
            for item in result["steps"]:
                row = item["fields"]
                dx = item["loads"]["force"]["delta"][0] if "loads" in item else None
                print(mode, item["step"], row["velocity_vector_rms_delta"],
                      row["centered_pressure_rms_delta"], row["forced_velocity_linf"], dx)
        if args.cn:
            report["cn_acceptance"] = {}
            assess(report["cases"], forces,
                   [native_state(fields, n) for n in range(ADVANCES)],
                   [amrex_fields(work/"cn", n) for n in range(ADVANCES)],
                   fields.root, report["cn_acceptance"])
            report["status"] = report["cn_acceptance"]["status"]
        else:
            report["status"] = "DRIVER_DIFFERENCES_MEASURED"
    finally:
        write_json(output, report)


if __name__ == "__main__":
    main()
