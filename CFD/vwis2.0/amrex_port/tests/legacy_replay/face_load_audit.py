#!/usr/bin/env python3
"""Evaluate the AMReX Cartesian face quadrature on saved native VWiS fields."""

import argparse
import json
import math
from pathlib import Path
import subprocess

import numpy as np

import bump_channel as channel
from ibm_replay import (ADVANCES, H, TO_NATIVE, amrex_fields, amrex_history, check,
                        native_fields, native_loads, observations, projected_area, write_json)


def run(exe, ranks, work, step, fields):
    u, p, tags = fields
    data = np.concatenate((u, p[..., None], tags[..., None]), axis=-1)
    path = work/f"state-{step}.bin"
    np.ascontiguousarray(data, dtype=np.float64).tofile(path)
    launch = ["mpiexec", "-n", str(ranks)] if ranks > 1 else []
    log = work/f"probe-{step}.log"
    try:
        with log.open("x") as output:
            status = subprocess.run(launch+[str(exe), str(path)], cwd=work, timeout=120,
                                    stdout=output, stderr=subprocess.STDOUT)
        check(status.returncode == 0, f"AMReX probe failed, see {log}")
    finally:
        path.unlink()
    lines = [line for line in log.read_text().splitlines() if line.startswith("LEGACY_FACE ")]
    check(len(lines) == 1, f"missing or duplicate probe output in {log}")
    values = np.array(lines[0].split()[1:], float).reshape((7, 3))
    check(np.isfinite(values).all(), f"nonfinite output in {log}")
    area, pressure, shear, mp, mv, native_mp, native_mv = values
    check(np.array_equal(mp, -native_mp) and np.array_equal(mv, -native_mv),
          "Cartesian and original moment signs are inconsistent")
    return {"projected_area": area, "pressure_force": pressure, "viscous_force": shear,
            "force": pressure+shear, "native_moment": native_mp+native_mv,
            "cartesian_pressure_moment": mp, "cartesian_viscous_moment": mv,
            "native_pressure_moment": native_mp, "native_viscous_moment": native_mv}


def half_ulp(text_values):
    # Original PetscFPrintf uses %le with six fractional digits. At a rounded
    # decade boundary the printed exponent gives a conservative half width.
    return np.array([.5*10**(math.floor(math.log10(abs(x)))-6) if x else 0.
                     for x in text_values])


def compare(original, probe, force, n, area):
    # The uniform grid area is a binary fraction. The independent face count
    # determines the exact factor for reversing native force normalization.
    check(np.array_equal(area, probe["projected_area"]), "face enumeration disagrees with tags")
    check(np.array_equal(area, original["projected_area"][n]), "printed cylinder area changed")
    scale = np.where(area > 1e-6, area*.5, 1.)
    bounds = {"force": scale*half_ulp(force[n, 1:4] @ TO_NATIVE),
              "pressure_force": scale*half_ulp(force[n, 4:7] @ TO_NATIVE),
              "native_moment": half_ulp(original["native_raw_moment"][n])}
    # Shear is reconstructed from two separately rounded force columns.
    bounds["viscous_force"] = bounds["force"] + bounds["pressure_force"]
    exposed = int(round(2*sum(area)/H**2))
    data, failures = {}, []
    for key, half in bounds.items():
        expected = original["native_raw_moment" if key == "native_moment" else key][n]
        roundoff = 64*np.finfo(float).eps*exposed*np.maximum(1., np.abs(expected))
        tolerance = half+roundoff
        diff = probe[key]-expected
        data[key] = {"native": expected.tolist(), "difference": diff.tolist(),
                     "text_half_width": half.tolist(), "roundoff": roundoff.tolist(),
                     "abs_tolerance": tolerance.tolist()}
        for d, name in enumerate("xyz"):
            if abs(diff[d]) > tolerance[d]:
                failures.append(f"step {n} {key}_{name}: {diff[d]} exceeds {tolerance[d]}")
    return {"step": n, "native_field_index": n-1, "exposed_faces": exposed,
            "probe": {k: v.tolist() for k, v in probe.items()}, "comparison": data}, failures


def split_difference(n, original, native_grid, amrex_grid, triangles):
    # Hold one data set or quadrature fixed at each subtraction. Use a
    # common Cartesian moment sign throughout this comparison.
    result = {}
    for key in ("force", "pressure_force", "viscous_force", "moment"):
        def value(grid):
            if key == "moment":
                return grid["cartesian_pressure_moment"] + grid["cartesian_viscous_moment"]
            return grid[key]

        a = triangles[key][n]
        b = value(amrex_grid)
        c = value(native_grid)
        d = original[key][n]
        components = (a-b, b-c, c-d)
        closure = sum(components)-(a-d)
        scale = np.maximum(1., np.maximum.reduce([np.abs(x) for x in (a, b, c, d)]))
        check(np.all(np.abs(closure) <= 16*np.finfo(float).eps*scale),
              f"step {n} {key} difference failed to close")
        result[key] = {"amrex_triangle": a.tolist(), "amrex_grid_face": b.tolist(),
                       "native_grid_face": c.tolist(), "native_text": d.tolist(),
                       "quadrature_on_amrex": components[0].tolist(),
                       "field_at_grid_faces": components[1].tolist(),
                       "native_replay_error": components[2].tolist(),
                       "total": (a-d).tolist(), "closure": closure.tolist()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True, type=Path, help="successful ibm_replay.py directory")
    parser.add_argument("--exe", required=True, type=Path, help="avwis_ibm_legacy_face_loads executable")
    parser.add_argument("--work", required=True, type=Path, help="new results directory")
    parser.add_argument("--ranks", type=int, default=1)
    args = parser.parse_args()
    pair, work = args.pair.resolve(), args.work.resolve()
    check(args.ranks > 0, "invalid MPI rank count")
    source = json.loads((pair/"audit.json").read_text())
    check(source["status"] == "DIAGNOSTIC_ONLY" and not source["problems"] and
          not (pair/"failure.json").exists(), "source replay failed its numerical checks")
    native = pair/"native"
    _, problems = observations(native, channel)
    check(not problems, f"invalid native solver log: {problems}")
    original = native_loads(native)
    _, triangles = amrex_history(pair/"amrex")
    force = np.loadtxt(native/"Force_Coeff_SI00_0.dat")
    work.mkdir(parents=True, exist_ok=False)
    report = {"source": pair.name, "ranks": args.ranks, "steps": [], "problems": [],
              "moment_convention": "VWiS uses minus r cross dF. Cartesian uses r cross dF."}
    for n in range(2, ADVANCES):
        fields = native_fields(native, n, channel)
        area = np.asarray(projected_area(fields[2]))
        actual = run(args.exe.resolve(), args.ranks, work, n, fields)
        row, failures = compare(original, actual, force, n, area)
        current = amrex_fields(pair/"amrex", n)
        check(np.array_equal(fields[2], current[2]), f"step {n} masks differ")
        new_grid = run(args.exe.resolve(), args.ranks, work, f"amrex-{n}", current)
        check(np.array_equal(area, new_grid["projected_area"]), "AMReX field has different faces")
        row["difference_split"] = split_difference(n, original, actual, new_grid, triangles)
        report["steps"].append(row)
        report["problems"].extend(failures)
    report["status"] = "FAILED" if report["problems"] else "MATCHED_NATIVE_TEXT"
    write_json(work/"audit.json", report)
    check(not report["problems"], "\n".join(report["problems"]))
    print(report["status"], work/"audit.json")


if __name__ == "__main__":
    main()
