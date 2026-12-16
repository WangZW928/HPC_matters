#!/usr/bin/env python3
"""Compare original PETSc SNES and AMReX Cartesian momentum predictors."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

N = 8
DT = .002
AREA = 1 / N**2
FLUX_ATOL = 1e-12
CALLBACK_ATOL = 1e-9


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_field(path, header="i,j,k,Fx,Fy,Fz", components=3):
    with path.open() as data:
        require(data.readline().strip() == header, f"unexpected columns in {path}")
        rows = np.loadtxt(data, delimiter=",", ndmin=2)
    k, j, i = np.indices((N, N, N)).reshape(3, -1)
    require(rows.shape == (N**3, 3 + components) and np.isfinite(rows).all()
            and np.array_equal(rows[:, :3], np.column_stack((i, j, k))),
            f"invalid periodic coverage in {path}")
    return rows[:, 3:].reshape(N, N, N, components)


def invoke(executable, name, work):
    path = work / f"{name}.log"
    with path.open("w") as log:
        result = subprocess.run([str(executable)], cwd=work, stdout=log,
                                stderr=subprocess.STDOUT, timeout=120)
    require(result.returncode == 0, f"{name} exited {result.returncode}; see {path}")


def compare(work):
    legacy = json.loads((work / "legacy.json").read_text())
    amrex = json.loads((work / "amrex.json").read_text())
    old = read_field(work / "legacy-old.csv")
    old_rate = read_field(work / "legacy-old-rhs.csv")
    gradient = read_field(work / "legacy-old-gradient.csv")
    legacy_solution = read_field(work / "legacy.csv")
    amrex_solution = read_field(work / "amrex.csv")
    callback = read_field(work / "legacy-residual-on-amrex.csv")
    legacy_cells = read_field(work / "legacy-cells.csv", "i,j,k,u,v,w,P_old", 4)
    amrex_cells = read_field(work / "amrex-cells.csv", "i,j,k,u,v,w,P_old", 4)
    q = 2 * np.pi / N
    k, j, i = np.indices((N, N, N))
    pressure = .035 * np.cos(q * (i + j + 1)) + .023 * np.sin(q * (k + .5))
    exact_gradient = np.stack(
        [AREA * N * (pressure - np.roll(pressure, 1, axis=a)) for a in (2, 1, 0)], axis=-1)
    gradient_difference = float(np.max(np.abs(gradient - exact_gradient)))
    initial_divergence = sum(
        np.roll(old[..., d], -1, axis=2-d) - old[..., d] for d in range(3)) * N**3
    initial_divergence_linf = float(np.max(np.abs(initial_divergence)))
    difference = amrex_solution - legacy_solution
    max_flux = np.max(np.abs(difference), axis=(0, 1, 2))
    normal_velocity_rms = np.sqrt(np.mean((difference / AREA)**2, axis=(0, 1, 2)))
    cell_difference = amrex_cells[..., :3] - legacy_cells[..., :3]
    cell_velocity_linf = np.max(np.abs(cell_difference), axis=(0, 1, 2))
    cell_velocity_rms = np.sqrt(np.mean(cell_difference**2, axis=(0, 1, 2)))
    pressure_linf = max(float(np.max(np.abs(cells[..., 3] - pressure)))
                        for cells in (legacy_cells, amrex_cells))
    euler_distance_linf = float(np.max(np.abs(amrex_solution - (old + DT * (old_rate - gradient)))))
    summary = {
        "shape": [N, N, N],
        "compared_periodic_faces": difference.size,
        "dt": DT,
        "viscosity": .0625,
        "initial_divergence_linf": initial_divergence_linf,
        "legacy_old_pressure_gradient_linf_error": gradient_difference,
        "explicit_euler_flux_distance_linf": euler_distance_linf,
        "flux_error_linf_by_direction": max_flux.tolist(),
        "normal_velocity_error_rms_by_direction": normal_velocity_rms.tolist(),
        "compared_cells": N**3,
        "cell_velocity_error_linf_by_direction": cell_velocity_linf.tolist(),
        "cell_velocity_error_rms_by_direction": cell_velocity_rms.tolist(),
        "old_pressure_linf_error": pressure_linf,
        "legacy": legacy,
        "amrex": amrex,
    }
    gates = {
        "periodic_divergence": initial_divergence_linf <= 1e-12,
        "old_pressure_gradient": gradient_difference <= FLUX_ATOL and np.max(abs(gradient)) > 1e-4,
        "distinct_from_explicit_euler": euler_distance_linf > 1e-7,
        "full_face_agreement": np.all(max_flux <= FLUX_ATOL),
        "full_cell_velocity_agreement": np.all(cell_velocity_linf <= FLUX_ATOL / AREA),
        "old_pressure_agreement": pressure_linf <= FLUX_ATOL,
        "original_snes_converged": legacy["snes_reason"] > 0 and legacy["snes_iterations"] > 0
        and 0 <= legacy["snes_residual_l2"] <= CALLBACK_ATOL,
        "original_residual_on_both_solutions": all(0 <= legacy[name] <= CALLBACK_ATOL
               for name in ("legacy_residual_linf", "amrex_residual_linf"))
        and math.isclose(float(np.max(np.abs(callback))), legacy["amrex_residual_linf"],
                         rel_tol=1e-12, abs_tol=1e-14),
        "amrex_converged": amrex["iterations"] > 0 and 0 <= amrex["residual_linf"] <= 1e-12
        and amrex["initial_residual_linf"] > 1e-4,
    }
    summary["gates"] = {key: bool(value) for key, value in gates.items()}
    summary["status"] = "PASS" if all(gates.values()) else "FAIL"
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", required=True, type=Path)
    parser.add_argument("--amrex", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="snes-", dir=args.work.resolve()))
    print(f"PETSc SNES comparison artifacts: {work}", flush=True)
    fixture = Path(__file__).resolve().parent
    for name in ("control.dat", "bcs.dat"):
        shutil.copyfile(fixture / name, work / name)
    invoke(args.amrex.resolve(), "amrex", work)
    invoke(args.legacy.resolve(), "legacy", work)
    report = compare(work)
    original = fixture.parents[2] / "vwis2.0"
    report["original_source_sha256"] = {
        name: hashlib.sha256((original / name).read_bytes()).hexdigest()
        for name in ("Integrator.C", "RHSSolver.C", "CurvGrid.C", "UData.C", "BcsUtility.C", "WallFunctions.C")}
    (work / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    require(report["status"] == "PASS", f"legacy momentum comparison failed; see {work / 'audit.json'}")


if __name__ == "__main__":
    main()
