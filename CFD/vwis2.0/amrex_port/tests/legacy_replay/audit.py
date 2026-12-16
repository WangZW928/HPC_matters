#!/usr/bin/env python3
"""Run and verify the original predictor, pressure correction and field output."""

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from taylor_green import ADVANCES, DT, fields_at, read_native, seed

PRESSURE_LIMIT = 1e-11
VELOCITY_DIVERGENCE_LIMIT = 1e-10
SNES_ABSOLUTE_LIMIT = 1e-8
PHYSICAL = (slice(1, -1),) * 3


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def require_cn_report(report):
    require(report.get("time_scheme") in (None, "coupled_cn", "vwis_cn") and
            all(row.get("time_scheme") != "vwis_bdf2" and row.get("time_coefficient", 1) in (None, 0, 1)
                for row in report.get("series", ())),
            "this midpoint-pressure audit requires CN; use native_time.py for BDF2")
    require(report.get("initial_step", 0) == 0 and report.get("status", "COMPLETED") == "COMPLETED",
            "this midpoint-pressure audit requires an uninterrupted report from step zero")


def rms(field):
    return float(np.sqrt(np.mean(field**2)))


def logs(path, advances, dt):
    contents = path.read_text()
    times = re.findall(r"^Time: (\d+)\s+(\S+)", contents, re.MULTILINE)
    require(len(times) == advances and all(
        int(index) == n and abs(float(time) - n * dt) <= 5e-7 for n, (index, time) in enumerate(times)),
        "original outer time loop missing or misaligned")
    raw_snes = re.findall(r"^REPLAY_SNES (.*)$", contents, re.MULTILINE)
    raw_hypre = re.findall(r"^REPLAY_HYPRE (.*)$", contents, re.MULTILINE)
    raw_divergence = re.findall(r"^Maxdiv (\d+) \d+ (\S+)", contents, re.MULTILINE)
    require(len(raw_snes) == len(raw_hypre) == len(raw_divergence) == advances,
            "missing original SNES, Poisson, or projection diagnostics")
    rows = []
    for n, (snes, hypre, (div_index, divergence)) in enumerate(zip(raw_snes, raw_hypre, raw_divergence)):
        s = {k: float(v) for k, v in (pair.split("=") for pair in snes.split())}
        p = {k: float(v) for k, v in (pair.split("=") for pair in hypre.split())}
        require(all(math.isfinite(x) for row in (s, p) for x in row.values()), "nonfinite solver status")
        require(s["code"] == 0 and s["reason"] > 0 and 0 < s["iterations"] < 50
                and 0 <= s["residual"] <= SNES_ABSOLUTE_LIMIT, f"step {n}: original SNES failed")
        require(p["rhs_norm"] > 0, f"step {n}: pressure correction was trivial")
        p["verified_relative"] = p["true_residual"] / p["rhs_norm"]
        require(p["code"] == p["previous_error"] == p["preconditioner_error"] == 0
                and p["converged"] == 1 and 0 < p["iterations"] < 300
                and 0 <= p["verified_relative"] <= PRESSURE_LIMIT,
                f"step {n}: original pressure system did not converge: {p}")
        norm_prior = p["first_relative"]
        require(p["restarts"] >= 0 and (p["restarts"] == 0 or norm_prior > PRESSURE_LIMIT),
                f"step {n}: retry ledger does not match the first true residual")
        require(int(div_index) == n and 0 <= float(divergence) <= VELOCITY_DIVERGENCE_LIMIT,
                f"step {n}: original projection divergence")
        rows.append({"advance": n+1, "snes": s, "hypre": p,
                     "original_divergence_linf": float(divergence)})
    return rows


def native_fields(directory, shape, index, dt):
    def field(prefix, components=1):
        return read_native(directory / f"{prefix}{index:06d}_0.dat", shape, components)[PHYSICAL]

    velocity = field("ufield", 3)
    pressure = field("pfield").astype(float)
    high_flux = field("vfield", 3)
    marker = field("nvfield")
    require(np.max(np.abs(marker)) == 0, "native output unexpectedly contains IBM cells")
    low_flux = np.stack([np.roll(high_flux[..., d], 1, axis=2-d) for d in range(3)], axis=-1)
    time = (index+1)*dt
    exact_velocity, end_pressure, exact_high_flux = fields_at(shape, time)
    _, midpoint_pressure, _ = fields_at(shape, time-.5*dt)
    exact_velocity = exact_velocity[PHYSICAL]
    exact_high_flux = exact_high_flux[PHYSICAL]
    p_mean = float(np.mean(pressure))
    pressure -= p_mean
    end_pressure = end_pressure[PHYSICAL]
    midpoint_pressure = midpoint_pressure[PHYSICAL]
    div = np.sum(high_flux-low_flux, axis=-1) * math.prod(shape)
    section_flow = []
    positive_flow = []
    positive_flow_reference = []
    for d in range(3):
        axes = tuple(a for a in range(3) if a != 2-d)
        section_flow.append(float(np.max(np.abs(np.sum(high_flux[..., d], axis=axes)))))
        positive_flow.append(float(np.max(np.sum(np.maximum(high_flux[..., d], 0), axis=axes))))
        positive_flow_reference.append(float(np.max(
            np.sum(np.maximum(exact_high_flux[..., d], 0), axis=axes))))
    diagnostics = {
        "file_index": index, "advance": index+1, "velocity_time": time,
        "pressure_reference_end_time": time, "pressure_reference_midpoint_time": time-.5*dt,
        "velocity_relative_l2": rms(velocity-exact_velocity)/rms(exact_velocity),
        "face_flux_relative_l2": rms(high_flux-exact_high_flux)/rms(exact_high_flux),
        "pressure_relative_l2_end": rms(pressure-end_pressure)/rms(end_pressure),
        "pressure_relative_l2_midpoint": rms(pressure-midpoint_pressure)/rms(midpoint_pressure),
        "pressure_mean": p_mean, "pressure_rms": rms(pressure),
        "divergence_linf": float(np.max(np.abs(div))),
        "section_signed_flux_linf": section_flow, "section_positive_flux_max": positive_flow,
        "section_positive_flux_exact_max": positive_flow_reference,
        "kinetic_energy": .5*float(np.mean(np.sum(velocity**2, axis=-1))),
    }
    require(diagnostics["divergence_linf"] <= VELOCITY_DIVERGENCE_LIMIT and
            max(section_flow) <= 1e-10 and abs(p_mean) <= 1e-10,
            f"file {index}: native divergence, flow balance or pressure datum")
    require(diagnostics["pressure_rms"] > .005 and min(positive_flow[:2]) > .01
            and all(abs(a-e) <= .01*e + 1e-10
                    for a, e in zip(positive_flow, positive_flow_reference)),
            f"file {index}: pressure or one-way transport signal")
    return diagnostics, (low_flux, velocity, pressure+p_mean)


def write_canonical(path, fields):
    flux, velocity, pressure = fields
    z, y, x = np.indices(pressure.shape)
    data = np.column_stack((x.ravel(), y.ravel(), z.ravel(), flux.reshape(-1, 3),
                            velocity.reshape(-1, 3), pressure.ravel()))
    np.savetxt(path, data, delimiter=",", fmt=["%d"]*3+["%.17g"]*7,
               header="i,j,k,Fx,Fy,Fz,u,v,w,P", comments="")


def launch(executable, directory):
    with (directory / "original.log").open("w") as log:
        result = subprocess.run([str(executable)], cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                                timeout=300)
    require(result.returncode == 0, f"original main.C exited {result.returncode}: {directory}")


def run_case(executable, work, grid, dt, advances):
    shape = (grid, grid, 4)
    directory = work / f"grid-{grid}"
    seed(directory, shape, dt, advances)
    launch(executable, directory)
    convergence = logs(directory / "original.log", advances, dt)
    outputs = []
    for index in range(1, advances):
        diagnostics, canonical = native_fields(directory, shape, index, dt)
        outputs.append(diagnostics)
    write_canonical(directory / "canonical-final.csv", canonical)
    require(outputs[-1]["kinetic_energy"] < outputs[0]["kinetic_energy"] and
            outputs[-1]["velocity_relative_l2"] < .04 and
            outputs[-1]["pressure_relative_l2_midpoint"] < .16,
            "physical velocity or pressure failed to match the analytic decaying vortex")
    return {"grid": shape, "advances": advances, "outputs": outputs, "solver": convergence,
            "directory": directory.name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="legacy-", dir=args.work.resolve()))
    print(f"Original VWiS replay artifacts: {work}", flush=True)
    executable = args.exe.resolve()
    runs = [run_case(executable, work, grid, DT, ADVANCES) for grid in (16, 32)]
    orders = {}
    for key in ("velocity_relative_l2", "face_flux_relative_l2", "pressure_relative_l2_midpoint"):
        coarse, fine = (run["outputs"][-1][key] for run in runs)
        orders[key] = math.log2(coarse / fine)
    require(all(1.5 <= order <= 2.5 for order in orders.values()), f"legacy spatial orders: {orders}")

    # The legacy main loop can produce native files after a pressure failure.
    # Check that audited success never uses process status alone.
    rejection = work / "pressure-iteration-limit"
    seed(rejection, (16, 16, 4), DT, 3)
    control = rejection / "control.dat"
    control.write_text(control.read_text().replace("-poisson_it 300", "-poisson_it 1")
                       .replace("-replay_pressure_retries 14", "-replay_pressure_retries 0"))
    launch(executable, rejection)
    try:
        logs(rejection / "original.log", 3, DT)
    except RuntimeError as error:
        require("original pressure system did not converge" in str(error),
                f"unexpected negative control failure: {error}")
    else:
        raise RuntimeError("pressure iteration-limit negative case incorrectly passed")
    build_hashes = json.loads((executable.parent / "original_sha256.json").read_text())
    (work / "audit.json").write_text(json.dumps({
        "status": "PASS", "original_sources": build_hashes, "spatial_orders": orders,
        "runs": runs, "pressure_iteration_limit_rejected": True,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
