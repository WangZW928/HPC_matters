#!/usr/bin/env python3
"""Compare the historical and budget-controlled M2 startup projections."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from coupled_pressure_reference import initial_face, rhs
from pressure_increment_audit import require, run

RHS_BUDGET = 1e-8


def rms(field):
    return float(np.sqrt(np.mean(field**2)))


def validate(report, control, dt, ranks):
    require(report["schema"] == "avwis-pressure-increment-v1" and report["status"] == "PASS"
            and report["dt"] == dt and report["ranks"] == ranks and report["n_cell"] == [16, 16, 4], "original M2 contract")
    require(report["max_divergence"] <= 1e-10 and report["max_full_relative_residual"] <= 1e-11
            and report["momentum_drift"] <= 1e-12 and report["update_error"] == 0,
            "original projection and momentum gates")
    data = report["startup_projection"]
    require(data["control"] == control and data["rhs_budget"] == RHS_BUDGET,
            "incorrect startup control configuration")
    replayed = control and data["original_rhs_linf"] > RHS_BUDGET
    require(data["replayed"] == replayed, "startup replay did not follow the budget")
    volume = 1.1 * .9 * 1.05 / (16 * 16 * 4)
    measured_rhs = float(np.max(np.abs(report["initial_net_flux"]))) / (volume * dt)
    require(np.isclose(data["accepted_rhs_linf"], measured_rhs, rtol=1e-10, atol=0),
            "reported startup RHS disagrees with authoritative net flux")
    require(0 <= data["original_full_relative_residual"] <= 1e-11
            and 0 <= data["accepted_full_relative_residual"] <= (5e-13 if replayed else 1e-11),
            "startup projection residual gate")
    if control:
        require(measured_rhs <= RHS_BUDGET, "startup RHS budget exceeded")
    first = report["series"][0]
    p = np.asarray(first["P"])
    phi = np.asarray(first["Phi"])
    require(first["pressure_time"] == 0 and first["velocity_time"] == dt
            and p.size == 1024 and np.isfinite(p).all() and np.array_equal(p, phi),
            "first physical pressure layer and P=Phi")
    initial_u = np.asarray(report["initial_Ucat"])
    first_u = np.asarray(first["Ucat"])
    require(initial_u.size == first_u.size == 3 * p.size
            and np.isfinite(initial_u).all() and np.isfinite(first_u).all(), "velocity samples")
    return data, p, initial_u, first_u


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--mpi-exec")
    parser.add_argument("--ranks", type=int, default=4)
    args = parser.parse_args()
    args.exe = args.exe.resolve()
    args.input = args.input.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    args.work = Path(tempfile.mkdtemp(prefix="startup-", dir=args.work.resolve()))
    print(f"M2 startup audit artifacts: {args.work}", flush=True)
    summary = []
    ranks = args.ranks if args.mpi_exec else 1
    exact_pressure = rhs(initial_face())[1].ravel(order="F")
    original_pressures, controlled_pressures = [], []
    for dt in (.0005, .00025, .000125):
        original = validate(run(args, f"original-{dt}", dt, 2), False, dt, ranks)
        controlled = validate(run(args, f"controlled-{dt}", dt, 2, startup_control=True), True, dt, ranks)
        history, p_raw, u_raw, first_u_raw = original
        replay, p_controlled, u_controlled, first_u_controlled = controlled
        require(history["original_rhs_linf"] == replay["original_rhs_linf"],
                "history and controlled runs must begin with the same original projection")
        original_pressures.append(p_raw)
        controlled_pressures.append(p_controlled)
        summary.append({"dt": dt, "original": history, "controlled": replay,
                        "initial_velocity_change_linf": float(np.max(np.abs(u_controlled - u_raw))),
                        "first_velocity_change_linf": float(np.max(np.abs(first_u_controlled - first_u_raw))),
                        "first_pressure_change_rms": rms(p_controlled - p_raw),
                        "original_first_pressure_error_rms": rms(p_raw - exact_pressure),
                        "controlled_first_pressure_error_rms": rms(p_controlled - exact_pressure)})
    # At a larger dt the same measured projection residual is already small
    # enough after division by dt, so enabling control must skip the replay.
    larger_dt = .004
    original_skip = validate(run(args, "original-budget-within", larger_dt, 2),
                             False, larger_dt, ranks)
    controlled_skip = validate(run(args, "controlled-budget-within", larger_dt, 2, startup_control=True),
                               True, larger_dt, ranks)
    require(not controlled_skip[0]["replayed"]
            and all(rms(a - b) <= 1e-12 for a, b in zip(original_skip[1:], controlled_skip[1:])),
            "startup control changed a state already within budget")
    pressure_spread = [[rms(coarse - fine) for coarse, fine in zip(fields, fields[1:])]
                       for fields in (original_pressures, controlled_pressures)]
    passed = all(item["controlled"]["replayed"] and
                 item["initial_velocity_change_linf"] <= 1e-10 and
                 item["first_velocity_change_linf"] <= 1e-10 and
                 item["controlled_first_pressure_error_rms"] <= item["original_first_pressure_error_rms"] / 4
                 for item in summary)
    passed = passed and all(raw > 0 and controlled <= raw / 4
                            for raw, controlled in zip(*pressure_spread))
    report = {"status": "PASS" if passed else "FAIL", "cases": summary,
              "within_budget_no_replay": {"dt": larger_dt, **controlled_skip[0]},
              "original_first_pressure_dt_sensitivity_rms": pressure_spread[0],
              "controlled_first_pressure_dt_sensitivity_rms": pressure_spread[1]}
    path = args.work / "audit.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    require(passed, f"startup pressure/velocity acceptance failed, see {path}")


if __name__ == "__main__":
    main()
