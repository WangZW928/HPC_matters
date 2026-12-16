#!/usr/bin/env python3
"""Exercise the public time controls, restart history, and rejection paths."""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def execute(work, name, executable, launcher, controls, prefix="", rejection=None):
    run_dir = work / name
    run_dir.mkdir()
    command = [*launcher, str(executable), *[prefix + item for item in controls]]
    (run_dir / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    with (run_dir / "run.log").open("w") as log:
        result = subprocess.run(command, cwd=run_dir, stdout=log, stderr=subprocess.STDOUT, timeout=120)
    report = run_dir / "run.json"
    if rejection:
        log = (run_dir / "run.log").read_text()
        require(result.returncode != 0 and rejection in log and not report.exists()
                and not (run_dir / "fields.csv").exists() and not list(run_dir.glob("*.staging-*")),
                f"{name}: expected unpublished rejection {rejection}, see {run_dir / 'run.log'}")
        return None
    require(result.returncode == 0 and report.is_file(), f"{name}: see {run_dir / 'run.log'}")
    require(not list(run_dir.glob("*.staging-*")), f"{name}: output staging leaked")
    return json.loads(report.read_text())


def time_rows(report, method, first, last, dt, compact=False, ranks=1):
    require(report["time_scheme"] == method and report["nonlinear_solver"] == "newton_gmres"
            and report["st"] == 1 and report["initial_step"] == first and report["stop_after"] == last
            and report["status"] == ("COMPLETED" if report["steps"] == last else "CHECKPOINTED")
            and report.get("ranks", report.get("nprocs")) == ranks, "run provenance mismatch")
    rows = report["series"]
    if compact:
        initial, *rows = rows
        require(initial["step"] == first and initial["pressure_status"] is None,
                "resumed initial snapshot was counted as an advance")
    require([row["step"] for row in rows] == list(range(first+1, last+1)), "accepted steps missing")
    for row in rows:
        step = row["step"]
        bdf2 = method == "vwis_bdf2" and step > 1
        pressure_time = dt*(step if bdf2 else step-.5)
        require(row["time_scheme"] == ("vwis_bdf2" if bdf2 else "vwis_cn")
                and row["time_coefficient"] == (1.5 if bdf2 else 1)
                and row["advance_status"] == "Converged"
                and math.isclose(row["pressure_time"], pressure_time, abs_tol=1e-16)
                and math.isclose(row.get("time", row.get("velocity_time")), dt*step, abs_tol=1e-16)
                and row["min_spacing"] > 0 and row["cfl_dt"] > 0
                and 0 <= row["final_residual_l2"] < row["initial_residual_l2"]
                and row["linear_iterations"] > 0 and row["nonlinear_evaluations"] > 0,
                f"bad time or solver diagnostics at step {step}")


def field_l2_difference(a, b, label):
    a, b = np.asarray(a), np.asarray(b)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
            f"{label}: incomplete or nonfinite data")
    error = float(np.linalg.norm(a-b))
    scale = float(np.linalg.norm(a))
    require(math.isfinite(error) and math.isfinite(scale), f"{label}: nonfinite norms")
    denominator = max(1e-4, scale)
    relative = error/denominator
    require(math.isfinite(relative), f"{label}: nonfinite relative difference")
    return {"l2_difference": error, "reference_l2": scale, "denominator": denominator,
            "relative_l2": relative}


def compare(a, b, label, tolerance=1e-12):
    difference = field_l2_difference(a, b, label)
    error, denominator = difference["l2_difference"], difference["denominator"]
    require(error <= tolerance*denominator, f"{label}: difference {error:.5e}, denominator {denominator:.5e}")


def compare_flow_fields(work, first, second):
    fields = []
    for name in (first, second):
        path = work / name / "fields.csv"
        with path.open() as stream:
            require(stream.readline().strip() == "i,j,k,Fx,Fy,Fz,u,v,w,P_accepted,P_aligned,Fy_top",
                    "BDF2 pressure field uses a midpoint label")
            data = np.loadtxt(stream, delimiter=",")
        require(data.shape == (216, 12), f"{name}: incomplete production field")
        fields.append(data)
    require(np.array_equal(fields[0][:, :3], fields[1][:, :3]), "restart reordered spatial indices")
    for n in range(3, 12):
        compare(fields[0][:, n], fields[1][:, n], f"production field column {n}")


def flow_audit(args, work, reader, writer):
    dt = .01
    base = ["n_cell=6 6 6", "dt=.01", "steps=4", "field_file=fields.csv", "report_file=run.json"]
    def run(name, opts, write=False, rejection=None):
        exe, launcher, box = (args.writer_flow, writer, 3) if write else (args.flow, reader, 4)
        return execute(work, name, exe, launcher, [*base, f"max_grid_size={box}", *opts],
                       "avwis.", rejection)

    cn = run("flow-cn", ["time_scheme=vwis_cn", "verify_rollback=1"])
    time_rows(cn, "vwis_cn", 0, 4, dt, ranks=args.ranks)
    require(cn["rollback_verified"] and
            all(math.isclose(x, .035, abs_tol=1e-16) for x in cn["pressure_sample_bracket"]),
            "CN rollback or final sample was not reported")
    bdf2 = ["time_scheme=vwis_bdf2", "pressure_sample_time=.01"]
    direct = run("flow-bdf2", [*bdf2, "verify_rollback=1"])
    time_rows(direct, "vwis_bdf2", 0, 4, dt, ranks=args.ranks)
    require(direct["schema"] == "avwis-general-flow-v2" and direct["rollback_verified"]
            and direct["pressure_sample_bracket"] == [.005, .02],
            "BDF2 did not use the CN-startup/BDF endpoint bracket")
    checkpoint = work / "flow-checkpoint"
    split = run("flow-split", [*bdf2, "stop_after=1", f"checkpoint_file={checkpoint}"], write=True)
    time_rows(split, "vwis_bdf2", 0, 1, dt, ranks=args.writer_ranks)
    require(not split["pressure_sample_ready"], "startup sampled beyond its own pressure time")
    restart_options = [*bdf2, f"restart_file={checkpoint}"]
    run("flow-rejected-retry", [*restart_options, "max_iterations=1", "relative_tolerance=1e-30",
        "absolute_tolerance=1e-30", f"checkpoint_file={work / 'failed-next'}"], rejection="status=")
    require(not (work / "failed-next").exists(), "rejected solve published a checkpoint")
    resumed = run("flow-resumed", restart_options)
    time_rows(resumed, "vwis_bdf2", 1, 4, dt, ranks=args.ranks)
    require(resumed["pressure_sample_ready"] and
            resumed["pressure_sample_bracket"] == direct["pressure_sample_bracket"],
            "native restart lost the lower pressure sample")
    compare_flow_fields(work, "flow-bdf2", "flow-resumed")
    run("flow-reject-history-as-cn", ["time_scheme=vwis_cn", "pressure_sample_time=.01",
        f"restart_file={checkpoint}"], rejection="contract mismatch")
    run("flow-reject-dt", [*restart_options, "dt=.008"], rejection="contract mismatch")
    run("flow-reject-bdf2-work", [*bdf2, "audit_energy_budget=1"], rejection="energy accounting")
    run("flow-reject-strouhal", [*bdf2, "st=2"], rejection="native time_scheme requires st=1")


def refresh_manifest(checkpoint):
    # Model valid file checksums with invalid history metadata.
    rows = []
    for file in sorted(checkpoint.iterdir()):
        if file.name == "Manifest":
            continue
        data = file.read_bytes()
        checksum = 14695981039346656037
        for octet in data:
            checksum = ((checksum ^ octet) * 1099511628211) & ((1 << 64)-1)
        rows.append(f"{json.dumps(file.name)} {len(data)} {checksum:x}\n")
    (checkpoint / "Manifest").write_text("".join(rows))


CHANNEL_RESTART_FIELDS = ("velocity", "pressure", "flux_i", "flux_j", "flux_k", "phi",
                          "predictor_flux_i", "predictor_flux_j", "predictor_flux_k",
                          "old_momentum_rate_flux_i", "old_momentum_rate_flux_j", "old_momentum_rate_flux_k",
                          "old_pressure_gradient_flux_i", "old_pressure_gradient_flux_j",
                          "old_pressure_gradient_flux_k", "outlet_flux_raw", "outlet_flux_clipped",
                          "outlet_flux_corrected")
CHANNEL_PRESSURE_FIELDS = ("pressure", "phi", "old_pressure_gradient_flux_i",
                           "old_pressure_gradient_flux_j", "old_pressure_gradient_flux_k")


def channel_step_differences(direct, restarted, split, same_layout=False):
    method = direct["time_scheme"]
    expected, actual = direct["series"][split:], restarted["series"]
    require(len(expected) == len(actual) and len(actual) > 0, "restart comparison has incomplete step coverage")
    case = "same layout" if same_layout else "reboxed"
    for resumed, original in zip(actual, expected):
        step = original["step"]
        require(resumed["step"] == step, "restart comparison uses different time layers")
        for field in CHANNEL_RESTART_FIELDS:
            label = f"{method} {case} {field} step {step}"
            require(field in original and field in resumed, f"{label}: missing field")
            # Reboxing can perturb a near-canceling divergence by roundoff
            # before division by dt. Apply the established channel field gates.
            tolerance = 1e-12 if same_layout else (1e-6 if field in CHANNEL_PRESSURE_FIELDS else 1e-9)
            yield field, step, label, tolerance, field_l2_difference(original[field], resumed[field], label)


def compare_channel_steps(direct, restarted, split, same_layout=False):
    for _, _, label, tolerance, difference in channel_step_differences(direct, restarted, split, same_layout):
        error, denominator = difference["l2_difference"], difference["denominator"]
        require(error <= tolerance*denominator, f"{label}: difference {error:.5e}, denominator {denominator:.5e}")


def channel_audit(args, work, reader, writer):
    dt = .0002
    base = ["analytic_fixture=1", "dt=0.0002", "viscosity=0.01",
            "steps=4", "report=run.json"]
    def run(name, opts, write=False, rejection=None):
        exe, launcher, box = (args.writer_channel, writer, 3) if write else (args.channel, reader, 4)
        return execute(work, name, exe, launcher, [*base, f"box_size={box}", *opts], rejection=rejection)

    for method in ("vwis_cn", "vwis_bdf2"):
        mode = [f"time_scheme={method}"]
        direct = run(method+"-continuous", mode)
        time_rows(direct, method, 0, 4, dt, ranks=args.ranks)
        checkpoint = work / f"{method}-checkpoint"
        split = 2
        stopped = run(method+"-split", [*mode, f"stop_after={split}", f"checkpoint_file={checkpoint}"],
                      write=True)
        time_rows(stopped, method, 0, split, dt, ranks=args.writer_ranks)
        restarted = run(method+"-resumed", [*mode, f"restart_file={checkpoint}"])
        time_rows(restarted, method, split, 4, dt, ranks=args.ranks)
        compare_channel_steps(direct, restarted, split)
        if direct["backend"] == "cpu" and args.ranks == 1:
            fixed_layout = work / f"{method}-same-layout-checkpoint"
            first = run(method+"-same-layout-split", [*mode, "stop_after=1", f"checkpoint_file={fixed_layout}"])
            time_rows(first, method, 0, 1, dt, ranks=args.ranks)
            same = run(method+"-same-layout-resumed", [*mode, f"restart_file={fixed_layout}"])
            time_rows(same, method, 1, 4, dt, ranks=args.ranks)
            compare_channel_steps(direct, same, 1, same_layout=True)
        require((checkpoint / "Ucat_previous_H").is_file(), "checkpoint omitted the inlet endpoint")
        require((checkpoint / "Fx_previous_H").is_file() == (method == "vwis_bdf2"),
                "unexpected previous flux layout")
    compact = run("channel-compact-resumed",
                  ["time_scheme=vwis_bdf2", "compact_report=1", f"restart_file={checkpoint}"])
    time_rows(compact, "vwis_bdf2", split, 4, dt, compact=True, ranks=args.ranks)
    require(compact["report_format"] == "compact-v2"
            and [row["step"] for row in compact["snapshots"]] == [2, 3, 4],
            "resumed snapshots lost absolute steps")

    first_bdf2 = work / "channel-bdf2-startup-checkpoint"
    run("channel-bdf2-startup", ["time_scheme=vwis_bdf2", "stop_after=1",
        f"checkpoint_file={first_bdf2}"])
    run("channel-reject-startup-bdf2-as-cn", ["time_scheme=vwis_cn",
        f"restart_file={first_bdf2}"], rejection="contract mismatch")
    wrong_history = work / "wrong-cn-history"
    shutil.copytree(work / "vwis_cn-checkpoint", wrong_history)
    for src in first_bdf2.glob("Fx_previous_*"):
        shutil.copy2(src, wrong_history)
    refresh_manifest(wrong_history)
    run("channel-reject-unexpected-cn-history", ["time_scheme=vwis_cn",
        f"restart_file={wrong_history}"], rejection="unexpected payload Fx_previous")
    for src in first_bdf2.glob("Fx_previous_D_*"):
        src.unlink()
    refresh_manifest(first_bdf2)
    run("channel-reject-missing-bdf2-startup-flux", ["time_scheme=vwis_bdf2",
        f"restart_file={first_bdf2}"], rejection="missing data for Fx_previous")

    bad_time = work / "bad-time"
    shutil.copytree(checkpoint, bad_time)
    header = bad_time / "Header"
    lines = header.read_text().splitlines()
    lines[-1] = "0 0"
    header.write_text("\n".join(lines) + "\n")
    refresh_manifest(bad_time)
    run("channel-reject-history-time", ["time_scheme=vwis_bdf2", f"restart_file={bad_time}"],
        rejection="invalid previous endpoint time")
    bad_pressure_time = work / "bad-pressure-time"
    shutil.copytree(checkpoint, bad_pressure_time)
    header = bad_pressure_time / "Header"
    lines = header.read_text().splitlines()
    step, time, pressure_time = lines[-3].split()
    lines[-3] = f"{step} {time} {math.nextafter(float(pressure_time), math.inf):.17g}"
    header.write_text("\n".join(lines) + "\n")
    refresh_manifest(bad_pressure_time)
    run("channel-reject-pressure-time", ["time_scheme=vwis_bdf2", "steps=2",
        f"restart_file={bad_pressure_time}"], rejection="inconsistent accepted pressure time")
    corrupt = work / "corrupt-history"
    shutil.copytree(checkpoint, corrupt)
    payload = next(corrupt.glob("Fx_previous_D_*"))
    data = bytearray(payload.read_bytes())
    data[-1] ^= 1
    payload.write_bytes(data)
    run("channel-reject-corrupt-history", ["time_scheme=vwis_bdf2", f"restart_file={corrupt}"],
        rejection="integrity mismatch")
    missing = work / "missing-history"
    shutil.copytree(checkpoint, missing)
    (missing / "Ucat_previous_H").unlink()
    refresh_manifest(missing)
    run("channel-reject-missing-inlet-history", ["time_scheme=vwis_bdf2", f"restart_file={missing}"],
        rejection="missing payload for Ucat_previous")
    run("channel-reject-boundary-contract", ["time_scheme=vwis_bdf2",
        "vwis_zero_padded_restart=1", f"restart_file={checkpoint}"], rejection="contract mismatch")
    startup_padding = work / "outlet-padding-checkpoint"
    padded = ["time_scheme=vwis_cn", "vwis_zero_padded_outlet_corners=1"]
    first = run("channel-outlet-padding", [*padded, "compact_report=1", "audit_discrete_work=1",
        "stop_after=1", f"checkpoint_file={startup_padding}"])
    time_rows(first, "vwis_cn", 0, 1, dt, compact=True, ranks=args.ranks)
    require(first["vwis_zero_padded_outlet_corners"] and "work" in first["series"][1],
            "outlet corner provenance or first-step discrete work missing")
    resumed = run("channel-outlet-padding-resumed", [*padded, f"restart_file={startup_padding}"])
    time_rows(resumed, "vwis_cn", 1, 4, dt, ranks=args.ranks)
    require(resumed["vwis_zero_padded_outlet_corners"], "outlet corner provenance was lost")
    run("channel-reject-outlet-padding-mismatch", ["time_scheme=vwis_cn",
        f"restart_file={startup_padding}"], rejection="contract mismatch")
    run("channel-reject-overlapping-padding", [*padded, "vwis_zero_padded_restart=1"],
        rejection="vwis_zero_padded_outlet_corners requires")
    run("channel-reject-coupled-padding", ["time_scheme=coupled_cn", "vwis_zero_padded_outlet_corners=1"],
        rejection="vwis_zero_padded_outlet_corners requires")
    run("channel-reject-discrete-work", ["time_scheme=vwis_bdf2", "compact_report=1",
        "audit_discrete_work=1"], rejection="audit_discrete_work requires a CN time_scheme")
    run("channel-reject-strouhal", ["time_scheme=vwis_cn", "St=0.5"],
        rejection="native time_scheme requires st=1")
    run("channel-reject-contradictory-controls", ["time_scheme=vwis_bdf2", "vwis_incremental=0"],
        rejection="vwis_incremental conflicts with time_scheme")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", type=Path, required=True)
    parser.add_argument("--channel", type=Path, required=True)
    parser.add_argument("--writer-flow", type=Path)
    parser.add_argument("--writer-channel", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--mpi-exec")
    parser.add_argument("--writer-mpi-exec")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--writer-ranks", type=int, default=1)
    args = parser.parse_args()
    args.flow = args.flow.resolve()
    args.channel = args.channel.resolve()
    args.writer_flow = (args.writer_flow or args.flow).resolve()
    args.writer_channel = (args.writer_channel or args.channel).resolve()
    reader = [args.mpi_exec, "-n", str(args.ranks)] if args.mpi_exec else []
    writer = [args.writer_mpi_exec, "-n", str(args.writer_ranks)] if args.writer_mpi_exec else []
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="time-restart-", dir=args.work.resolve()))
    print(f"VWiS time restart audit artifacts: {work}", flush=True)
    flow_audit(args, work, reader, writer)
    channel_audit(args, work, reader, writer)


if __name__ == "__main__":
    main()
