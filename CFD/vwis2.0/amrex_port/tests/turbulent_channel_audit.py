#!/usr/bin/env python3
"""Verify the plane channel through its regular executable and restart path."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(exe, work, *settings, expected_error=None, timeout=90):
    result = subprocess.run([str(exe), *settings], cwd=work, capture_output=True, text=True,
                            timeout=timeout, check=False)
    output = result.stdout + result.stderr
    if expected_error is None:
        require(result.returncode == 0, output)
    else:
        require(result.returncode != 0 and expected_error in output, output)
    return output


def help_audit(exe, work):
    help_dir = work / "help"
    help_dir.mkdir()
    invocations = (
        ("-h",),
        ("--help",),
        ("nx=4", "ny=4", "nz=4", "steps=1", "report=unexpected.json",
         "checkpoint=unexpected.chk", "--help"),
    )
    for arguments in invocations:
        output = run(exe, help_dir, *arguments, timeout=10)
        require(all(key in output for key in ("Usage", "Single-rank", "cuFFT", "DFT",
                                              "sample_interval", "restart", "_Docs/06_")),
                f"Channel help is incomplete: {output}")
        require("Initializing AMReX" not in output, "Channel help initialized AMReX")
        require(not any(help_dir.iterdir()), "Channel help published files")


def load(path):
    return json.loads(path.read_text())


def laminar_audit(exe, work):
    errors = []
    for ny in (12, 24, 48):
        report = f"laminar-{ny}.json"
        run(exe, work, "nx=7", f"ny={ny}", "nz=5", "laminar=1", "dt=0.0001",
            "steps=5", "sample_interval=0", f"report={report}")
        result = load(work / report)
        final = result["final"]
        require(result["guard_passed"], "laminar stability guard failed")
        require(abs(final["wall_shear_lower"] - 1.0) < 1e-11
                and abs(final["wall_shear_upper"] + 1.0) < 1e-11,
                "laminar friction differs from the imposed pressure gradient")
        require(result["laminar_max_discrete_velocity_error"] < 1e-10,
                "laminar discrete steady state drifted in time")
        error = max(abs(u - y * (2 - y) / (2 * result["nu"]))
                    for u, y in zip(final["center"]["u"], result["y_center"]))
        errors.append(error)
    orders = [math.log2(coarse / fine) for coarse, fine in zip(errors, errors[1:])]
    require(all(1.85 < order < 2.2 for order in orders),
            f"laminar spatial orders {orders} from errors {errors}")
    print(f"Laminar continuum max errors {errors}, observed orders {orders}")


def momentum_audit(result, rows):
    require([row["step"] for row in rows] == [4, 10, 16, 22, 28],
            "sample anchor or sample steps differ from the configured schedule")
    require(rows[0]["kind"] == "anchor" and rows[0]["budget"] is None,
            "missing spinup-end anchor")
    errors = []
    for left, right in zip(rows, rows[1:]):
        require(right["kind"] == "sample" and right["window_start_step"] == left["step"],
                "sample window is discontinuous")
        duration = right["window_steps"] * result["dt"]
        flux = right["budget"]
        require(flux["uv"][0] == flux["uv"][-1] == flux["sgs"][0] == flux["sgs"][-1] == 0.0,
                "wall-normal transport or SGS wall traction differs from zero")
        shear = [molecular + sgs - transport
                 for molecular, sgs, transport in zip(flux["viscous"], flux["sgs"], flux["uv"])]
        require(shear == flux["total"], "inconsistent native total shear")
        for ua, ub, ta, tb, dy in zip(left["center"]["u"], right["center"]["u"], shear,
                                     shear[1:], result["dy"]):
            errors.append(abs((ub - ua) / duration - (tb - ta) / dy - result["acceleration"]))
    require(max(errors) < 1e-9, f"native plane momentum defect {max(errors)}")
    require(result["guard_passed"] and result["max_abs_divergence"] < 1e-10,
            "turbulent run lost the solenoidal constraint")
    require(result["final"]["fluctuation_kinetic_energy"] > 0.01
            and result["final"]["max_eddy_viscosity"] > 0.0,
            "turbulent initialization or SGS closure collapsed")
    print(f"Native stage-weighted plane momentum max defect {max(errors)}")


def restart_audit(exe, work):
    run(exe, work, "nx=13", "ny=16", "nz=11", "steps=3", "spinup=4",
        "sample_interval=6", "report=start.json", "checkpoint=start.chk")
    run(exe, work, "restart=start.chk", "steps=28", "report=full.json",
        "checkpoint=full.chk", "samples=full.jsonl")
    run(exe, work, "restart=start.chk", "steps=14", "report=half.json",
        "checkpoint=half.chk", "samples=split.jsonl")
    run(exe, work, "restart=half.chk", "steps=28", "report=split.json",
        "checkpoint=split.chk", "samples=split.jsonl")

    expected_field = (work / "full.chk").read_bytes()
    expected_rows = (work / "full.jsonl").read_bytes()
    require((work / "split.chk").read_bytes() == expected_field
            and (work / "split.jsonl").read_bytes() == expected_rows,
            "restarting mid-window changed the exact solver state or plane statistics")
    rows = [json.loads(line) for line in expected_rows.splitlines()]
    momentum_audit(load(work / "split.json"), rows)

    run(exe, work, "restart=half.chk", "steps=28", "report=recovered.json",
        "checkpoint=recovered.chk", "samples=split.jsonl")
    require((work / "recovered.chk").read_bytes() == expected_field
            and (work / "split.jsonl").read_bytes() == expected_rows
            and len(list(work.glob("split.jsonl.before-restart.*"))) == 1,
            "sample log reconciliation did not preserve exact continuation")

    if (work / "start.chk").stat().st_size < 128:
        raise RuntimeError("checkpoint unexpectedly small")
    damaged = bytearray((work / "start.chk").read_bytes())
    damaged[len(damaged) // 2] ^= 1
    (work / "altered.chk").write_bytes(damaged)
    (work / "truncated.chk").write_bytes(damaged[:-5])
    run(exe, work, "restart=altered.chk", "steps=5", "report=corrupt.json",
        expected_error="Invalid channel checkpoint checksum")
    run(exe, work, "restart=truncated.chk", "steps=5", "report=corrupt.json",
        expected_error="Invalid channel checkpoint payload size")
    run(exe, work, "restart=start.chk", "dt=0.001", "steps=5", "report=corrupt.json",
        expected_error="Restart configuration differs")
    require(not (work / "corrupt.json").exists(), "invalid restart published an output report")
    print("Mid-window restart and sample reconciliation reproduce identical bytes")


    # Reject collisions through existing symlinks and hardlinks and through
    # a dangling link that would otherwise create the later report path.
    start_contents = (work / "start.chk").read_bytes()
    (work / "report-alias.json").symlink_to("start.chk")
    os.link(work / "start.chk", work / "sample-alias.jsonl")
    (work / "dangling-sample.jsonl").symlink_to("later-report.json")
    run(exe, work, "restart=start.chk", "steps=5", "report=report-alias.json",
        expected_error="need distinct paths")
    run(exe, work, "restart=start.chk", "steps=5", "report=colliding.json",
        "samples=sample-alias.jsonl", expected_error="need distinct paths")
    run(exe, work, "steps=1", "report=later-report.json", "samples=dangling-sample.jsonl",
        expected_error="need distinct paths")
    require((work / "start.chk").read_bytes() == start_contents
            and (work / "report-alias.json").is_symlink()
            and not (work / "later-report.json").exists(),
            "path validation changed a conflicting target")

    os.link(work / "full.jsonl", work / "linked-sample.jsonl")
    run(exe, work, "restart=half.chk", "steps=20", "report=linked-continue.json",
        "samples=linked-sample.jsonl")
    require((work / "full.jsonl").read_bytes() == expected_rows
            and [json.loads(line)["step"] for line in
                 (work / "linked-sample.jsonl").read_bytes().splitlines()] == [4, 10, 16],
            "reconciliation through a sample alias changed the original log")

    (work / "in-place.chk").write_bytes(start_contents)
    run(exe, work, "restart=in-place.chk", "checkpoint=in-place.chk", "steps=28",
        "report=in-place.json", "samples=none")
    require((work / "in-place.chk").read_bytes() == expected_field,
            "explicit in-place checkpoint continuation failed")


def invalid_options_audit(exe, work):
    run(exe, work, "nx=3", "steps=1", "report=invalid.json",
        expected_error="require at least four cells")
    run(exe, work, "lx=1e-200", "steps=1", "report=invalid.json",
        expected_error="Invalid channel physics parameters")
    run(exe, work, "sample_interval=0", "integrate_budget=1", "steps=1", "report=invalid.json",
        expected_error="Invalid channel run controls")
    require(not (work / "invalid.json").exists(), "invalid options published a report")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    exe = args.exe.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.work) as name:
        work = Path(name)
        help_audit(exe, work)
        laminar_audit(exe, work)
        restart_audit(exe, work)
        invalid_options_audit(exe, work)


if __name__ == "__main__":
    main()
