#!/usr/bin/env python3
"""Compare CUDA MAC plane-channel trajectories across one and two MPI ranks."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

from turbulent_channel_audit import load, momentum_audit, require


HEADER = struct.Struct("<8sI3i7dQ2iIQ3i2Q")
RUN_ID_INDEX = -6
REL_TOL = 2e-12
ABS_TOL = 2e-12


def compare_values(expected, actual, path):
    if isinstance(expected, dict):
        require(expected.keys() == actual.keys(), f"{path}: keys differ")
        return max((compare_values(expected[key], actual[key], f"{path}.{key}")
                    for key in expected), default=0.0)
    if isinstance(expected, (list, tuple)):
        require(len(expected) == len(actual), f"{path}: lengths differ")
        return max((compare_values(a, b, f"{path}[{i}]")
                    for i, (a, b) in enumerate(zip(expected, actual))), default=0.0)
    if isinstance(expected, float):
        require(math.isfinite(expected) and math.isfinite(actual)
                and math.isclose(expected, actual, rel_tol=REL_TOL, abs_tol=ABS_TOL),
                f"{path}: expected {expected:.17g}, got {actual:.17g}")
        return abs(expected - actual)
    require(expected == actual, f"{path}: expected {expected!r}, got {actual!r}")
    return 0.0


def read_checkpoint(path):
    data = path.read_bytes()
    header = HEADER.unpack_from(data)
    require(header[:2] == (b"AVWCHAN1", 0x01020304), f"{path}: invalid header signature")
    state_size = header[-2] + header[-1]
    require(len(data) == HEADER.size + 8 * (state_size + 1), f"{path}: invalid payload size")
    state = struct.unpack_from(f"<{state_size}d", data, HEADER.size)
    return header, state


def compare_checkpoints(expected_path, actual_path, *, fresh=False):
    expected_header, expected = read_checkpoint(expected_path)
    actual_header, actual = read_checkpoint(actual_path)
    if fresh:
        expected_header = expected_header[:RUN_ID_INDEX] + expected_header[RUN_ID_INDEX + 1:]
        actual_header = actual_header[:RUN_ID_INDEX] + actual_header[RUN_ID_INDEX + 1:]
    require(expected_header == actual_header, f"{actual_path}: checkpoint metadata differs")
    velocity_count = actual_header[-2]
    velocity_error = compare_values(expected[:velocity_count], actual[:velocity_count],
                                    f"{actual_path.name}.velocity")
    budget_error = compare_values(expected[velocity_count:], actual[velocity_count:],
                                  f"{actual_path.name}.budget")
    print(f"{actual_path.name}: maximum absolute velocity difference {velocity_error:.3g}, "
          f"budget difference {budget_error:.3g}")


def sample_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify_bindings(output, gpu_aware, shared_pinned):
    matches = re.findall(r"Channel rank=(\d) cuda_device=(\d+) cuda_uuid=([0-9a-f]{32}) "
                         r"y=\[(\d+),(\d+)\)", output)
    require([(rank, begin, end) for rank, _, _, begin, end in matches]
            == [("0", "0", "7"), ("1", "7", "15")], f"Unexpected slab assignment\n{output}")
    require(matches[0][2] != matches[1][2], f"CUDA UUIDs overlap\n{output}")
    require("channel_gpus=2" in output and f"channel_gpu_aware_mpi={int(gpu_aware)}" in output
            and f"channel_shared_pinned={int(shared_pinned)}" in output,
            f"Unexpected GPU count or transport mode\n{output}")


def audit(args, work):
    def run(*settings, ranks=1, dual=False, expected_error=None, env=None):
        command = [str(args.exe.resolve())]
        if ranks > 1:
            command = [args.mpi_exec, args.mpi_numproc_flag, str(ranks), *args.mpi_preflag,
                       *command, *args.mpi_postflag]
        if dual:
            command += ["channel_gpus=2", f"channel_gpu_aware_mpi={int(args.gpu_aware_mpi)}",
                        f"channel_shared_pinned={int(args.shared_pinned)}"]
        command += settings
        launch_env = os.environ.copy() if env is None else env
        launch_env["AMREX_THE_ARENA_INIT_SIZE"] = "134217728"
        result = subprocess.run(command, cwd=work, env=launch_env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, timeout=90, check=False)
        if expected_error:
            require(result.returncode != 0 and expected_error in result.stdout,
                    f"Expected {expected_error!r} from {command}\n{result.stdout}")
        else:
            require(result.returncode == 0, f"{command}\n{result.stdout}")
            if dual:
                verify_bindings(result.stdout, args.gpu_aware_mpi, args.shared_pinned)

    seed = ("nx=13", "ny=15", "nz=11", "steps=3", "spinup=4", "sample_interval=6")
    run(*seed, "report=seed.json", "checkpoint=seed.chk")
    run(*seed, "report=dual-seed.json", "checkpoint=dual-seed.chk", ranks=2, dual=True)
    compare_checkpoints(work / "seed.chk", work / "dual-seed.chk", fresh=True)
    dual_seed = load(work / "dual-seed.json")
    dual_header, _ = read_checkpoint(work / "dual-seed.chk")
    require(dual_seed["run_id"] == dual_seed["final"]["run_id"] == str(dual_header[RUN_ID_INDEX]),
            "Fresh dual rank run used inconsistent run IDs")

    run("restart=seed.chk", "steps=29", "checkpoint_interval=9", "report=reference.json",
        "checkpoint=reference.chk", "samples=reference.jsonl")
    run("restart=seed.chk", "steps=29", "checkpoint_interval=9", "report=dual.json",
        "checkpoint=dual.chk", "samples=dual.jsonl", ranks=2, dual=True)
    run("restart=seed.chk", "steps=14", "report=half-dual.json", "checkpoint=half-dual.chk",
        "samples=to-single.jsonl", ranks=2, dual=True)
    run("restart=half-dual.chk", "steps=29", "report=to-single.json", "checkpoint=to-single.chk",
        "samples=to-single.jsonl")
    run("restart=seed.chk", "steps=14", "report=half-single.json", "checkpoint=half-single.chk",
        "samples=to-dual.jsonl")
    run("restart=half-single.chk", "steps=29", "report=to-dual.json", "checkpoint=to-dual.chk",
        "samples=to-dual.jsonl", ranks=2, dual=True)

    reference = load(work / "reference.json")
    rows = sample_rows(work / "reference.jsonl")
    print(f"Floating-point comparisons use absolute and relative tolerances of {ABS_TOL:g} and {REL_TOL:g}")
    for stem in ("dual", "to-single", "to-dual"):
        compare_checkpoints(work / "reference.chk", work / f"{stem}.chk")
        report = load(work / f"{stem}.json")
        require(report["schema_version"] == reference["schema_version"] == 1
                and report["backend"] == reference["backend"] == "CUDA",
                f"{stem}: report schema or backend differs")
        compare_values(reference["final"], report["final"], f"{stem}.final")
        samples = sample_rows(work / f"{stem}.jsonl")
        error = compare_values(rows, samples, f"{stem}.samples")
        momentum_audit(report, samples)
        print(f"{stem}: maximum absolute sample difference {error:.3g}")

    run("channel_gpus=3", "report=invalid.json", expected_error="channel_gpus must be 1 or 2")
    run("channel_gpu_aware_mpi=1", "report=invalid.json",
        expected_error="channel_gpu_aware_mpi=1 requires channel_gpus=2")
    run("channel_gpus=2", "channel_gpu_aware_mpi=2", "report=invalid.json", ranks=2,
        expected_error="channel_gpu_aware_mpi must be 0 or 1")
    run("channel_shared_pinned=1", "report=invalid.json",
        expected_error="channel_shared_pinned=1 requires channel_gpus=2")
    run("channel_gpus=2", "channel_shared_pinned=2", "report=invalid.json", ranks=2,
        expected_error="channel_shared_pinned must be 0 or 1")
    run("channel_gpus=2", "channel_shared_pinned=1", "channel_gpu_aware_mpi=1",
        "report=invalid.json", ranks=2,
        expected_error="channel_shared_pinned=1 and channel_gpu_aware_mpi=1 are mutually exclusive")
    run("channel_gpus=2", "report=invalid.json",
        expected_error="channel_gpus=2 requires exactly two ranks")
    run("report=invalid.json", ranks=2,
        expected_error="requires one AMReX rank unless channel_gpus=2 is specified")
    # Preserve the first allocated device even when CUDA_VISIBLE_DEVICES uses UUIDs.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    run("report=invalid.json", ranks=2, dual=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": visible},
        expected_error="requires distinct CUDA GPU UUIDs")
    run(*seed, "report=invalid.json", "samples=reference.jsonl", ranks=2, dual=True,
        expected_error="Channel sample log already exists")
    require(not (work / "invalid.json").exists(), "Rejected invocations published a report")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--mpi-exec", default="mpiexec")
    parser.add_argument("--mpi-numproc-flag", default="-n")
    parser.add_argument("--mpi-preflag", action="append", default=[])
    parser.add_argument("--mpi-postflag", action="append", default=[])
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument("--gpu-aware-mpi", action="store_true")
    transport.add_argument("--shared-pinned", action="store_true")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.work) as name:
        audit(args, Path(name))


if __name__ == "__main__":
    main()
