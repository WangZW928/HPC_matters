#!/usr/bin/env python3
"""Compare CPU or CUDA MAC channel trajectories across one and multiple MPI ranks."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

from turbulent_channel_audit import load, momentum_audit, require


HEADER = struct.Struct("<8sI3i7dQ2iIQ3i2Q")
CHECKSUM = struct.Struct("<Q")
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
    payload_end = HEADER.size + 8 * state_size
    require(len(data) == payload_end + CHECKSUM.size, f"{path}: invalid payload size")
    # Check the saved FNV-1a value before using the field data as a reference.
    checksum = 14695981039346656037
    for byte in memoryview(data)[:payload_end]:
        checksum = ((checksum ^ byte) * 1099511628211) & 0xffffffffffffffff
    require(checksum == CHECKSUM.unpack_from(data, payload_end)[0], f"{path}: invalid checksum")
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


def verify_bindings(output, report, ranks, ny, args):
    cuda = args.backend == "CUDA"
    device = r" cuda_device=(\d+) cuda_uuid=([0-9a-f]{32})" if cuda else ""
    matches = re.findall(r"Channel rank=(\d+) host=(\S+)" + device
                         + r" y=\[(\d+),(\d+)\)", output)
    ownership = [(int(row[0]), int(row[-2]), int(row[-1])) for row in matches]
    require(ownership == [(rank, ny * rank // ranks, ny * (rank + 1) // ranks)
                          for rank in range(ranks)],
            f"Unexpected slab assignment for {ny} rows over {ranks} ranks\n{output}")
    if cuda:
        require(len({row[3] for row in matches}) == ranks, f"CUDA UUIDs overlap\n{output}")
    hosts = {row[1] for row in matches}
    if args.nodes is not None and ranks == args.ranks:
        require(len(hosts) == args.nodes, f"Expected {args.nodes} hosts, got {hosts}\n{output}")

    gpu_count = ranks if cuda else 0
    gpu_aware = int(ranks > 1 and args.gpu_aware_mpi)
    shared_pinned = int(ranks > 1 and args.shared_pinned)
    require(f"Channel channel_gpus={gpu_count} channel_gpu_aware_mpi={gpu_aware} "
            f"channel_shared_pinned={shared_pinned}" in output,
            f"Unexpected GPU count or transport mode\n{output}")
    require(report["schema_version"] == 1 and report["backend"] == args.backend
            and report["mpi_ranks"] == ranks and report["nodes"] == len(hosts)
            and report["channel_gpus"] == gpu_count
            and math.isfinite(report["advance_seconds"]) and report["advance_seconds"] >= 0,
            f"Unexpected execution metadata for {ranks} ranks on {hosts}")
    return hosts


def audit(args, work):
    size = args.ranks
    ny = max(15, 2 * size + 1)
    if ny % size == 0:
        ny += 1

    def run(*settings, ranks=1, rows=ny, explicit_gpus=False, expected_error=None, env=None):
        command = [str(args.exe.resolve())]
        if ranks > 1:
            command = [args.mpi_exec, args.mpi_numproc_flag, str(ranks), *args.mpi_preflag,
                       *command, *args.mpi_postflag]
        if explicit_gpus:
            command.append(f"channel_gpus={ranks}")
        if expected_error is None and ranks > 1:
            command += [f"channel_gpu_aware_mpi={int(args.gpu_aware_mpi)}",
                        f"channel_shared_pinned={int(args.shared_pinned)}"]
        command += settings
        launch_env = os.environ.copy() if env is None else env
        launch_env["AMREX_THE_ARENA_INIT_SIZE"] = "134217728"
        result = subprocess.run(command, cwd=work, env=launch_env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, timeout=90, check=False)
        if expected_error:
            require(result.returncode != 0 and expected_error in result.stdout,
                    f"Expected {expected_error!r} from {command}\n{result.stdout}")
            return None
        require(result.returncode == 0, f"{command}\n{result.stdout}")
        report_file = next(setting.split("=", 1)[1] for setting in settings
                           if setting.startswith("report="))
        return verify_bindings(result.stdout, load(work / report_file), ranks, rows, args)

    dt = min(0.0005, 0.0005 * (32 / ny)**2)
    seed = ("nx=13", f"ny={ny}", "nz=11", f"dt={dt:.17g}",
            "steps=3", "spinup=4", "sample_interval=6")
    run(*seed, "report=seed.json", "checkpoint=seed.chk")
    hosts = run(*seed, "report=mpi-seed.json", "checkpoint=mpi-seed.chk", ranks=size,
                explicit_gpus=args.backend == "CUDA")
    compare_checkpoints(work / "seed.chk", work / "mpi-seed.chk", fresh=True)
    mpi_seed = load(work / "mpi-seed.json")
    mpi_header, _ = read_checkpoint(work / "mpi-seed.chk")
    require(mpi_seed["run_id"] == mpi_seed["final"]["run_id"] == str(mpi_header[RUN_ID_INDEX]),
            "Fresh MPI run used inconsistent run IDs")

    run("restart=seed.chk", "steps=29", "checkpoint_interval=9", "report=reference.json",
        "checkpoint=reference.chk", "samples=reference.jsonl")
    run("restart=seed.chk", "steps=29", "checkpoint_interval=9", "report=mpi.json",
        "checkpoint=mpi.chk", "samples=mpi.jsonl", ranks=size)
    run("restart=seed.chk", "steps=14", "report=half-mpi.json", "checkpoint=half-mpi.chk",
        "samples=to-single.jsonl", ranks=size)
    stems = ["mpi", "to-single", "to-mpi"]
    other = args.other_ranks
    if other is not None:
        p_to_q = f"restart-{size}-to-{other}"
        q_to_p = f"restart-{other}-to-{size}"
        # The two continuations need separate copies of the sample prefix.
        shutil.copyfile(work / "to-single.jsonl", work / f"{p_to_q}.jsonl")
        run("restart=half-mpi.chk", "steps=29", f"report={p_to_q}.json",
            f"checkpoint={p_to_q}.chk", f"samples={p_to_q}.jsonl", ranks=other)
        run("restart=seed.chk", "steps=14", "report=half-other.json", "checkpoint=half-other.chk",
            f"samples={q_to_p}.jsonl", ranks=other)
        compare_checkpoints(work / "half-mpi.chk", work / "half-other.chk")
        run("restart=half-other.chk", "steps=29", f"report={q_to_p}.json",
            f"checkpoint={q_to_p}.chk", f"samples={q_to_p}.jsonl", ranks=size)
        stems.extend((p_to_q, q_to_p))

    run("restart=half-mpi.chk", "steps=29", "report=to-single.json", "checkpoint=to-single.chk",
        "samples=to-single.jsonl")
    run("restart=seed.chk", "steps=14", "report=half-single.json", "checkpoint=half-single.chk",
        "samples=to-mpi.jsonl")
    run("restart=half-single.chk", "steps=29", "report=to-mpi.json", "checkpoint=to-mpi.chk",
        "samples=to-mpi.jsonl", ranks=size)

    reference = load(work / "reference.json")
    rows = sample_rows(work / "reference.jsonl")
    print(f"Floating-point comparisons use absolute and relative tolerances of {ABS_TOL:g} and {REL_TOL:g}")
    for stem in stems:
        compare_checkpoints(work / "reference.chk", work / f"{stem}.chk")
        report = load(work / f"{stem}.json")
        compare_values(reference["final"], report["final"], f"{stem}.final")
        samples = sample_rows(work / f"{stem}.jsonl")
        error = compare_values(rows, samples, f"{stem}.samples")
        momentum_audit(report, samples)
        print(f"{stem}: maximum absolute sample difference {error:.3g}")

    # ny >= 4, so the thinnest supported two-rank grid has two rows per rank.
    # At larger rank counts this case exercises one-row slabs.
    thin_ny = max(4, size)
    thin_dt = min(0.0001, 0.0001 * (32 / thin_ny)**2)
    thin = ("nx=7", f"ny={thin_ny}", "nz=5", f"dt={thin_dt:.17g}",
            "steps=5", "sample_interval=0")
    run(*thin, "report=thin-single.json", "checkpoint=thin-single.chk", rows=thin_ny)
    run(*thin, "report=thin-mpi.json", "checkpoint=thin-mpi.chk", rows=thin_ny, ranks=size)
    compare_checkpoints(work / "thin-single.chk", work / "thin-mpi.chk", fresh=True)

    run(f"channel_gpus={size}", "report=invalid.json",
        expected_error="channel_gpus must equal the number of MPI ranks")
    run("channel_gpus=1", "report=invalid.json", ranks=size,
        expected_error="channel_gpus must equal the number of MPI ranks")
    if args.backend == "CPU":
        run("report=invalid.json", ranks=size, explicit_gpus=True,
            expected_error="channel_gpus requires a CUDA build")
    for option in ("channel_gpu_aware_mpi", "channel_shared_pinned"):
        run(f"{option}=1", "report=invalid.json",
            expected_error=f"{option}=1 requires multiple CUDA MPI ranks")
        run(f"{option}=2", "report=invalid.json", ranks=size,
            expected_error=f"{option} must be 0 or 1")
    run("channel_shared_pinned=1", "channel_gpu_aware_mpi=1", "report=invalid.json",
        ranks=size,
        expected_error="channel_shared_pinned=1 and channel_gpu_aware_mpi=1 are mutually exclusive")
    if size > 4:
        run(f"ny={size - 1}", "report=invalid.json", ranks=size,
            expected_error="requires at least one wall-normal cell per MPI rank")
    if args.backend == "CUDA" and len(hosts) == 1:
        # Masking to one device creates a collision only within a host.
        # Preserve the first allocated device even when visibility uses UUIDs.
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        run(*seed, "report=invalid.json", ranks=size, explicit_gpus=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": visible},
            expected_error="requires distinct CUDA GPU UUIDs")
    run(*seed, "report=invalid.json", "samples=reference.jsonl", ranks=size,
        expected_error="Channel sample log already exists")
    require(not (work / "invalid.json").exists(), "Rejected invocations published a report")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path,
                        help="working directory visible to all MPI ranks")
    parser.add_argument("--ranks", required=True, type=int)
    parser.add_argument("--other-ranks", type=int,
                        help="smaller MPI rank count for bidirectional restart checks")
    parser.add_argument("--backend", required=True, type=str.upper, choices=("CPU", "CUDA"))
    parser.add_argument("--nodes", type=int, help="expected number of distinct MPI hosts for --ranks")
    parser.add_argument("--mpi-exec", default="mpiexec")
    parser.add_argument("--mpi-numproc-flag", default="-n")
    parser.add_argument("--mpi-preflag", action="append", default=[])
    parser.add_argument("--mpi-postflag", action="append", default=[])
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument("--gpu-aware-mpi", action="store_true")
    transport.add_argument("--shared-pinned", action="store_true")
    args = parser.parse_args()
    if args.ranks < 2:
        parser.error("--ranks must be at least 2")
    if args.other_ranks is not None and not 2 <= args.other_ranks < args.ranks:
        parser.error("--other-ranks must be at least 2 and less than --ranks")
    if args.nodes is not None and not 1 <= args.nodes <= args.ranks:
        parser.error("--nodes must be between 1 and --ranks")
    if args.backend == "CPU" and (args.gpu_aware_mpi or args.shared_pinned):
        parser.error("--gpu-aware-mpi and --shared-pinned require the CUDA backend")
    args.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.work) as name:
        audit(args, Path(name))


if __name__ == "__main__":
    main()
