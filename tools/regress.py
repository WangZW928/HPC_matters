"""Build both CPU variants and optional CUDA, then judge this run's CTest data."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

if __package__:
    from . import gate
else:
    import gate

ROOT = Path(__file__).resolve().parents[1]


def results(xml, backend, hdf5=False, *, cuda_mpi=False):
    gate.require(backend in ("serial", "mpi", "cuda"), "unknown regression backend")
    cases = {}
    for case in ET.parse(xml).iter("testcase"):
        name = case.get("name")
        gate.require(name and name not in cases, f"missing or duplicate testcase {name}")
        gate.require(case.get("status") == "run" and not any(case.find(tag) is not None
                     for tag in ("skipped", "failure", "error")), f"{name}: did not pass")
        cases[name] = case.findtext("system-out") or ""
    required = {"startup_cli", "channel", "projection", "anisotropy", "mapped_pressure",
                "mapped_momentum", "mapped_nodes", *gate.LIVE}
    if hdf5:
        required.update(("runtime", "science", "stability", "warped_channel",
                         "imex", "imex_channel", "node_restart", "channel180"))
        if backend == "mpi":
            required.update(("runtime_mpi", "node_restart_mpi", "imex_node_restart_mpi"))
    if backend == "cuda" and (cuda_mpi or any(name.endswith("_mpi") for name in cases)):
        required.add("anisotropy_mpi")
    if backend == "mpi":
        required.update(name+"_mpi" for name in gate.LIVE)
        required.update(("startup_mismatch", "channel_mpi", "projection_mpi", "anisotropy_mpi",
                         "mapped_pressure_mpi", "mapped_momentum_mpi", "mapped_nodes_mpi", "boundary_four"))
    gate.require(required <= cases.keys(), f"missing CTest cases: {required-cases.keys()}")
    if backend == "mpi":
        gate.require("AVWiS check app=test_projection backend=mpi ranks=2 "
                     in cases["projection_mpi"], "projection_mpi: expected two MPI ranks")
    if backend == "cuda":
        if "anisotropy_mpi" in cases:
            gate.require("AVWiS check app=test_anisotropy backend=cuda ranks=2 precision=fp64"
                         in cases["anisotropy_mpi"], "anisotropy_mpi: expected two CUDA ranks")
        gate.require("AVWiS check app=test_projection backend=cuda ranks=1 precision=fp64"
                     in cases["projection"], "projection: expected single-rank CUDA")
    runs = {}
    for suite in gate.LIVE:
        case = suite + ("_mpi" if backend == "mpi" else "")
        prefix = "AVWiS metrics "
        lines = [s[len(prefix):] for s in cases[case].splitlines() if s.startswith(prefix)]
        gate.require(len(lines) == 1, f"{case}: require exactly one measurement")
        data = json.loads(lines[0], object_pairs_hook=gate.unique_keys)
        _, checks = gate.contract(ROOT, suite)
        if backend == "cuda":
            # Integration probes label the actual rank count on CUDA.
            gate.require(isinstance(data, dict) and data and
                         all(k.startswith("cuda_1_") for k in data), f"{case}: expected cuda_1")
            data = {"cuda_" + k.removeprefix("cuda_1_"): v for k, v in data.items()}
        gate.require(isinstance(data, dict) and data and
                     all(k.startswith(backend+"_") and gate.number(v)
                         and (v >= 0 or checks.get(k, {}).get("signed"))
                         for k, v in data.items()), f"{case}: wrong backend or invalid result")
        runs[suite] = data
    return runs


def build_and_run(directory, prefix, backend, jobs, hdf5):
    directory.mkdir(parents=True, exist_ok=True)
    xml = directory / "results.xml"
    xml.unlink(missing_ok=True)
    config = ["cmake", "-S", str(ROOT), "-B", str(directory), "-DBUILD_TESTING=ON", "-DAVWIS_RUN=ON",
              "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_FLAGS=-Werror",
              "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
              "-DCMAKE_CXX_EXTENSIONS=OFF", f"-DAMReX_DIR={prefix}/lib/cmake/AMReX",
              "-DAVWIS_HDF5=" + ("ON" if hdf5 else "OFF")]
    if hdf5:
        config.append(f"-DPython3_EXECUTABLE={sys.executable}")
    with (directory / "regression.log").open("w", encoding="utf-8") as log:
        for command in (config, ["cmake", "--build", str(directory), "-j", jobs],
                        ["ctest", "--test-dir", str(directory), "-j", "1" if backend == "cuda" else jobs,
                         "-V", "--no-tests=error",
                         "--test-output-size-passed", "1048576", "--output-junit", str(xml)]):
            print(" ".join(command), flush=True)
            test = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if test.returncode:
                print((directory/"regression.log").read_text()[-4000:], file=sys.stderr)
                test.check_returncode()
    mpi = (directory / "avwis-test-mpi").read_text()
    gate.require(mpi in ("0", "1"), "missing MPI build mode")
    return results(xml, backend, hdf5, cuda_mpi=backend == "cuda" and mpi == "1")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for backend in ("serial", "mpi"):
        cli.add_argument("--"+backend, type=Path, required=True, help="AMReX installation prefix")
    cli.add_argument("--cuda", type=Path, help="also run a CUDA AMReX installation on one GPU")
    cli.add_argument("--output", type=Path, default=ROOT/"build/regression")
    cli.add_argument("--hdf5", action="store_true", help="include snapshot and restart checks")
    cli.add_argument("-j", default="4")
    args = cli.parse_args()
    out = args.output.resolve()
    report = out/"measurements.json"
    report.unlink(missing_ok=True)
    runs = {name: {} for name in gate.LIVE}
    observations = {}
    for backend in ("serial", "mpi", "cuda"):
        if backend == "cuda" and not args.cuda:
            continue
        data = build_and_run(out/backend, getattr(args, backend).resolve(), backend, args.j,
                             args.hdf5)
        for name, values in data.items():
            if backend == "cuda":
                _, checks = gate.contract(ROOT, name)
                if not any(k.startswith("cuda_") for k in gate.daily_checks(checks)):
                    observations[name] = values
                    continue
            runs[name].update(values)
    for name, values in runs.items():
        plan, checks = gate.contract(ROOT, name)
        gate.require(plan["stage"] in ("candidate", "supported"), f"unregistered suite {name}")
        gate.require(values.keys() == gate.daily_checks(checks).keys(), f"{name}: incorrect set of metrics")
        for key, value in values.items():
            check = checks[key]
            gate.require(gate.OPS[check["op"]](value, check["limit"]), f"{key} failed: {value}")
    gate.require(gate.audit(ROOT, runs=runs), "regression failed")
    record = dict(revision=gate.git(ROOT, "rev-parse", "HEAD").decode().strip(), hdf5=args.hdf5,
                  dirty=bool(gate.git(ROOT, "status", "--porcelain")), values=runs,
                  fingerprints={n: gate.fingerprint(ROOT, n, *gate.contract(ROOT,n)) for n in runs})
    if observations:
        record["unscored_cuda"] = observations
    report.write_text(json.dumps(record, sort_keys=True, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ET.ParseError, subprocess.CalledProcessError) as error:
        sys.exit(f"regression: {error}")
