"""Optional Linux counters. Use only trusted local CMake Unix Makefiles builds."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess

from analyze import records, validate_log
from collect import Case, ROOT, digest, save
from reference import check


def instrument(build, target, backend):
    source = Path(__file__).with_name("Traffic.cpp").resolve()
    obj = target.with_suffix(".o")
    cmd = shlex.split((build / "CMakeFiles/avwis.dir/link.txt").read_text())
    check(cmd.count("-o") == 1 and cmd[cmd.index("-o")+1] == "avwis", "unknown CMake link format")
    cmd[cmd.index("-o")+1] = str(target)
    cmd.insert(1, str(obj))
    if backend == "mpi":
        compiler = ["mpicxx", "-DOMPI_SKIP_MPICXX=1"]
    else:
        cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
        compiler = ["g++", "-DAVWIS_COUNT_CUDA", "-I" + str(cuda / "include")]
        for name in ("cudaLaunchKernel", "cudaStreamSynchronize", "cudaMemcpyAsync"):
            cmd.append("-Wl,--wrap=" + name)
    compile_cmd = [*compiler, "-std=c++17", "-O2", "-c", str(source), "-o", str(obj)]
    subprocess.run(compile_cmd, check=True)
    subprocess.run(cmd, cwd=build, check=True)
    return {"compile": compile_cmd, "link": cmd, "directory": str(build.resolve()),
            "original": digest(build / "avwis"), "instrumented": digest(target)}


def sample(target, backend, field, box):
    prefix = ["mpiexec", "-n", "2", "--bind-to", "core", "--map-by", "core",
              "--mca", "pml", "ob1", "--mca", "btl", "self,vader"] if backend == "mpi" else []
    ranks = 2 if prefix else 1
    totals = []
    for steps in (4, 5, 6):
        case = Case(f"{field}{box}", field, 64, steps, .001, box)
        log = target.with_name(f"{target.name}-{case.name}-{steps}.log")
        with log.open("w") as stream:
            subprocess.run([*prefix, str(target), *case.arguments()], stdout=stream,
                           stderr=subprocess.STDOUT, cwd=ROOT, timeout=300, check=True)
        text = log.read_text()
        validate_log(text, case, backend, ranks)
        data = list(records(text, "traffic "))
        check(sorted(int(r["rank"]) for r in data) == list(range(ranks)), log)
        totals.append({r["rank"]: {k: int(v) for k, v in r.items() if k != "rank"} for r in data})
    return increments(totals, backend)


def increments(totals, backend):
    result = {}
    keys = ("launch", "stream_sync", "h2d") if backend == "cuda" else ("allreduce", "isend")
    for rank, row in totals[0].items():
        # The shear fixture can reuse all resident state after initialization.
        check(all(t[rank][k] > 0 for t in totals for k in keys), "counters inactive")
        samples = [{k: b[rank][k] - a[rank][k] for k in row}
                   for a, b in zip(totals, totals[1:])]
        for delta in samples:
            check(all(v >= 0 for v in delta.values()), "counter decreased across runs")
            check(delta[keys[0]] > 0, "missing per-step activity")
        varying = [k for k in row if samples[0][k] != samples[1][k]]
        result[rank] = {"increments": samples, "varying": varying}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--mpi", type=Path, help="Open MPI build directory")
    cli.add_argument("--cuda", type=Path, help="single-GPU build directory")
    args = cli.parse_args()
    if not args.mpi and not args.cuda:
        cli.error("choose a build directory")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for name, directory in (("mpi", args.mpi), ("cuda", args.cuda)):
        if directory:
            app = out / name
            save(out / f"{name}-build.json", instrument(directory, app, name))
            for field, box in (("vortex", 16), ("vortex", 32), ("shear", 16)):
                counts = sample(app, name, field, box)
                print(name, field, box, counts, flush=True)
                save(out / f"{name}-{field}{box}.json", counts)
