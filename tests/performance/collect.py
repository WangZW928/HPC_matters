"""Collect raw AVWiS runs. Never time an instrumented or snapshot run as a solver step."""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
VORTEX = "cases/runtime/vortex"
CHANNEL = "cases/laminar_channel/inputs"
WARMUP = 3
SAMPLES = 10
REPEATS = 3


@dataclass(frozen=True)
class Case:
    name: str
    field: str
    n: int
    steps: int
    dt: float
    box: int = 16

    def arguments(self):
        wall = self.field == "poiseuille"
        shape = f"8 {self.n} 8" if wall else f"{self.n} {self.n} {self.n}"
        return ["--run", CHANNEL if wall else VORTEX, f"avwis.n_cell={shape}",
                f"avwis.max_grid_size={self.box}", f"avwis.run.initial={self.field}",
                f"avwis.run.dt={self.dt}", f"avwis.run.steps={self.steps}"]


def cases(suite):
    if suite == "accuracy":
        for n in (16, 32, 64):
            yield Case(f"rhs{n}", "shear", n, 1, .001)
            count = (n // 16)**2
            yield Case(f"vortex{n}", "vortex", n, count, .001 / count)
            yield Case(f"wall{n}", "poiseuille", n, 100, .0001, 8)
        for count in (8, 16, 32):
            yield Case(f"time{count}", "shear", 16, count, .032 / count, 8)
    elif suite in ("steps", "endpoints"):
        for field, n, box in (("vortex", 32, 16), ("vortex", 64, 16),
                              ("shear", 64, 16), ("vortex", 64, 32)):
            yield Case(f"{field}{n}-box{box}", field, n, WARMUP + SAMPLES, .001, box)
    else:
        raise ValueError(suite)


def jobs(suite, backends):
    # Rotate launch order across repetitions. All processes of one job finish
    # before the next job is launched.
    mpi_ranks = (2,) if suite == "accuracy" else (1, 2)
    targets = [(b, ranks) for b in backends for ranks in (mpi_ranks if b == "mpi" else (1,))]
    for repeat in range(REPEATS if suite == "steps" else 1):
        for case in cases(suite):
            for backend, ranks in targets[repeat % len(targets):] + targets[:repeat % len(targets)]:
                yield f"{case.name}-{backend}{ranks}-{repeat}", case, backend, ranks


def digest(path):
    # Analysis nodes may provide h5py only for Python versions before 3.11.
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def describe(*cmd):
    return subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.STDOUT).strip()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def build_record(app):
    # Keep the compiler and dependency settings alongside the binary identity.
    build = app.parent
    files = ("CMakeCache.txt", "CMakeFiles/avwis_solver.dir/flags.make",
             "CMakeFiles/avwis.dir/link.txt")
    return {"app": str(app), "sha256": digest(app),
            "build": {f: (build / f).read_text() for f in files if (build / f).is_file()}}


def collect(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    apps = {key: getattr(args, key).resolve() for key in ("serial", "mpi", "cuda")
            if getattr(args, key)}
    env = dict(os.environ, OMP_NUM_THREADS="1")
    if env.get("AMREX_DEFAULT_INIT"):
        raise ValueError("Remove AMREX_DEFAULT_INIT for the fixed workload")
    info = {"suite": args.suite, "revision": describe("git", "rev-parse", "HEAD"),
            "solver_changes": describe("git", "status", "--porcelain", "--",
                                       "src", "applications", "cmake", "CMakeLists.txt", "cases"),
            "host": platform.platform(), "cpu": describe("lscpu"),
            "affinity": sorted(os.sched_getaffinity(0)), "omp_threads": 1,
            "inputs": {f: digest(ROOT / f) for f in (VORTEX, CHANNEL)},
            "collector": digest(Path(__file__)),
            "builds": {key: build_record(app) for key, app in apps.items()}}
    if "mpi" in apps:
        info["mpi"] = describe("mpiexec", "--version")
    if "cuda" in apps:
        info["devices"] = env.get("CUDA_VISIBLE_DEVICES")
        info["gpu"] = describe("nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                               "--format=csv")
    save(out / "environment.json", info)
    for name in info["inputs"]:
        shutil.copyfile(ROOT / name, out / Path(name).name)
    for label, case, backend, ranks in jobs(args.suite, apps):
        folder = out / label
        folder.mkdir()
        launcher = []
        if backend == "mpi":
            launcher = ["mpiexec", "-n", str(ranks), "--bind-to", "core", "--map-by", "core",
                        "--report-bindings", "--mca", "pml", "ob1", "--mca", "btl", "self,vader"]
        elif args.cpus:
            launcher = ["taskset", "-c", args.cpus]
        cmd = [*launcher, str(apps[backend]), *case.arguments()]
        if args.suite != "steps":
            cmd.append(f"avwis.run.snapshot={folder}/fields")
        record = {"command": cmd, "start": datetime.now(timezone.utc).isoformat(),
                  "load": os.getloadavg()}
        print(label, flush=True)
        with (folder / "raw.log").open("w") as log:
            start = time.perf_counter()
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                    timeout=300, cwd=ROOT)
            record["wall_seconds"] = time.perf_counter() - start
        record["exit"] = result.returncode
        record["sha256"] = {p.name: digest(p) for p in folder.iterdir()}
        save(folder / "run.json", record)
        result.check_returncode()
    if any(digest(ROOT / f) != sha for f, sha in info["inputs"].items()):
        raise ValueError("inputs changed during collection")
    if any(digest(app) != info["builds"][b]["sha256"] for b, app in apps.items()):
        raise ValueError("executable changed during collection")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("suite", choices=("accuracy", "endpoints", "steps"))
    cli.add_argument("output", type=Path, help="new archive directory")
    for key in ("serial", "mpi", "cuda"):
        cli.add_argument("--" + key, type=Path, help="path to the Release avwis executable")
    cli.add_argument("--cpus", help="Linux taskset CPU list for serial and CUDA")
    args = cli.parse_args()
    if not (args.serial or args.mpi or args.cuda):
        cli.error("specify at least one executable")
    collect(args)
