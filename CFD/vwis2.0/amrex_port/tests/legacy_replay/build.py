#!/usr/bin/env python3
"""Build the original VWiS program with isolated PETSc compatibility edits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import difflib
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

from native_stage_patches import TRACE_PATCHES


UNITS = (
    "functions.c", "ibm_functions.c", "Timer.C", "CurvGrid.C", "UData.C",
    "LESModel.C", "WallFunctions.C", "WallModel.C", "BcsUtility.C",
    "PoissonSolver.C", "RHSSolver.C", "Integrator.C", "ImmersedBoundary.C",
    "FSI.C", "PointProbe.C", "PlaneExtraction.C", "FlowSolver.C", "StructSolver.C", "main.C",
)

PATCHES = {
    "WallFunctions.C": (
        ("    d_object_name(object_name)\n",
         "    d_object_name(object_name), d_integration_buffer(nullptr), d_integration_buffer_rough(nullptr)\n"),
    ),
    "LESModel.C": (
        ("    d_les = 2;\n", "    d_les = 2;\n    d_lCs = nullptr;\n    d_lNu_t = nullptr;\n"),
    ),
    "UData.C": (
        ("        PetscViewerBinarySetMPIIO(viewer);\n        PetscViewerSetType(viewer, PETSCVIEWERBINARY);",
         "        PetscViewerSetType(viewer, PETSCVIEWERBINARY);\n        PetscViewerBinarySetMPIIO(viewer);"),
    ),
}


def command_line(*args):
    return shlex.split(subprocess.check_output(args, text=True))


def logged(command, path):
    path.with_suffix(".command.json").write_text(json.dumps(command, indent=2) + "\n")
    with path.open("w") as stream:
        status = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if status.returncode:
        raise RuntimeError(f"{command[0]} failed; see {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--channel-projection-jacobian-fix", action="store_true",
                        help="build a diagnostic native executable with the J-face projection Jacobian corrected")
    parser.add_argument("--channel-stage-trace", action="store_true",
                        help="build a separate executable that writes intermediate channel stages")
    args = parser.parse_args()
    build = args.build.resolve()
    build.mkdir(parents=True, exist_ok=True)
    fixture = Path(__file__).resolve().parent
    legacy = fixture.parents[2] / "vwis2.0"
    compiler = shlex.split(os.environ.get("MPICXX", "mpicxx"))
    compile_flags = command_line("pkg-config", "--cflags", "PETSc")
    dependencies = command_line("pkg-config", "--libs", "PETSc")
    originals = {}
    changes = []
    commands = []
    for name in UNITS:
        source = legacy / name
        data = source.read_bytes()
        originals[name] = hashlib.sha256(data).hexdigest()
        projection_fix = args.channel_projection_jacobian_fix and name == "PoissonSolver.C"
        trace_patches = TRACE_PATCHES.get(name, ()) if args.channel_stage_trace else ()
        if name in PATCHES or projection_fix or trace_patches:
            old = data.decode("utf-8")
            new = old
            for before, after in (*PATCHES.get(name, ()), *trace_patches):
                if new.count(before) != 1:
                    raise RuntimeError(f"compatibility patch context changed in {name}")
                new = new.replace(before, after)
            if projection_fix:
                pre, marker, post = new.partition("void PoissonSolver::Projection()")
                old_lookup = "Vec JAj = d_grid->getlKAj();"
                if not marker or post.count(old_lookup) != 1:
                    raise RuntimeError("original projection Jacobian lookup changed")
                new = pre + marker + post.replace(old_lookup, "Vec JAj = d_grid->getlJAj();")
            changes += list(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                f"original/{name}", f"compat/{name}"))
            source = build / name
            source.write_text(new)
        command = compiler + compile_flags + [
            "-std=c++17", "-O0", "-g", "-Wno-return-type", "-Wno-deprecated-declarations",
            "-x", "c++", "-include", str(fixture / "ReplayCompat.H"), "-I", str(legacy)]
        if trace_patches:
            command += ["-include", str(fixture / "native_stage.H")]
        command += ["-c", str(source), "-o", str(build / f"{name}.o")]
        commands.append((command, build / f"{name}.log"))
    (build / "compat.patch").write_text("".join(changes))
    (build / "original_sha256.json").write_text(json.dumps(originals, indent=2) + "\n")
    with ThreadPoolExecutor(args.jobs) as pool:
        for result in pool.map(lambda item: logged(*item), commands):
            pass
    executable = "vwis_channel_stage_trace" if args.channel_stage_trace else "vwis_original"
    logged(compiler + [str(build / f"{name}.o") for name in UNITS] + dependencies
           + ["-lHYPRE", "-lhdf5_openmpi", "-o", str(build / executable)], build / "link.log")


if __name__ == "__main__":
    main()
