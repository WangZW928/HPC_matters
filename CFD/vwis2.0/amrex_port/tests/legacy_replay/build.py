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

from native_stage_patches import TIME_PATCHES, TRACE_PATCHES, TIME_COEFFICIENT


UNITS = (
    "functions.c", "ibm_functions.c", "Timer.C", "CurvGrid.C", "UData.C",
    "LESModel.C", "WallFunctions.C", "WallModel.C", "BcsUtility.C",
    "PoissonSolver.C", "RHSSolver.C", "Integrator.C", "ImmersedBoundary.C",
    "FSI.C", "PointProbe.C", "PlaneExtraction.C", "FlowSolver.C", "StructSolver.C", "main.C",
)

PATCHES = {
    "PointProbe.C": (
        ("    d_npoints = 0;\n", "    d_npoints = 0;\n    d_savecoor = nullptr;\n    d_saveindx = nullptr;\n"),
    ),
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


def patch_source(name, source, projection_fix=False, trace=False, time_scheme=None):
    patches = PATCHES.get(name, ())
    if trace:
        patches += TRACE_PATCHES.get(name, ())
    if time_scheme:
        patches += TIME_PATCHES.get(name, ())
    setter = ("    d_data->setReplayTimeCoeff(ti == d_data->get_tistart() ? 1.0 : 1.5);\n"
              if time_scheme == "vwis_bdf2" else "")
    for before, after in patches:
        if source.count(before) != 1:
            raise RuntimeError(f"compatibility patch context changed in {name}")
        source = source.replace(before, after.replace("@SET_COEFFICIENT@", setter))
    if projection_fix:
        pre, marker, post = source.partition("void PoissonSolver::Projection()")
        old_lookup = "Vec JAj = d_grid->getlKAj();"
        if not marker or post.count(old_lookup) != 1:
            raise RuntimeError("original projection Jacobian lookup changed")
        source = pre + marker + post.replace(old_lookup, "Vec JAj = d_grid->getlJAj();")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--channel-projection-jacobian-fix", action="store_true",
                        help="build a diagnostic native executable with the J-face projection Jacobian corrected")
    parser.add_argument("--channel-stage-trace", action="store_true",
                        help="build a separate executable that writes intermediate channel stages")
    parser.add_argument("--ibm-interpolation-trace", action="store_true",
                        help="also capture serial static IBM stencils and initialization fields")
    parser.add_argument("--channel-time-scheme", choices=("vwis_cn", "vwis_bdf2"),
                        help="identify and trace the fixed CN path or a CN-started BDF2 diagnostic")
    args = parser.parse_args()
    if args.channel_time_scheme and not (args.channel_stage_trace and args.channel_projection_jacobian_fix):
        parser.error("--channel-time-scheme requires the channel stage trace and J-face correction")
    if args.ibm_interpolation_trace:
        if not args.channel_stage_trace or args.channel_time_scheme:
            parser.error("--ibm-interpolation-trace requires --channel-stage-trace without --channel-time-scheme")
        from ibm_interp_patches import IBM_TRACE
        for name, changes in IBM_TRACE.items():
            TRACE_PATCHES[name] = TRACE_PATCHES.get(name, ()) + changes
    build = args.build.resolve()
    build.mkdir(parents=True, exist_ok=args.channel_time_scheme is None)
    fixture = Path(__file__).resolve().parent
    legacy = fixture.parents[2] / "vwis2.0"
    compiler = shlex.split(os.environ.get("MPICXX", "mpicxx"))
    compile_flags = command_line("pkg-config", "--cflags", "PETSc")
    dependencies = command_line("pkg-config", "--libs", "PETSc")
    originals = {}
    changes = []
    commands = []
    time_scheme = args.channel_time_scheme
    time_header = build / "UData.h"
    time_metadata = None
    if time_scheme:
        header_data = (legacy / time_header.name).read_bytes()
        time_metadata = {
            "time_scheme": time_scheme,
            "time_coefficient_source": "diagnostic_switch" if time_scheme == "vwis_bdf2" else "original",
            "nonlinear_solver": "petsc_snes_newtontr_mffd_ew3_gmres",
            "source_header_sha256": hashlib.sha256(header_data).hexdigest(),
            "trace_header_sha256": hashlib.sha256((fixture / "native_stage.H").read_bytes()).hexdigest(),
        }
        if time_scheme == "vwis_bdf2":
            old = header_data.decode("utf-8")
            before, after = TIME_COEFFICIENT
            if old.count(before) != 1:
                raise RuntimeError("original time coefficient lookup changed")
            new = old.replace(before, after)
            time_header.write_text(new)
            time_metadata["diagnostic_header_sha256"] = hashlib.sha256(time_header.read_bytes()).hexdigest()
            changes += list(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                "original/UData.h", "bdf2-diagnostic/UData.h"))
    for name in UNITS:
        source = legacy / name
        data = source.read_bytes()
        originals[name] = hashlib.sha256(data).hexdigest()
        projection_fix = args.channel_projection_jacobian_fix and name == "PoissonSolver.C"
        old = data.decode("utf-8")
        new = patch_source(name, old, projection_fix, args.channel_stage_trace, time_scheme)
        if new != old:
            changes += list(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                f"original/{name}", f"compat/{name}"))
            source = build / name
            source.write_text(new)
        command = compiler + compile_flags + [
            "-std=c++17", "-O0", "-g", "-Wno-return-type", "-Wno-deprecated-declarations",
            "-x", "c++", "-include", str(fixture / "ReplayCompat.H"), "-I", str(legacy)]
        # Force the staged definition before a source file can include the
        # original header through its own directory. Every TU sees one layout.
        if time_scheme == "vwis_bdf2":
            command += ["-include", str(time_header)]
        if args.channel_stage_trace and name in TRACE_PATCHES:
            command += ["-include", str(fixture / "native_stage.H")]
        command += ["-c", str(source), "-o", str(build / f"{name}.o")]
        commands.append((command, build / f"{name}.log"))
    (build / "compat.patch").write_text("".join(changes))
    (build / "original_sha256.json").write_text(json.dumps(originals, indent=2) + "\n")
    with ThreadPoolExecutor(args.jobs) as pool:
        for result in pool.map(lambda item: logged(*item), commands):
            pass
    executable = "vwis_channel_stage_trace" if args.channel_stage_trace else "vwis_original"
    if args.ibm_interpolation_trace:
        executable = "vwis_ibm_interpolation_trace"
    if time_scheme == "vwis_cn":
        executable = "vwis_cn_stage_trace"
    elif time_scheme == "vwis_bdf2":
        executable = "vwis_bdf2_diagnostic_stage_trace"
    logged(compiler + [str(build / f"{name}.o") for name in UNITS] + dependencies
           + ["-lHYPRE", "-lhdf5_openmpi", "-o", str(build / executable)], build / "link.log")
    if time_metadata:
        time_metadata["executable_sha256"] = hashlib.sha256((build / executable).read_bytes()).hexdigest()
        (build / "native_time.json").write_text(json.dumps(time_metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
