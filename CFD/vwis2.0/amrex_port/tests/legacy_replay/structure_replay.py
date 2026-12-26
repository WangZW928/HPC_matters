#!/usr/bin/env python3
"""Replay original VWiS structure methods under known loads in an isolated C++ harness.

Pass --source pointing to the directory containing vwis2.0/ and amrex_port/.
Both sources are read-only. No PETSc, MPI, mesh or fluid advance is linked.
"""
import argparse
import csv
import difflib
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import subprocess


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_method(text, name):
    match = re.search(r"^Petsc(?:ErrorCode|Bool) " + re.escape(name) + r"\(", text, re.M)
    if not match or text.count(name + "(") != 1:
        raise RuntimeError(f"ambiguous or missing native method {name}")
    end = text.index("\n}", match.start()) + 2
    return text[match.start():end] + "\n"


def extract(native, work):
    files = {name: (native/name).read_text() for name in
             ("FSI.C", "StructSolver.C", "ibm_functions.h", "main.C")}
    types = files["ibm_functions.h"]
    end = types.index("} FSInfo;") + len("} FSInfo;")
    start = types.rindex("typedef struct {", 0, end)
    (work/"legacy_fsinfo.inc").write_text(types[start:end] + "\n")

    records, patch, fragments = {}, [], []
    for name in ("FSI::CopyToOld", "FSI::CopyLastStep", "FSI::CalculateFSIPosition",
                 "FSI::CalculateFSIRotation", "StructSolver::CheckConvergence"):
        unit = name.split("::")[0] + ".C"
        before = source_method(files[unit], name)
        after = before
        if name == "FSI::CopyLastStep":
            # The original non-void function falls off the end.
            after = before[:-2] + "    return 0;\n}\n"
        if name == "FSI::CalculateFSIRotation":
            # The selected axis is overwritten by VWiS. Inactive entries are
            # subsequently read and stored too. Define those initially as zero.
            old = "PetscReal S_ang_n[6],S_ang_r[6]"
            if before.count(old) != 1:
                raise RuntimeError("native angular scratch declaration changed")
            after = before.replace(old, "PetscReal S_ang_n[6]={},S_ang_r[6]")
        patch.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                          f"original/{name}", f"isolated/{name}"))
        records[name] = {"file": unit, "start_line": files[unit][:files[unit].index(before)].count("\n")+1,
                         "original_sha256": digest(before.encode())}
        fragments.append(after)
    (work/"legacy_methods.inc").write_text("\n".join(fragments))
    (work/"adaptations.patch").write_text("".join(patch))
    active = re.sub(r"//[^\n]*|/\*.*?\*/", "", files["main.C"], flags=re.S)
    calls = re.findall(r"(\w+)->CopyLastStep\s*\(\s*\)", active)
    return {"methods": records, "main_copy_last_step_receivers": calls,
            "file_sha256": {key: digest((native/key).read_bytes()) for key in files}}


def read_table(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in row.keys() - {"mode"}:
            if not math.isfinite(float(row[key])):
                raise RuntimeError(f"{path} contains a nonfinite value")
    return rows


def summarize(work, report):
    trajectories = read_table(work/"trajectory.csv")
    truth = read_table(work/"threshold.csv")
    if len(truth) != 45 or len(trajectories) != 30:
        raise RuntimeError("incomplete native structure replay")
    report["trajectory"] = {}
    for name in sorted({row["mode"] for row in trajectories}):
        rows = [row for row in trajectories if row["mode"] == name]
        report["trajectory"][name] = {
            "max_abs_difference_after_explicit_copy": max(float(r["committed_error"]) for r in rows),
            "max_abs_difference_without_copy": max(float(r["uncopied_error"]) for r in rows),
            "steps": len(rows),
        }
    report["angular_relaxation"] = read_table(work/"relaxation.csv")
    report["threshold_tests"] = len(truth)
    report["threshold_disagreements"] = sum(row["native"] != row["port"] for row in truth)
    report["native_tolerance_changes"] = sum(row["before"] != row["after"] for row in truth)
    report["native_at_si_2"] = [row for row in truth if row["si"] == "2"]
    report["scope"] = ("Single-body prescribed loads. Explicit CopyLastStep advances physical history. "
                       "The uncopied branch models the original driver's omission. Raw angular replay "
                       "uses FSI's d_sisteps=0 default. A separate table records optional old relaxation. "
                       "Native convergence flags and tolerance overwrites are observations only.")
    (work/"audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: report[k] for k in ("trajectory", "main_copy_last_step_receivers",
                      "threshold_tests", "threshold_disagreements", "native_tolerance_changes")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    root, work = args.source.resolve(), args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    report = extract(root/"vwis2.0", work)
    harness = Path(__file__).with_name("StructureReplay.cpp").resolve()
    ibm = root/"amrex_port/src/ibm"
    for p in (harness, Path(__file__), ibm/"AVWiSIBStructure.H", ibm/"AVWiSIBSurface.H"):
        report["file_sha256"][p.name] = digest(p.read_bytes())
    command = shlex.split(args.cxx) + ["-std=c++17", "-O0", "-fno-fast-math", "-ffp-contract=off",
               "-I", str(work), "-I", str(ibm), str(harness), "-o", str(work/"structure_replay")]
    (work/"build.json").write_text(json.dumps(command, indent=2) + "\n")
    for path, cmd in (("build.log", command), ("run.log", ["./structure_replay"])):
        with (work/path).open("w") as log:
            status = subprocess.run(cmd, cwd=work, stdout=log, stderr=subprocess.STDOUT, timeout=90)
        if status.returncode:
            raise RuntimeError(f"structure replay failed, see {work/path}")
    summarize(work, report)


if __name__ == "__main__":
    main()
