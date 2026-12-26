"""Replay the original VWiS rotating-node and moment equations without PETSc."""

import argparse
import csv
import difflib
import json
import math
from pathlib import Path
import re
import shlex
import subprocess

from structure_replay import digest, source_method


def extract(native, port, work):
    implementation = (native/"FSI.C").read_text()
    types = (native/"ibm_functions.h").read_text()
    wall = (port/"AVWiSIBWall.H").read_text()
    pieces = []
    for tag in ("FSInfo", "IBMNodes"):
        tail = "} "+tag+";"
        end = types.index(tail)+len(tail)
        start = types.rindex("typedef struct {", 0, end)
        pieces.append(types[start:end])
    (work/"rotation_types.inc").write_text("\n".join(pieces)+"\n")
    first = wall.index("struct WallField {")
    last = wall.index("\n};", first)+3
    field = wall[first:last]
    (work/"wall_trace.inc").write_text(field+"\n")
    hashes = {"WallField": digest(field.encode())}
    patches, methods = [], []
    for name in ("CalculateRotation", "CalculateFSIRotation", "ElementMoveFSIRotation",
                 "RotateXYZ", "CopyLastStep"):
        original = source_method(implementation, "FSI::"+name)
        hashes[name] = digest(original.encode())
        after = original
        if name == "CalculateFSIRotation":
            declaration = "PetscReal S_ang_n[6],S_ang_r[6]"
            if original.count(declaration) != 1:
                raise RuntimeError("angular scratch declaration changed")
            after = original.replace(declaration, "PetscReal S_ang_n[6]={},S_ang_r[6]")
        if name == "CopyLastStep":
            after = original[:-2]+"    return 0;\n}\n"
        patches.extend(difflib.unified_diff(original.splitlines(True), after.splitlines(True),
                                             "native/"+name, "isolated/"+name))
        methods.append(after)
    (work/"rotation_methods.inc").write_text("\n".join(methods))
    (work/"adaptations.patch").write_text("".join(patches))
    main = re.sub(r"//[^\n]*|/\*.*?\*/", "", (native/"main.C").read_text(), flags=re.S)
    return {"method_sha256": hashes,
            "main_copy_last_step": re.findall(r"(\w+)->CopyLastStep\s*\(\s*\)", main)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="source root containing vwis2.0")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    work, native = args.work.resolve(), args.source.resolve()/"vwis2.0"
    work.mkdir(parents=True)
    script = Path(__file__).resolve()
    harness = script.with_name("RotationReplay.cpp")
    port = script.parents[2]/"src/ibm"
    report = extract(native, port, work)
    files = [script, harness, script.with_name("structure_replay.py"),
             native/"FSI.C", native/"main.C", native/"ibm_functions.h"]
    files += [port/("AVWiSIB"+name+".H") for name in ("Surface", "Rotor", "Shaft", "Structure", "Wall")]
    report["sha256"] = {p.name: digest(p.read_bytes()) for p in files}
    cmd = shlex.split(args.cxx)+["-std=c++17", "-O0", "-fno-fast-math", "-ffp-contract=off",
                                "-I"+str(work), "-I"+str(port), str(harness), "-o", "rotation"]
    with (work/"build.log").open("w") as log:
        subprocess.run(cmd, cwd=work, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=120)
    subprocess.run([str(work/"rotation")], cwd=work, check=True, timeout=30)
    with (work/"rotation.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 30 or any(not math.isfinite(float(value))
                              for row in rows for key, value in row.items() if key != "mode"):
        raise RuntimeError("incomplete or nonfinite rotation audit")
    # The first native line uses Mx_applied in the z column. The isolated
    # structure checks exercise Mz_applied independently of this output.
    first = (work/"ang_rfsi.dat").read_text().splitlines()[0].split()
    if len(first) != 11 or [float(x) for x in first[-3:]] != [.9, -1.2, 1.1]:
        raise RuntimeError("changed native moment output or fixture")
    report["first_reported_moment"] = [float(x) for x in first[-3:]]
    report["first_equation_moment"] = [.9, -1.2, 1.6]
    report["rows"] = len(rows)
    report["by_mode"] = {}
    for name in sorted({r["mode"] for r in rows}):
        selected = [r for r in rows if r["mode"] == name]
        if {(int(r["axis"]), int(r["ti"])) for r in selected} != {
                (axis, ti) for axis in range(3) for ti in (3, 4)}:
            raise RuntimeError("missing axis or time")
        report["by_mode"][name] = {
            k: max(abs(float(r[k])) for r in selected) for k in (
                "angle_error", "fixed_rate_pose_error", "normal_error", "center_error",
                "sinc_error", "old_sinc_error", "state_to_node_gap", "velocity_gap",
                "opposite_moment_omega_gap")}
    report["scope"] = ("Single triangle, no fluid solve. Calls to the search routine are counted. "
                       "Angular relaxation is off. Explicit history shifts occur only for one body. "
                       "Raw equation comparisons use identical numerical moments, before sign conversion.")
    report["status"] = "MATCHED_NATIVE_ROTATION_METHODS"
    (work/"rotation.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
    print(report["status"], len(rows), report["by_mode"])


if __name__ == "__main__":
    main()
