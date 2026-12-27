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


def audit_shaft_history(path, work, index):
    source, separator, _ = path.name.partition("-")
    source_column = {"surface": "torque_x", "reaction": "rotor_reaction_torque"}.get(source)
    if not separator or source_column is None:
        raise ValueError(f"{path}: expected a surface- or reaction- history")

    raw = path.read_bytes()
    columns = ("step", "time", "rotor_angle", "rotor_omega", "shaft_previous_torque",
               "shaft_torque_target", "torque_used", "shaft_residual", source_column)
    reader = csv.DictReader(raw.decode("utf-8").splitlines())
    fields = reader.fieldnames or []
    if len(set(fields)) != len(fields) or not set(columns) <= set(fields):
        raise ValueError(f"{path}: missing or duplicate history columns")
    applied = "shaft_applied_torque"
    if applied in fields:
        columns += (applied,)
    rows = []
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"{path}: incomplete history row")
        row = {key: float(row[key]) for key in columns}
        if not all(math.isfinite(value) for value in row.values()):
            raise ValueError(f"{path}: non-finite history value")
        rows.append(row)
    steps = len(rows)-1
    if steps not in (144, 288):
        raise ValueError(f"{path}: expected a complete 144- or 288-step history")
    dt, hold = .36/steps, steps*10//36
    inertia, damping = .2, .02
    speed_per_torque = dt/(inertia+.5*dt*damping)

    def verify(condition, step, what):
        if not condition:
            raise ValueError(f"{path}: step {step}: {what}")

    def close(a, b, tol=2.e-13):
        return math.isclose(a, b, abs_tol=tol, rel_tol=0)

    records = []
    stats = {key: 0. for key in (
        "max_previous_torque_error", "max_target_error", "max_residual_error",
        "max_unrelaxed_residual", "max_angle_error", "max_omega_error",
        "max_angle_bound", "max_omega_bound")}
    for n, row in enumerate(rows):
        verify(row["step"] == n and close(row["time"], n*dt, 2.e-14), n, "step or time mismatch")
        angle, omega = row["rotor_angle"], row["rotor_omega"]
        used, residual = row["torque_used"], row["shaft_residual"]
        external = row.get(applied, 0.)
        saved_old, saved_target = row["shaft_previous_torque"], row["shaft_torque_target"]
        if n <= hold:
            verify(used == residual == external == saved_old == saved_target == 0 and
                   close(angle, rows[0]["rotor_angle"]+n*dt*rows[0]["rotor_omega"]) and
                   close(omega, rows[0]["rotor_omega"]), n, "held shaft changed")
            continue
        old = rows[n-1]
        previous, current = old[source_column], row[source_column]
        target = .5*(previous+current)
        defect = target-used
        verify(close(saved_old, previous), n, "incorrect previous torque endpoint")
        verify(close(saved_target, target), n, "incorrect torque target")
        verify(0 <= residual <= 1.e-9 and close(residual, abs(defect), 2.e-14), n,
               "incorrect or unconverged unrelaxed residual")
        verify(external == rows[hold+1].get(applied, 0.), n, "external torque changed after release")
        stats["max_previous_torque_error"] = max(stats["max_previous_torque_error"], abs(saved_old-previous))
        stats["max_target_error"] = max(stats["max_target_error"], abs(saved_target-target))
        stats["max_residual_error"] = max(stats["max_residual_error"], abs(residual-abs(defect)))
        stats["max_unrelaxed_residual"] = max(stats["max_unrelaxed_residual"], residual)
        records.append((n, old["rotor_angle"], old["rotor_omega"], previous, current, external))

    input_file, output_file = (work/f"shaft-history-{index}.{suffix}" for suffix in ("in", "out"))
    input_file.write_text(f"{dt:.17g}\n"+"".join(" ".join(map(str, record))+"\n" for record in records))
    subprocess.run([str(work/"rotation"), str(input_file), str(output_file)],
                   cwd=work, check=True, timeout=30)
    result = output_file.read_text().splitlines()
    verify(len(result) == len(records), hold, "incomplete native shaft output")
    for record, line in zip(records, result):
        n, _, _, previous, current, _ = record
        step, angle, omega = map(float, line.split())
        row = rows[n]
        verify(step == n and math.isfinite(angle) and math.isfinite(omega), n, "invalid native shaft output")
        delta_omega = omega-row["rotor_omega"]
        delta_angle = angle-row["rotor_angle"]
        omega_residual = speed_per_torque*row["shaft_residual"]
        omega_bound = omega_residual+2.e-13
        angle_bound = .5*dt*omega_residual+2.e-13
        verify(abs(delta_omega) <= omega_bound and abs(delta_angle) <= angle_bound,
               n, "native state exceeds the residual-derived bound")

        # A signed residual also specifies which side of the exact update
        # the accepted state should lie on.
        correction = speed_per_torque*(.5*(previous+current)-row["torque_used"])
        verify(close(delta_omega, correction) and close(delta_angle, .5*dt*correction),
               n, "native state differs from the accepted torque update")
        for key, value in (("angle_error", abs(delta_angle)), ("omega_error", abs(delta_omega)),
                           ("angle_bound", angle_bound), ("omega_bound", omega_bound)):
            stats["max_"+key] = max(stats["max_"+key], value)

    return dict(stats, path=str(path), sha256=digest(raw), feedback=source, steps=steps, dt=dt,
                held_steps=hold, replayed_steps=len(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="source root containing vwis2.0")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--shaft-history", type=Path, action="append", default=[],
                        help="replay an actual surface- or reaction- trapezoidal shaft CSV (repeatable)")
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
                "opposite_moment_omega_gap", "vwis_pose_error", "vwis_wall_error")}
    report["scope"] = ("Single triangle, no fluid solve. Calls to the search routine are counted. "
                       "Angular relaxation is off. Explicit history shifts occur only for one body. "
                       "Raw equation comparisons use identical numerical moments, before sign conversion.")
    if args.shaft_history:
        report["shaft_history"] = [audit_shaft_history(path.resolve(), work, i)
                                   for i, path in enumerate(args.shaft_history)]
    report["status"] = "MATCHED_NATIVE_ROTATION_METHODS"
    (work/"rotation.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
    print(report["status"], len(rows), report["by_mode"])


if __name__ == "__main__":
    main()
