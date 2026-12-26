#!/usr/bin/env python3
"""Replay a verified four-step cylinder FSI trace with the original structural methods.

Only the recorded loads are prescribed. No fluid solve is run. One trajectory
retains the driver's time levels, one calls CopyLastStep after each physical
step, and another uses the measured AMReX force sequence on the latter history.
"""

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


TOL = 1.e-9
DT = .005
KEYS = ("x", "v")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def extract(source, work):
    legacy = source/"vwis2.0"
    types = (legacy/"ibm_functions.h").read_text()
    end = types.index("} FSInfo;")+len("} FSInfo;")
    begin = types.rindex("typedef struct {", 0, end)
    (work/"legacy_fsinfo.inc").write_text(types[begin:end]+"\n")
    parts, patch, hashes = [], [], {}
    for method in ("FSI::CopyToOld", "FSI::CalculateFSIPosition", "FSI::CopyLastStep",
                   "StructSolver::CheckConvergence"):
        unit = legacy/(method.split("::")[0]+".C")
        before = source_method(unit.read_text(), method)
        hashes[method] = digest(before.encode())
        after = before
        if method == "FSI::CopyLastStep":
            # The original non-void routine falls off the end.
            after = before[:-2]+"    return 0;\n}\n"
        parts.append(after)
        patch.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                          "native/"+method, "isolated/"+method))
    (work/"legacy_history.inc").write_text("\n".join(parts))
    (work/"adaptations.patch").write_text("".join(patch))
    main = (legacy/"main.C").read_text()
    active = re.sub(r"//[^\n]*|/\*.*?\*/", "", main, flags=re.S)
    receivers = re.findall(r"(\w+)->CopyLastStep\s*\(\s*\)", active)
    # UData is copied once before the loop, then UData and IBM on each step.
    require(receivers == ["data", "data", "ibm"], "review native time-level updates")
    return {"method_sha256": hashes, "main_receivers": receivers,
            "main_sha256": digest(main.encode())}


def compile_harness(args, work):
    report = extract(args.source.resolve(), work)
    test = Path(__file__).resolve().with_name("HistoryReplay.cpp")
    ibm = test.parents[2]/"src/ibm"
    files = (test, Path(__file__), ibm/"AVWiSIBStructure.H", ibm/"AVWiSIBSurface.H", args.comparison)
    report["sha256"] = {f.name: digest(f.read_bytes()) for f in files}
    command = shlex.split(args.cxx)+["-std=c++17", "-O0", "-fno-fast-math", "-ffp-contract=off",
            "-I", str(work), "-I", str(ibm), str(test), "-o", "history"]
    report["build"] = command
    with (work/"build.log").open("w") as log:
        subprocess.run(command, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
    return report


def numbers(line):
    values = [float(token) for token in line.split()]
    require(all(map(math.isfinite, values)), "nonfinite native text")
    return values


def half_digit(value):
    # Native %le prints six digits after the decimal point. A formatted
    # zero is exact, since the exponent follows the magnitude of the value.
    return .5*10.**(int(f"{value:.6e}".split("e")[1])-6) if value else 0.


def read_native(directory, strong):
    params = {k: float(v) for k, v in re.findall(r"^-(\w+)\s+(\S+)$",
                                                  (directory/"control.dat").read_text(), re.M)
              if k in ("fsi", "rfsi", "str", "str_tol", "dgf_x", "dgf_y", "dgf_z",
                       "dt", "mu_s", "red_vel", "damp", "body", "totalsteps")}
    require(params == dict(fsi=1, rfsi=0, str=4 if strong else 1, str_tol=TOL, dgf_x=0, dgf_y=0,
                           dgf_z=1, dt=DT, mu_s=.01, red_vel=2, damp=.1, body=1, totalsteps=3),
            f"unexpected native control in {directory}")
    data = json.loads((directory/"fsi.json").read_text())
    require(data["status"] == "NATIVE_SOLVES_VERIFIED" and not data["problems"],
            "native fluid verification required")
    observations = data["observations"]
    blocks = re.split(r"^Time: ", (directory/"original.log").read_text(), flags=re.M)[1:]
    require(len(blocks) == 4, "expected four advances")
    coefficients = [numbers(s) for s in (directory/"Force_Coeff_SI00_0.dat").read_text().splitlines()]
    require(len(coefficients) == len(observations), "force output count")
    rows, old = [], (0., 0.)
    for ti, block in enumerate(blocks):
        require(numbers(block.splitlines()[0]) == [ti, ti*DT], "time index")
        parts = re.split(r"^Inner Loop # ", block, flags=re.M)[1:]
        require(len(parts) == (3 if strong else 1), "unexpected number of recorded iterations")
        for si, part in enumerate(parts):
            def fields(prefix):
                lines = [line[len(prefix):] for line in part.splitlines() if line.startswith(prefix)]
                require(len(lines) == 1, f"ambiguous {prefix} at ti={ti} si={si}")
                return numbers(lines[0])

            require(int(part.splitlines()[0]) == si, "subiteration order")
            x, v, f = fields("z, dz/dt ")
            ref = observations[len(rows)]
            coeff = coefficients[len(rows)]
            require(len(coeff) == 10 and coeff[0] == ti and coeff[3] == f and
                    [ref[k] for k in ("advance", "iteration", "position", "velocity", "force")]
                    == [ti+1, si, x, v, f], "log, force file or native audit disagree")
            require(ref["snes"]["reason"] > 0 and ref["hypre"]["converged"] == 1,
                    "failed inner fluid solve")
            final = si+1 == len(parts)
            maximum = None
            if strong:
                a, b, maximum, _, _ = fields("StructSolver Convergence: ")
                require(a == ti and b == si, "unexpected convergence index")
            wrote = "...Finished FSI Write" in part
            require(wrote == (strong and final), "structure file write marker")
            rows.append(dict(ti=ti, si=si, final=final, x_log=x, v_log=v, force=f,
                             old_x_log=old[0], old_v_log=old[1], running_max_log=maximum,
                             native_write=wrote))
            old = (x, v)
        path = directory/f"DATA_FSI{ti:05d}_00.dat"
        require(path.exists() == strong, "unexpected structure table availability")
        if strong:
            table = [numbers(line) for line in path.read_text().splitlines()]
            require([len(line) for line in table] == [3]*4+[4]*12 and
                    table[0] == [2., .1, .01] and table[2][2] == rows[-1]["force"],
                    "invalid DATA_FSI table")
            for key, index, field in (("x", 12, "position_history"), ("v", 14, "velocity_history")):
                new, previous_si, real, realm1 = table[index]
                last = rows[-1]
                require(table[index] == ref[field] and new == last[key+"_log"] and
                        previous_si == last["old_"+key+"_log"], "S_new or S_old differs from log")
                last["real_"+key+"_file"] = real
                last["realm1_"+key+"_file"] = realm1
    require(len(rows) == len(observations), "incomplete native observations")
    return rows


def compare(rows, path, work, mode):
    pairs = [r for r in json.loads(path.read_text()) if r["mode"] == mode]
    require([r["advance"] for r in pairs] == list(range(1, 5)), "missing comparison records")
    with (work/(mode+".in")).open("w") as stream:
        for row in rows:
            ti, si = row["ti"], row["si"]
            p = pairs[ti]
            if row["final"]:
                require(p["native_count"] == si+1 and p["native_x"] == row["x_log"] and
                        p["native_speed"] == row["v_log"] and p["native_force"] == row["force"],
                        "comparison.json belongs to another native trajectory")
            print(ti, si, int(row["final"]), row["force"], p["amrex_force"],
                  p["amrex_x"], p["amrex_speed"], file=stream)
    with (work/(mode+".in")).open() as source, (work/(mode+".csv")).open("w") as stream:
        subprocess.run([str(work/"history")], cwd=work, stdin=source, stdout=stream,
                       check=True, timeout=30)
    with (work/(mode+".csv")).open() as stream:
        computed = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(stream)]
    require(len(computed) == len(rows), "incomplete history output")
    old_limits = {"x": 0., "v": 0.}
    running_limit = 0.
    steps, accepted = [], [(0., 0.), (0., 0.)]
    previous_final = (0., 0.)
    for row, calc in zip(rows, computed):
        require(all(map(math.isfinite, calc.values())) and row["ti"] == calc["ti"] and
                row["si"] == calc["si"], "invalid iteration record")
        row.update(calc)
        exact_delta, port_error, uncertainty = 0., 0., 0.
        for i, key in enumerate(KEYS):
            # With the unshifted original histories and the linear oscillator,
            # the solver's unit-force response propagates the input half-digit.
            bound = (half_digit(row[key+"_log"]) + abs(row["unit_"+key])*half_digit(row["force"])
                     + 64*math.ulp(row[key]))
            err = abs(row[key]-row[key+"_log"])
            row[key+"_error"], row[key+"_limit"] = err, bound
            require(err <= bound, f"unexplained {key} discrepancy at {mode} {row['ti']}:{row['si']}")
            require(abs(row["old_"+key]-row["old_"+key+"_log"]) <= old_limits[key],
                    "incorrect CopyToOld")
            uncertainty = max(uncertainty, bound+old_limits[key])
            old_limits[key] = bound
            require(row["real_"+key] == row["realm1_"+key] == 0, "unexpected native history shift")
            require(row["shifted_real_"+key] == accepted[-1][i] and
                    row["shifted_realm1_"+key] == accepted[-2][i], "incorrect physical history")
            exact_delta = max(exact_delta, abs(row[key]-row["old_"+key]))
            port_error = max(port_error, abs(row["shifted_"+key]-row["port_"+key]))
        require(port_error < 1.e-14, "AMReX vs explicitly committed VWiS structure mismatch")
        row["port_error"] = port_error
        row["iterate_change"] = exact_delta
        row["iterate_change_bound"] = uncertainty
        require(abs(exact_delta-TOL) > uncertainty, "native predicate unresolved at log precision")
        running_limit = max(running_limit, uncertainty)
        if row["running_max_log"] is not None:
            output = row["running_max_log"]
            require(abs(row["running_max"]-output) <= running_limit+half_digit(output),
                    "inconsistent accumulated d_str_max")
        row["below_tolerance"] = exact_delta <= TOL
        expected = row["si"] >= 2 and exact_delta > TOL
        require(row["stop"] == int(expected) == int(row["native_write"]),
                "original CheckConvergence or write marker changed")
        if not row["final"]:
            # The AMReX comparison supplies only the last load of each step.
            for key in ("replacement_x", "replacement_v", "local_x", "local_v"):
                row.pop(key)
            continue
        accepted.append((row["shifted_x"], row["shifted_v"]))
        cmp = pairs[int(row["ti"])]
        step = {"advance": int(row["ti"])+1, "native_stop": bool(row["stop"]),
                "below_tolerance": row["below_tolerance"], "native_final_change": exact_delta,
                "native_force": row["force"], "amrex_force": cmp["amrex_force"]}
        if mode == "strong":
            require(cmp["native_speed_change"] == abs(row["v_log"]-row["old_v_log"]),
                    "native terminal speed change differs")
            for key in KEYS:
                for when in ("real_", "realm1_"):
                    require(row[when+key+"_file"] == row[when+key], "wrong stored time level")
            step["adjacent_file_defect"] = max(abs(row["real_"+k+"_file"]-previous_final[i])
                                               for i, k in enumerate(KEYS))
        previous_final = (row["x_log"], row["v_log"])
        for key, label in (("x", "x"), ("v", "speed")):
            measured = cmp["amrex_"+label]
            local_gap = measured-row["local_"+key]
            require(abs(local_gap) <= cmp["defect"]+2.e-13, "AMReX local structure defect")
            chain = [row[key+"_log"], row[key], row["shifted_"+key],
                     row["replacement_"+key], measured]
            terms = [new-old for old, new in zip(chain, chain[1:])]
            closure = math.fsum(terms)-(measured-chain[0])
            require(abs(closure) < 1.e-14, "nonclosing difference decomposition")
            step[label] = dict(native=chain[0], replay=chain[1], shifted=chain[2],
                               replacement=chain[3], amrex=measured, total=measured-chain[0],
                               text_rounding=terms[0], history=terms[1], load_sequence=terms[2],
                               remaining=terms[3], local_amrex_gap=local_gap, closure=closure)
        steps.append(step)
    return {"observations": rows, "steps": steps,
            "max_x_error": max(r["x_error"] for r in rows),
            "max_v_error": max(r["v_error"] for r in rows),
            "max_committed_port_error": max(r["port_error"] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "weak", "strong", "comparison", "work"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    report = compile_harness(args, work)
    report["scope"] = ("Prescribed recorded loads. The fluid and moving mesh are not replayed. "
                       "The four terms sum to AMReX minus native at each physical time level.")
    for mode, directory in (("weak", args.weak), ("strong", args.strong)):
        rows = read_native(directory, mode == "strong")
        section = compare(rows, args.comparison, work, mode)
        section["sha256"] = {p.name: digest(p.read_bytes()) for p in directory.iterdir()
                             if p.name in ("original.log", "control.dat", "fsi.json",
                                           "Force_Coeff_SI00_0.dat") or p.name.startswith("DATA_FSI")}
        report[mode] = section
        print(mode, len(rows), section["max_x_error"], section["max_v_error"],
              section["max_committed_port_error"], section["steps"][-1]["speed"])
    report["status"] = "MATCHED_NATIVE_STRUCTURE_TRACE"
    (work/"history.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["status"])


if __name__ == "__main__":
    main()
