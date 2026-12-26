"""Run the native cylinder with moving FSI, checking every inner fluid solve.

Start with a uniform fixed-cylinder pair from ibm_replay.py. The native K
axis is the streamwise x axis in AMReX. The cylinder translates only in K.
The audit preserves the original time loop, including its history semantics.
"""
import argparse
import math
from pathlib import Path
import re
import shutil
import subprocess

import bump_channel
from ibm_replay import ADVANCES, DT, check, digest, write_json


def numbers(line):
    values = [float(x) for x in line.split()]
    check(all(map(math.isfinite, values)), "nonfinite structure data")
    return values


def metadata(line):
    result = {k: float(x) for k, x in (t.split("=") for t in line.split())}
    check(all(map(math.isfinite, result.values())), "nonfinite fluid diagnostics")
    return result


def parse(text, directory, limit):
    steps = re.split(r"^Time: ", text, flags=re.M)[1:]
    check(len(steps) == ADVANCES and "number of nodes: 130 elements: 256" in text,
          "missing native FSI steps or geometry")
    problems = [s for s in ("IBM Searching Fail!", "Nearest Cell Searching Error!", "PETSC ERROR:")
                if s in text]
    rows = []
    for ti, block in enumerate(steps):
        step, time = numbers(block.splitlines()[0])
        check(step == ti and abs(time-ti*DT) < 5.e-7, "wrong physical time")
        iterations = re.split(r"^Inner Loop # ", block, flags=re.M)[1:]
        check(1 <= len(iterations) <= limit, "wrong subiteration count")
        for si, inner in enumerate(iterations):
            check(int(inner.splitlines()[0]) == si, "wrong subiteration number")

            def extract(pattern):
                lines = re.findall("^"+pattern+r"(.*)$", inner, flags=re.M)
                check(len(lines) == 1, f"expected one {pattern} in step {ti}, iteration {si}")
                return lines[0]

            s = metadata(extract("REPLAY_SNES "))
            p = metadata(extract("REPLAY_HYPRE "))
            divstep, _, div = numbers(extract("Maxdiv "))
            check(divstep == ti, "divergence reported for a different step")
            params = numbers(extract(r"\.\.\.FSI  "))
            check(params[:3] == [2., .1, .01], "structure parameters changed")
            position, velocity, force = numbers(extract("z, dz/dt "))
            check(force == params[4], "inconsistent force in native log")
            row = dict(advance=ti+1, iteration=si, snes=s, hypre=p, maxdiv=div,
                       position=position, velocity=velocity, force=force)
            for failure in bump_channel.verify_native_solver(row):
                problems.append(f"{failure}, si={si}")
            rows.append(row)
        record = directory/f"DATA_FSI{ti:05d}_00.dat"
        rows[-1]["structure_file"] = record.is_file()
        if record.is_file():
            table = [numbers(line) for line in record.read_text().splitlines()]
            check([len(r) for r in table] == [3]*4+[4]*12, "bad native structure file")
            check(table[12][0] == position and table[14][0] == velocity and table[2][2] == force,
                  "structure output and final native iteration differ")
            rows[-1]["position_history"] = table[12]
            rows[-1]["velocity_history"] = table[14]
    return dict(status="FAILED" if problems else "NATIVE_SOLVES_VERIFIED",
                problems=problems, observations=rows)


def run(args):
    source = args.pair.resolve()/"native"
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    control = (source/"control.dat").read_text()
    for name in ("grid.dat", "bcs.dat", "ibmdata00",
                 "nvfield000000_0.dat", "pfield000000_0.dat", "ufield000000_0.dat", "vfield000000_0.dat"):
        shutil.copyfile(source/name, work/name)
    for key, old, new in (("imm", "1", "1"), ("fsi", "0", "1"), ("rfsi", "0", "0"),
                          ("str", "1", str(args.iterations))):
        line = f"-{key} {old}\n"
        check(control.count(line) == 1, f"unexpected {key} in fixed cylinder input")
        control = control.replace(line, f"-{key} {new}\n")
    control, count = re.subn(r"^-imp_tol \S+", f"-imp_tol {args.imp_tol}", control, flags=re.M)
    check(count == 1, "missing native nonlinear tolerance")
    if args.absolute is not None:
        control += f"-replay_snes_absolute_tolerance {args.absolute}\n"
    control += "-dgf_x 0\n-dgf_y 0\n-dgf_z 1\n-red_vel 2\n-damp 0.1\n-mu_s 0.01\n-str_tol 1e-9\n"
    (work/"control.dat").write_text(control)
    executable = args.legacy.resolve()
    inputs = {f.name: digest(f) for f in work.iterdir()}
    write_json(work/"inputs.json", dict(files=inputs, executable=str(executable),
                                       executable_sha256=digest(executable)))
    log = work/"original.log"
    with log.open("x") as stream:
        subprocess.run([str(executable)], cwd=work, stdout=stream, stderr=subprocess.STDOUT,
                       timeout=300, check=True)
    output = log.read_text(errors="replace")
    report = parse(output, work, args.iterations)
    if args.absolute is not None:
        tolerances = re.findall(r"^REPLAY_SNES_ATOL (\S+)", output, flags=re.M)
        check(len(tolerances) == len(report["observations"]) and
              all(float(v) == args.absolute for v in tolerances),
              "rebuild the native executable with replay absolute-tolerance support")
        report["snes_absolute_tolerance"] = args.absolute
    write_json(work/"fsi.json", report)
    print(report["status"], len(report["observations"]), work)
    check(not report["problems"], str(report["problems"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pair", "legacy", "work"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--iterations", type=int, choices=(1, 4), required=True)
    parser.add_argument("--imp-tol", type=float, default=1.e-11)
    parser.add_argument("--absolute", type=float, help="optional explicit PETSc SNES absolute tolerance")
    args = parser.parse_args()
    if args.absolute is not None and not 0 < args.absolute <= bump_channel.SNES_ABSOLUTE_LIMIT:
        parser.error("absolute tolerance must be positive and within the independent residual limit")
    if not 0 < args.imp_tol < 1:
        parser.error("invalid nonlinear solver tolerance")
    run(args)
