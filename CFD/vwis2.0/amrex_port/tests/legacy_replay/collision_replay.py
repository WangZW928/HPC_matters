#!/usr/bin/env python3
"""Exercise original VWiS cylinder collision and vertex translation on fixed inputs."""

import argparse
import csv
import json
import math
from pathlib import Path
import shlex
import subprocess

from structure_replay import digest, source_method


def extract(source, work, report):
    native = source/"vwis2.0"
    types = (native/"ibm_functions.h").read_text()
    end = types.index("} FSInfo;")+len("} FSInfo;")
    start = types.rindex("typedef struct {", 0, end)
    (work/"legacy_fsinfo.inc").write_text(types[start:end]+"\n")
    cpp = (native/"FSI.C").read_text()
    snippets = []
    for name in ("FSI::CollisionDetectionOfCylinders", "FSI::ElementMoveFSITranslation"):
        text = source_method(cpp, name)
        report["methods"][name] = {"sha256": digest(text.encode()),
                                   "line": 1+cpp[:cpp.index(text)].count("\n")}
        snippets.append(text)
    (work/"legacy_collision.inc").write_text("\n".join(snippets))
    for path in (native/"ibm_functions.h", native/"FSI.C"):
        report["sha256"][path.name] = digest(path.read_bytes())


def audit(work, report):
    cases = {}
    with (work/"results.csv").open() as stream:
        for row in csv.DictReader(stream):
            name = row.pop("case")
            values = {k: float(v) for k, v in row.items()}
            group = cases.setdefault(name, [])
            if not all(map(math.isfinite, values.values())) or len(group) != values["body"]:
                raise RuntimeError("invalid replay output")
            group.append(values)
    if len(cases) != 18:
        raise RuntimeError("incomplete cylinder replay")
    for name, rows in cases.items():
        def energy(key):
            return .5*sum(row[key+"_"+d]**2 for row in rows for d in "xyz")
        def gap(key):
            return min((math.dist([a[key+"_"+d] for d in "xyz"],
                                  [b[key+"_"+d] for d in "xyz"])
                        for i, a in enumerate(rows) for b in rows[i+1:]), default=None)
        delta = max(abs(row[key+"_"+d]-row["port_"+key+"_"+d])
                    for row in rows for d in "xyz" for key in ("center", "speed"))
        report["cases"][name] = {"bodies": len(rows), "events": int(rows[0]["hits"]),
            "max_native_difference": delta, "minimum_final_center_distance": gap("center"),
            "minimum_translated_mesh_center_distance": gap("mesh"),
            "kinetic_energy_before": energy("before"), "kinetic_energy_after": energy("speed")}
    report["status"] = "MATCHED_NATIVE_METHODS"
    report["scope"] = ("Unit-diameter legacy arithmetic on valid inputs. The test checks values "
                       "and ordering. It does not authorize contact in the fluid driver.")
    (work/"collision.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["status"], len(cases), max(c["max_native_difference"] for c in report["cases"].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="root containing vwis2.0")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    port = Path(__file__).resolve().parents[2]
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    report = {"methods": {}, "sha256": {}, "cases": {}}
    extract(args.source.resolve(), work, report)
    tests = port/"tests/ibm"
    src = port/"src/ibm"
    harness = Path(__file__).with_name("CollisionReplay.cpp").resolve()
    for path in (harness, Path(__file__), tests/"LegacyCollisionCases.H", tests/"LegacyCollisionTest.cpp",
                 src/"AVWiSIBLegacyCollision.H", src/"AVWiSIBStructure.H", src/"AVWiSIBSurface.H"):
        report["sha256"][path.name] = digest(path.read_bytes())
    compiler = shlex.split(args.cxx)+["-std=c++17", "-O0", "-fno-fast-math", "-ffp-contract=off",
                                      "-I", str(work), "-I", str(tests), "-I", str(src)]
    commands = {"test-build.log": compiler+[str(tests/"LegacyCollisionTest.cpp"), "-o", "unit"],
                "test.log": ["./unit"],
                "replay-build.log": compiler+[str(harness), "-o", "replay"],
                "results.csv": ["./replay"]}
    (work/"commands.json").write_text(json.dumps(commands, indent=2)+"\n")
    for log, cmd in commands.items():
        with (work/log).open("w") as output:
            status = subprocess.run(cmd, cwd=work, stdout=output, stderr=subprocess.STDOUT, timeout=90)
        if status.returncode:
            raise RuntimeError(f"legacy collision test failed, see {work/log}")
    audit(work, report)


if __name__ == "__main__":
    main()
