"""Audit stationary -imm 1, 2 and 3 cylinder runs, including rejected native solves."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

import bump_channel
from ibm_interpolation import ACTIVE
from ibm_replay import (ADVANCES, DT, H, NATIVE_SIZE, TO_NATIVE, amrex_fields, check,
                        compare_fields, digest, native_loads, observations, write_json)
from regular_cn_checks import ABS_LOAD, LIMITS, assess_cn, integrate
from regular_flow_replay import evaluate, native_state
from regular_projection import replay, trace_flux
from taylor_green import read_native


FLUX_LIMIT = 1.e-11


def trace_required(directory, baseline):
    check(not any(directory.samefile(baseline/("imm"+str(m))) for m in (1, 2, 3)),
          "the reference must be an independent native trace")
    for key in ("velocity-old", "predictor-clipped", "predictor-repaired", "phi", "pressure", "flux-corrected"):
        for n in range(ADVANCES):
            path = directory/f"stage-{key}{n:06d}_0.dat"
            check(path.is_file(), "missing native trace "+str(path))


def inputs(pair):
    m = json.loads((pair/"inputs.json").read_text())
    check(m["seed"] == "uniform" and m["spacing"] == H and m["dt"] == DT and
          m["native_size"] == list(NATIVE_SIZE) and m["legacy_xyz_from_amrex"] == TO_NATIVE.tolist() and
          m["native_advances"] == ADVANCES and m["native_imp_tol"] == 1.e-11 and
          m["step_tol"] == 1.e-14 and m["mffd_err"] is None, "requires strict uniform cylinder input")
    check(all(digest(pair/k) == v for k, v in m["input_sha256"].items()), "changed uniform inputs")
    return {Path(k).name: v for k, v in m["input_sha256"].items() if k.startswith("native/")}


def native_case(pair, source, root, mode, exact):
    before = {name: h for h, name in (line.split() for line in (root/"before.sha256").read_text().splitlines())}
    check(before.keys() == source.keys() and all(digest(root/k) == v for k, v in before.items()),
          "changed native run input "+str(root))
    check(all(before[k] == v for k, v in source.items() if k != "control.dat"), "changed mesh or seed")
    expected = (pair/"native/control.dat").read_text().replace("-imm 1\n", f"-imm {mode}\n")
    actual = (root/"control.dat").read_text()
    check(actual.startswith(expected), "controls differ from the matched static case "+str(root))
    extra = actual[len(expected):].splitlines()
    check(not exact or not extra, "unexpected option in baseline")
    for line in extra:
        key, value = line.split()
        check((key == "-mat_mffd_err" and 0 < float(value) < 1) or
              (key == "-mat_mffd_type" and value in ("ds", "wp")) or
              (key == "-imp_tol" and 0 < float(value) <= 1.e-11) or
              (key == "-replay_snes_step_tolerance" and 0 < float(value) <= 1.e-14),
              "unexpected parameter change "+line)
    rc = int((root/"exit_code").read_text())
    row = dict(path=str(root), mode=mode, controls=extra, exit_code=rc, before=before)
    try:
        solves, issues = observations(root, bump_channel)
        row["solves"] = solves
    except (RuntimeError, ValueError, OSError) as exc:
        issues = [str(exc)]
    if rc != 0:
        issues.append("nonzero native exit")
    row.update(status="REJECTED" if issues else "NATIVE_SOLVES_VERIFIED", problems=issues)
    print(root.name, row["status"], issues, flush=True)
    return row


def archives(args, report):
    source = inputs(args.pair)
    records = report["native"]
    def inspect(root, mode, exact):
        result = native_case(args.pair, source, root, mode, exact)
        records[str(root)] = result
        return result

    for mode in (1,2,3):
        label = f"imm{mode}"
        a = args.baseline/label
        b = args.traces/label
        original = inspect(a, mode, True)
        recorded = inspect(b, mode, True)
        trace_required(b, args.baseline)
        check(original["problems"] == recorded["problems"], "instrumentation changed convergence "+label)
        # Ordinary outputs include index zero (the pre-IBM seed). The first
        # post-IBM state and the first pressure update need the stage trace.
        names = [f"{k}field{i:06d}_0.dat" for k in ("u","v","p","nv") for i in range(ADVANCES)]
        check(all((a/k).read_bytes() == (b/k).read_bytes() for k in names), "native trace changed "+label)
        recorded["matched_petsc_files"] = {k: digest(b/k) for k in names}
    for path in [args.traces]+args.scan:
        for root in sorted(path.iterdir()):
            if root.is_dir() and "les" not in root.name and re.fullmatch("err[0-9e]+|alt|stricter|ds", root.name):
                inspect(root, 3, False)
    roots = [args.traces/"imm1", args.traces/"imm2", args.reference3]
    if str(roots[2]) not in records:
        inspect(roots[2], 3, False)
    for mode, root in enumerate(roots,1):
        record = records[str(root)]
        if mode != 3:
            check(not records[str(args.baseline/f"imm{mode}")]["problems"],
                  "unconverged ordinary native reference for mode "+str(mode))
        check(record["mode"] == mode and not record["problems"], "invalid native reference "+str(root))
        trace_required(root, args.baseline)
        check(all(line.split()[0] in ("-mat_mffd_type", "-mat_mffd_err") for line in record["controls"]),
              "reference must retain original solver tolerances")
    report["references"] = [str(p) for p in roots]
    return roots


class Trace:
    def __init__(self, directory):
        self.root = directory
        self.tags = self.cell("nvfield", 1, 1)

    def raw(self, name, n, ncomp=3):
        return read_native(self.root/f"{name}{n:06d}_0.dat", NATIVE_SIZE, ncomp).astype(float)

    def cell(self, name, n, ncomp=3):
        return self.raw(name, n, ncomp)[ACTIVE]


def zero_flux_trace(fields):
    counts = []
    for n in range(ADVANCES):
        for key in ("stage-predictor-clipped", "stage-predictor-repaired", "stage-flux-corrected"):
            q, _ = trace_flux(fields.root/f"{key}{n:06d}_0.dat")
            total = 0
            for d, x in enumerate(q):
                size = fields.tags.shape[d]
                left = np.take(fields.tags, np.arange(-1, size), axis=d, mode="wrap")
                right = np.take(fields.tags, np.arange(1+size), axis=d, mode="wrap")
                touched = (left == 1) | (right == 1)
                check(not np.any(x[touched]), f"native nonzero forced flux {key}, ti={n}")
                total += int(touched.sum())
            counts.append(total)
    check(min(counts) > 0 and len(set(counts)) == 1, "native forced face coverage")
    return counts[0]


def driver(args, mode, fields, info):
    root = args.work/f"imm{mode}"
    case = root/"cn"
    case.mkdir(parents=True)
    for name in ("static_cylinder.in", "cylinder.ucd"):
        shutil.copyfile(args.pair/"amrex"/name, case/name)
    # The paired binary FAB reader uses one box. The separate CLI audit
    # exercises multiple boxes and four MPI ranks at the same resolution.
    command = [str(args.exe), "static_cylinder.in", "ibm.max_grid_size=64", f"ibm.steps={ADVANCES}",
               "ibm.load_scheme=legacy_faces", "ibm.projection_scheme=legacy_regular",
               "ibm.momentum_scheme=legacy_cn", f"ibm.legacy_imm={mode}", "ibm.plot_interval=1",
               "ibm.plot_dir=frames", "ibm.checkpoint=final.chk"]
    write_json(case/"command.json", command)
    with (case/"run.log").open("x") as log:
        subprocess.run(command, cwd=case, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
    loads = native_loads(fields.root)
    info["driver"] = results = evaluate(root, "cn", fields, loads)
    check(all(0. <= x["linf"] < FLUX_LIMIT for x in results["final_integrated_flux"].values()),
          "final integrated flux error")
    info["cn_acceptance"] = {}
    assess_cn(results["steps"], loads, [native_state(fields,n) for n in range(ADVANCES)],
              [amrex_fields(case,n) for n in range(ADVANCES)], fields.root, info["cn_acceptance"])
    print("imm", mode, info["cn_acceptance"]["status"],
          max(r["fields"]["velocity_vector_rms_delta"] for r in results["steps"]),
          max(r["fields"]["centered_pressure_rms_delta"] for r in results["steps"]), flush=True)


def sensitivity(args, roots, report):
    reference = Trace(roots[2])
    runs = report["sensitivity"] = {}
    for path, row in report["native"].items():
        if (row["mode"] != 3 or row["problems"] or Path(path) == reference.root or
                not all(k.startswith("-mat_mffd_") for k in row["controls"])):
            continue
        trace_required(Path(path), args.baseline)
        candidate = Trace(Path(path))
        item = dict(steps=[], problems=[], controls=row["controls"])
        runs[path] = item
        try:
            for n in range(ADVANCES+1):
                base = native_state(reference, n)
                variant = native_state(candidate, n)
                delta = compare_fields(base, variant)
                check(delta["tag_mismatch"] == 0, "sensitivity mask mismatch")
                metrics = dict(n=n, versus_reference=delta)
                item["steps"].append(metrics)
                if args.exe:
                    results = amrex_fields(args.work/"imm3"/"cn", n)
                    metrics["amrex_minus_variant"] = compare_fields(variant, results)
                    check(metrics["amrex_minus_variant"]["tag_mismatch"] == 0, "AMReX mask mismatch")
                if n:
                    filename = f"stage-flux-corrected{n-1:06d}_0.dat"
                    q, _ = trace_flux(reference.root/filename)
                    r, _ = trace_flux(candidate.root/filename)
                    flux_error = np.array([np.max(np.abs(a-b)) for a,b in zip(q,r)])
                    check(np.isfinite(flux_error).all(), f"nonfinite corrected flux difference at n={n}")
                    metrics["flux_linf"] = float(flux_error.max())
                    if metrics["flux_linf"] >= FLUX_LIMIT:
                        item["problems"].append(f"n={n} corrected flux difference >= {FLUX_LIMIT}")
                base_load, _, _ = integrate(base)
                alternatives = [("variant_minus_reference", base_load, integrate(variant)[0])]
                if args.exe:
                    alternatives.append(("amrex_minus_variant", alternatives[0][2], integrate(results)[0]))
                for label, first, second in alternatives:
                    field_info = delta if label == "variant_minus_reference" else metrics[label]
                    loads = {k: float(np.max(np.abs(second[k]-value))) for k, value in first.items()}
                    metrics[label+"_loads_linf"] = loads
                    for key, limit in LIMITS.items():
                        if not 0. <= field_info[key] < limit:
                            item["problems"].append(f"{label} n={n} {key} >= {limit}")
                    if not all(0. <= error <= ABS_LOAD for error in loads.values()):
                        item["problems"].append(f"{label} n={n} load error exceeds {ABS_LOAD}")
            item["status"] = "DIFFERENCE_EXCEEDS_LIMIT" if item["problems"] else "WITHIN_LIMITS"
            report["problems"].extend(path+": "+x for x in item["problems"])
            print("sensitivity", candidate.root.name, item["status"], item["problems"], flush=True)
        except (RuntimeError, ValueError, OSError) as exc:
            item["status"] = "INCOMPLETE"
            report["problems"].append(path+" : "+str(exc))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("pair", "baseline", "traces", "work"):
        p.add_argument("--"+key, required=True, type=lambda s: Path(s).resolve())
    p.add_argument("--scan", action="append", default=[], type=lambda s: Path(s).resolve())
    p.add_argument("--reference3", type=lambda s: Path(s).resolve())
    p.add_argument("--exe", type=lambda s: Path(s).resolve(), help="omit for the native-only audit")
    args = p.parse_args()
    args.reference3 = args.reference3 or args.traces/"imm3"
    for path in [args.pair, args.baseline, args.traces, args.reference3]+args.scan:
        check(path != args.work and path not in args.work.parents, "keep the archived runs read-only")
    args.work.mkdir(parents=True)
    report = dict(status="INCOMPLETE", native={}, cases={}, problems=[])
    try:
        roots = archives(args, report)
        for m, root in enumerate(roots,1):
            label = f"imm{m}"
            info = dict(steps=[], problems=[])
            report["cases"][label] = info
            try:
                fields = Trace(root)
                replay(args.pair, info, directory=root, mode=label)
                if m == 3:
                    info["zero_face_slots_including_periodic_copy"] = zero_flux_trace(fields)
                if args.exe:
                    driver(args, m, fields, info)
            except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
                info["problems"].append(str(exc))
            report["problems"].extend(label+": "+x for x in info["problems"])
        sensitivity(args, roots, report)
        check(not report["problems"], str(report["problems"]))
        report["status"] = "MATCHED_LEGACY_IMM" if args.exe else "VERIFIED_NATIVE_IMM"
        print(report["status"])
    finally:
        write_json(args.work/"comparison.json", report)


if __name__ == "__main__":
    main()
