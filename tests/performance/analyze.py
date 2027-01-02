"""Recompute numerical errors or whole-step statistics from an archived collection."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

from collect import CHANNEL, REPEATS, ROOT, VORTEX, WARMUP, digest, jobs
from reference import check, evaluate, linf, orders, read_fields


def records(text, prefix):
    for line in text.splitlines():
        if line.startswith(prefix):
            pairs = line[len(prefix):].split()
            row = dict(pair.split("=", 1) for pair in pairs)
            check(len(row) == len(pairs), f"duplicate field in {line}")
            yield row


def validate_log(text, case, backend, ranks):
    report, = records(text, "AVWiS run ")
    check((report["app"], report["backend"], report["precision"], int(report["ranks"]))
          == ("avwis", backend, "fp64", ranks), report)
    check(report.get("integrator", "euler") == "euler", report)
    for key, value in dict(steps=case.steps, time=case.steps*case.dt, dt=case.dt,
                           nu=.01, rtol=1e-12, div_tol=5e-11, max_iter=200).items():
        check(float(report[key]) == value, (key, report))
    rows = [{k: float(v) for k, v in row.items()} for row in records(text, "AVWiS step ")]
    check(len(rows) == case.steps, f"expected {case.steps} accepted steps, got {len(rows)}")
    has_reuses = "pressure_reuses" in rows[0]
    for i, row in enumerate(rows, 1):
        check(("pressure_reuses" in row) == has_reuses, row)
        if has_reuses:
            # These benchmarks use Euler, without restarts.
            check(row["pressure_reuses"] == 0 or (row["pressure_reuses"] == 1
                  and i > 1 and case.field == "vortex"), row)
        check(all(math.isfinite(x) for x in row.values()), row)
        check(row["step"] == i and row["ranks"] == ranks and row["dt"] == case.dt
              and row["time"] == i*case.dt and row["pressure_time"] == (i-.5)*case.dt, row)
        check(0 <= row["relative_residual"] <= 1e-12 and 0 <= row["divergence"] <= 5e-11
              and abs(row["mass"]) <= 5e-12, row)
        it = row["iterations"]
        check(it.is_integer() and 0 <= it <= 200 and (it > 0) == (case.field == "vortex"), row)
        check(row["seconds"] > 0 and row["peak_fab_bytes"] > 0 and row["peak_rss_bytes"] > 0, row)
        if case.field != "poiseuille":
            expected = i * case.dt * (.25 + (i-1) * case.dt)
            check(abs(row["mean_w"] - expected) <= 5e-12, row)
    return rows


def load_job(folder, info, case, backend, ranks):
    run = json.loads((folder / "run.json").read_text())
    check(run["exit"] == 0 and 0 < run["wall_seconds"] < math.inf, "unsuccessful run")
    command = run["command"]
    start = command.index(info["builds"][backend]["app"])
    args = command[start+1:]
    files = {"raw.log"}
    if info["suite"] != "steps":
        check(args.pop().startswith("avwis.run.snapshot="), command)
        files.add(f"fields.{case.steps}.h5")
    check(args == case.arguments(), command)
    check(files == set(run["sha256"]), "unexpected artifacts")
    for key in files:
        check(digest(folder / key) == run["sha256"][key], f"{key} changed")
    rows = validate_log((folder / "raw.log").read_text(), case, backend, ranks)
    return run, rows


def timing(n, runs):
    identities = {(run["start"], run["sha256"]["raw.log"]) for run, _ in runs}
    check(len(identities) == len(runs) == REPEATS, "duplicate or missing repetition")
    windows = [rows[WARMUP:] for _, rows in runs]
    means = [mean(r["seconds"] for r in window) for window in windows]
    samples = [r for window in windows for r in window]
    times = sorted(r["seconds"] for r in samples)
    steps = median(means)
    it = [int(r["iterations"]) for r in samples]
    # Historical logs did not record the initial guess. Keep this distinct from zero.
    reuses = [sum(int(r["pressure_reuses"]) for r in w) if "pressure_reuses" in w[0] else None
              for w in windows]
    return {"pressure_reuses": reuses, "run_means_ms": [t * 1e3 for t in means], "ms": steps * 1e3,
            "step_p95_ms": 1e3 * times[math.ceil(.95*len(times))-1],
            "million_cells_per_s": n**3 / (steps * 1e6),
            "wall_s": median(job["wall_seconds"] for job, _ in runs),
            "iterations": [min(it), max(it)],
            "max_residual": max(r["relative_residual"] for r in samples),
            "max_divergence": max(r["divergence"] for r in samples),
            "max_mass": max(abs(r["mass"]) for r in samples),
            "peak_fab_mib": max(r["peak_fab_bytes"] for r in samples) / 2**20,
            "peak_rss_mib": max(r["peak_rss_bytes"] for r in samples) / 2**20}


def analyze(root):
    info = json.loads((root / "environment.json").read_text())
    suite = info["suite"]
    check(not info["solver_changes"], "uncommitted solver or case changes")
    check(info["builds"] and set(info["builds"]) <= {"serial", "mpi", "cuda"}, "no valid backend")
    for path in (VORTEX, CHANNEL):
        check(digest(ROOT / path) == info["inputs"][path] == digest(root / Path(path).name),
              f"changed input {path}")
    results = defaultdict(dict)
    runs = defaultdict(list)
    reference = {}
    sizes = {}
    for label, case, backend, ranks in jobs(suite, info["builds"]):
        target = f"{backend}{ranks}"
        folder = root / label
        try:
            run, rows = load_job(folder, info, case, backend, ranks)
            if suite == "steps":
                sizes[case.name] = case.n
                runs[case.name, target].append((run, rows))
                continue
            path = folder / f"fields.{case.steps}.h5"
            fields = read_fields(path, case)
            row = evaluate(case, fields)
            check(abs(row["divergence"] - rows[-1]["divergence"]) <= 5e-12
                  and abs(row["mass"] - abs(rows[-1]["mass"])) <= 5e-12, "diagnostic mismatch")
            row["iterations"] = [int(r["iterations"]) for r in rows]
            # Compare both 64^3 decompositions to the same Box=16 solution.
            key = (case.field, case.n) if suite == "endpoints" else case.name
            if key in reference:
                ref = read_fields(reference[key], case)
                differences = {key: linf(a-b) for key, a, b in
                               zip(("qx", "qy", "qz", "u", "v", "w", "p"), fields, ref)}
                check(max(differences.values()) <= 5e-11, differences)
                row["backend_linf"] = differences
            else:
                reference[key] = path
            results[target][case.name] = row
        except Exception as error:
            raise ValueError(f"{label}: {error}") from error
    if suite == "accuracy":
        for rows in results.values():
            rows["orders"] = orders(rows)
    elif suite == "steps":
        for (case, target), group in runs.items():
            results[target][case] = timing(sizes[case], group)
    return {"revision": info["revision"], "suite": suite,
            "builds": {b: v["sha256"] for b, v in info["builds"].items()}, "results": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    print(json.dumps(analyze(args.archive), indent=2, allow_nan=False))
