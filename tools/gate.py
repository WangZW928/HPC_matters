"""Check development records. No solver, scheduler or external Python packages."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import operator
from pathlib import Path
import re
import subprocess
import sys
import tomllib

GATES = ("implementation", "verification", "validation", "performance")
STAGES = ("research", "candidate", "supported", "retired")
OPS = {"<=": operator.le, ">=": operator.ge, "==": operator.eq}
PLAN_TEXT = ("question", "scope", "baseline", "reuse", "non_goals",
             "budget", "promote_if", "stop_if", "review_at", "decision")
ID = re.compile(r"[a-z][a-z0-9_-]*")
PRODUCT = ("src/", "applications/", "cmake/", "CMakeLists.txt")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(row, text, extra=()):
    keys = set(text) | set(extra)
    require(isinstance(row, dict) and set(row) == keys,
            "expected exactly these fields: " + ", ".join(sorted(keys)))
    for key in text:
        value = row[key]
        require(isinstance(value, str) and value.strip() and not re.fullmatch(r"<.*>", value.strip()),
                f"fill in {key}")


def number(value):
    # JSON true and false must not count as successful measurements.
    return type(value) is int or (type(value) is float and math.isfinite(value))


def unique_keys(pairs):
    values = dict(pairs)
    require(len(values) == len(pairs), "duplicate JSON key")
    return values


def toml(path):
    require(not path.is_symlink(), f"unexpected symlink: {path}")
    return tomllib.loads(path.read_text(encoding="utf-8"))


def inventory(root, verify=False):
    source = toml(root / "migration.toml")
    fields(source, ("baseline", "root"), ("items",))
    require(re.fullmatch(r"[0-9a-f]{40}", source["baseline"]), "expected pinned baseline")
    require(isinstance(source["items"], dict), "expected inventory table")
    for name, item in source["items"].items():
        require(ID.fullmatch(name), f"invalid migration id: {name}")
        fields(item, ("entry", "reference", "goal"))
        if verify:
            ref = f"{source['baseline']}:{source['root']}/{item['reference']}"
            kind = subprocess.check_output(["git", "cat-file", "-t", ref], cwd=root)
            require(kind.strip() == b"blob", f"missing reference file: {ref}")
            print(name, item["entry"], item["goal"])
    return source


def contract(root, name):
    require(ID.fullmatch(name), "invalid capability id")
    plan = toml(root / "plans" / f"{name}.toml")
    fields(plan, (*PLAN_TEXT, "stage"), ("inputs",))
    require(plan["stage"] in STAGES, "unknown stage")
    files = plan["inputs"]
    require(isinstance(files, list) and all(isinstance(p, str) for p in files)
            and len(files) == len(set(files)), "inputs must be a list of distinct paths")
    if plan["stage"] != "retired":
        for filename in files:
            path = root / filename
            require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root)
                    and path.resolve().relative_to(root).as_posix() == filename,
                    f"expected a plain repository file: {filename}")
    if plan["stage"] in ("candidate", "supported"):
        require(any(f.startswith(("src/", "applications/")) and not f.endswith("/.gitkeep")
                    for f in files),
                "register implementation files in src/ or applications/")
    source = inventory(root)
    if name in source["items"]:
        plan["migration"] = [source["baseline"], source["root"], source["items"][name]]
    path = root / "oracles" / f"{name}.toml"
    if not path.exists():
        require(plan["stage"] in ("research", "retired"), "missing oracle")
        return plan, {}
    oracle = toml(path)
    fields(oracle, (), ("checks",))
    require(isinstance(oracle["checks"], list) and oracle["checks"], "empty oracle")
    checks = {}
    for check in oracle["checks"]:
        fields(check, ("name", "gate", "reference", "unit", "op"), ("limit",))
        key = check["name"]
        require(ID.fullmatch(key) and key not in checks, f"invalid or duplicate check: {key}")
        require(check["gate"] in groups(plan) and check["op"] in OPS and number(check["limit"]),
                f"invalid gate, comparison or threshold: {key}")
        checks[key] = check
    return plan, checks


def groups(plan):
    return GATES + ("compatibility",) if "migration" in plan else GATES


def fingerprint(root, name, plan, checks):
    require(plan["inputs"] and checks, "declare inputs and an oracle before measuring")
    hashes = {}
    for filename in plan["inputs"]:
        path = root / filename
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    # Promotion itself does not change the experiment or invalidate the results.
    spec = {k: v for k, v in plan.items() if k not in ("stage", "decision", "review_at")}
    data = json.dumps([name, spec, checks, hashes], sort_keys=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def evaluate(root, name):
    plan, checks = contract(root, name)
    stage = plan["stage"]
    path = root / "evidence" / f"{name}.json"
    if stage == "retired":
        require(not path.exists(), "archive active evidence before retirement")
        return stage, {}, []
    values = {}
    stale = False
    if path.exists():
        require(not path.is_symlink(), "unexpected evidence symlink")
        record = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
        fields(record, ("revision", "fingerprint", "environment", "artifact"), ("values",))
        require(re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", record["revision"]), "invalid revision")
        require(re.fullmatch(r"[a-f0-9]{64}", record["fingerprint"]), "invalid fingerprint")
        stale = record["fingerprint"] != fingerprint(root, name, plan, checks)
        values = record["values"]
        require(isinstance(values, dict) and values.keys() <= checks.keys(), "unexpected metrics")
        require(all(map(number, values.values())), "expected finite numeric measurements")
    states, detail = {}, []
    for gate in groups(plan):
        required = [k for k, c in checks.items() if c["gate"] == gate]
        failed = []
        for key in required:
            c = checks[key]
            if key in values and not OPS[c["op"]](values[key], c["limit"]):
                failed.append(key)
                if not stale:
                    detail.append(f"{key}: got {values[key]}, expected {c['op']} {c['limit']} {c['unit']}")
        if stale:
            states[gate] = "STALE"
        elif failed:
            states[gate] = "FAIL"
        elif not required or any(k not in values for k in required):
            states[gate] = "NOT_RUN"
        else:
            states[gate] = "PASS"
    return stage, states, detail


def audit(root, target=None, verify=False):
    items = inventory(root, verify)["items"]
    plans = {p.stem for p in (root / "plans").glob("*.toml")}
    print(f"Migration inventory: {len(items)} items, {len(items.keys() - plans)} without plans.")
    for folder, pattern in (("oracles", "*.toml"), ("evidence", "*.json")):
        for p in (root / folder).glob(pattern):
            require(p.stem in plans, f"missing plan for {p.name}")
    if target is not None:
        require(target in plans, f"unknown capability: {target}")
    if not plans:
        print("0 capabilities. Framework only. No numerical or performance results.")
    ok = True
    for name in sorted(plans):
        try:
            stage, states, details = evaluate(root, name)
            print(name, stage, *(f"{g}={s}" for g, s in states.items()))
            for line in details:
                print("  " + line)
            mandatory = {"candidate": GATES[:2], "supported": states}.get(stage, ())
            if any(states[g] != "PASS" for g in mandatory) or (name == target and stage != "supported"):
                print(f"{name}: admission refused", file=sys.stderr)
                ok = False
        except (OSError, ValueError) as error:
            print(f"{name}: {error}", file=sys.stderr)
            ok = False
    return ok


def check_change(root, base):
    require(re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", base), "expected full base commit id")

    def diff(*args):
        result = subprocess.check_output(
            ["git", "diff", "--no-renames", "--name-only", "-z", *args, base, "HEAD", "--"],
            cwd=root)
        return set(result.decode().split("\0")) - {""}

    # Compare the committed and staged objects, independently of local edits.
    empty = subprocess.check_output(["git", "hash-object", "--stdin"], cwd=root, input=b"").decode().strip()
    marker_entries = {f"100644 blob {empty}", f"100644 {empty} 0"}  # tree and index

    def product_files(*args):
        listing = subprocess.check_output(["git", *args], cwd=root)
        files = set()
        for entry in listing.decode().split("\0"):
            if not entry:
                continue
            metadata, path = entry.split("\t", 1)
            if path.endswith("/.gitkeep") and metadata in marker_entries:
                continue
            if path.startswith(PRODUCT):
                files.add(path)
        return files

    changed = diff()
    removed = diff("--diff-filter=D")
    require(not any(p.startswith("plans/") for p in removed), "retain the plan as retired")
    policy = ("oracles/", "tools/", ".github/", "AGENTS.md", "migration.toml")
    product = product_files("ls-tree", "-rz", "HEAD")
    implementation = changed & (product | product_files("ls-tree", "-rz", base))
    require(not (implementation and any(p.startswith(policy) for p in changed)),
            "review policy and implementation in separate changes")
    # Reassess the whole tracked tree, including when only a plan was edited.
    product.update(product_files("ls-files", "--stage", "-z"))
    covered = set()
    for path in (root / "plans").glob("*.toml"):
        plan, _ = contract(root, path.stem)
        if plan["stage"] in ("candidate", "supported"):
            covered.update(plan["inputs"])
    missing = sorted(product - covered)
    require(not missing, "unregistered implementation files: " + ", ".join(missing))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", help="check committed changes against a full Git commit id")
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--require", metavar="ID", help="also require a supported capability")
    action.add_argument("--inventory", action="store_true", help="check pinned Git references and list old capabilities")
    action.add_argument("--fingerprint", metavar="ID", help="identify a measurement input set")
    args = cli.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        if args.base:
            check_change(root, args.base)
        if args.fingerprint is not None:
            print(fingerprint(root, args.fingerprint, *contract(root, args.fingerprint)))
            return 0
        return 0 if audit(root, args.require, args.inventory) else 1
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"gate: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
