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

if __package__:
    from . import arch_guard
    from .snapshot import Tree, git
else:
    import arch_guard
    from snapshot import Tree, git

GATES = ("implementation", "verification", "validation", "performance")
STAGES = ("research", "candidate", "supported", "retired")
OPS = {"<=": operator.le, ">=": operator.ge, "==": operator.eq}
PLAN_TEXT = ("question", "scope", "baseline", "reuse", "non_goals",
             "budget", "promote_if", "stop_if", "review_at", "decision")
ID = re.compile(r"[a-z][a-z0-9_-]*")
POLICY = ("oracles/", "tools/", "tests/", ".github/", "AGENTS.md", "migration.toml")
# These candidates are remeasured by tools/regress.py on every change.
LIVE = {"startup", "mesh_state", "boundary"}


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


def toml(path, tree=None):
    if tree:
        return tomllib.loads(tree.read(path.relative_to(tree.root).as_posix()).decode())
    require(not path.is_symlink(), f"unexpected symlink: {path}")
    return tomllib.loads(path.read_text(encoding="utf-8"))


def inventory(root, verify=False, tree=None):
    source = toml(root / "migration.toml", tree)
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


def contract(root, name, tree=None):
    require(ID.fullmatch(name), "invalid capability id")
    plan = toml(root / "plans" / f"{name}.toml", tree)
    fields(plan, (*PLAN_TEXT, "stage"), ("inputs",))
    require(plan["stage"] in STAGES, "unknown stage")
    files = plan["inputs"]
    require(isinstance(files, list) and all(isinstance(p, str) for p in files)
            and len(files) == len(set(files)), "inputs must be a list of distinct paths")
    if "@core" in files:
        manifest = "plans/inputs/core.toml"
        shared = toml(root / manifest, tree)
        fields(shared, (), ("inputs",))
        common = shared["inputs"]
        require(isinstance(common, list) and common and all(isinstance(p, str) for p in common),
                "invalid shared inputs")
        files = plan["inputs"] = [manifest, *common, *(p for p in files if p != "@core")]
        require(len(files) == len(set(files)), "duplicate shared input")
    if plan["stage"] != "retired":
        for filename in files:
            if tree:
                require(tree.plain(filename), f"missing or non-regular input: {filename}")
                continue
            path = root / filename
            require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root)
                    and path.resolve().relative_to(root).as_posix() == filename,
                    f"expected a plain repository file: {filename}")
    if plan["stage"] in ("candidate", "supported"):
        require(any(f.startswith(("src/", "applications/")) and not f.endswith("/.gitkeep")
                    for f in files),
                "register implementation files in src/ or applications/")
    source = inventory(root, tree=tree)
    if name in source["items"]:
        plan["migration"] = [source["baseline"], source["root"], source["items"][name]]
    path = root / "oracles" / f"{name}.toml"
    exists = f"oracles/{name}.toml" in tree.entries if tree else path.exists()
    if not exists:
        require(plan["stage"] in ("research", "retired"), "missing oracle")
        return plan, {}
    oracle = toml(path, tree)
    backends = oracle.pop("backends", None)
    require(backends in (None, ["serial", "mpi"], ["serial", "mpi", "cuda"]),
            "invalid backend matrix")
    prefixes = [backend + "_" for backend in backends] if backends else [""]
    fields(oracle, (), ("checks",))
    require(isinstance(oracle["checks"], list) and oracle["checks"], "empty oracle")
    checks = {}
    for check in oracle["checks"]:
        if "signed" in check:
            require(check["signed"] is True, "signed must be true when specified")
        extra = ("limit", "signed") if "signed" in check else ("limit",)
        fields(check, ("name", "gate", "reference", "unit", "op"), extra)
        key = check["name"]
        require(ID.fullmatch(key), f"invalid or duplicate check: {key}")
        require(check["gate"] in groups(plan) and check["op"] in OPS and number(check["limit"]),
                f"invalid gate, comparison or threshold: {key}")
        for prefix in prefixes:
            require(prefix + key not in checks, f"duplicate check: {key}")
            checks[prefix + key] = dict(check, name=prefix + key)
    return plan, checks


def groups(plan):
    return GATES + ("compatibility",) if "migration" in plan else GATES


def fingerprint(root, name, plan, checks, tree=None):
    require(plan["inputs"] and checks, "declare inputs and an oracle before measuring")
    hashes = {}
    for filename in plan["inputs"]:
        path = root / filename
        hashes[filename] = hashlib.sha256(tree.read(filename) if tree else path.read_bytes()).hexdigest()
    # Promotion itself does not change the experiment or invalidate the results.
    spec = {k: v for k, v in plan.items() if k not in ("stage", "decision", "review_at")}
    data = json.dumps([name, spec, checks, hashes], sort_keys=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def verify_record(root, name, record):
    revision = record["revision"]
    require(re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", revision), "invalid revision")
    kind = subprocess.run(["git", "cat-file", "-t", revision], cwd=root, capture_output=True)
    require(kind.returncode == 0 and kind.stdout.strip() == b"commit", "expected an existing commit")
    require(git(root, "rev-parse", "--verify", revision).decode().strip() == revision,
            "expected full commit id")
    require(subprocess.run(["git", "merge-base", "--is-ancestor", revision, "HEAD"],
                           cwd=root).returncode == 0, "revision outside current history")
    tree = Tree(root, revision)
    measured = contract(root, name, tree)
    require(fingerprint(root, name, *measured, tree) == record["fingerprint"],
            "fingerprint does not match measured revision")


def check_iteration_growth(checks, values):
    # A sweep must provide both raw counts. Derive the comparison instead
    # of trusting a reported ratio. Its bound belongs to the specific oracle.
    prefixes = [p for p in ("", "serial_", "mpi_", "cuda_")
                if any(p + k in checks for k in ("iterations_32", "iterations_64", "iteration_growth"))]
    require(prefixes in ([""], ["serial_", "mpi_"], ["serial_", "mpi_", "cuda_"]),
            "register the full pressure refinement budget before promotion")
    for prefix in prefixes:
        small, large = prefix+"iterations_32", prefix+"iterations_64"
        for key in (small, large):
            require(key in checks and type(values.get(key)) is int and values[key] > 0,
                    "projection requires measured iterations_32 and iterations_64")
        growth = prefix+"iteration_growth"
        spec = checks.get(growth, {})
        require(spec.get("gate") == "verification" and spec.get("op") == "<=",
                "register the pressure refinement budget before promotion")
        values[growth] = values[large] / values[small]


def daily_checks(checks):
    return {k: c for k, c in checks.items() if c["gate"] in GATES[:2]}


def evaluate(root, name, runs=None, tree=None):
    plan, checks = contract(root, name, tree)
    stage = plan["stage"]
    path = root / "evidence" / f"{name}.json"
    relative = f"evidence/{name}.json"
    exists = relative in tree.entries if tree else path.exists()
    if stage == "retired":
        require(not exists, "archive active evidence before retirement")
        return stage, {}, []
    values = {}
    stale = False
    live = name in LIVE and stage == "candidate"
    if live:
        require(not exists, "live candidates use CTest, not a checked-in result")
        if runs is not None:
            require(name in runs and runs[name].keys() == daily_checks(checks).keys(),
                    f"incomplete live metrics for {name}")
            values = runs[name]
            require(all(map(number, values.values())), "invalid live measurements")
    elif exists:
        require(tree or not path.is_symlink(), "unexpected evidence symlink")
        data = tree.read(relative) if tree else path.read_bytes()
        record = json.loads(data, object_pairs_hook=unique_keys)
        fields(record, ("revision", "fingerprint", "environment", "artifact"), ("values",))
        verify_record(root, name, record)
        require(re.fullmatch(r"[a-f0-9]{64}", record["fingerprint"]), "invalid fingerprint")
        stale = record["fingerprint"] != fingerprint(root, name, plan, checks, tree)
        values = record["values"]
        require(isinstance(values, dict) and values.keys() <= checks.keys(), "unexpected metrics")
        require(all(map(number, values.values())), "expected finite numeric measurements")
    require(all(v >= 0 or checks[k].get("signed") for k, v in values.items()),
            "negative measurement without signed declaration")
    if name == "projection" and stage in ("candidate", "supported"):
        check_iteration_growth(checks, values)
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
        if live and runs is None and required and gate in GATES[:2]:
            states[gate] = "PENDING"
        elif stale:
            states[gate] = "STALE"
        elif failed:
            states[gate] = "FAIL"
        elif not required or any(k not in values for k in required):
            states[gate] = "NOT_RUN"
        else:
            states[gate] = "PASS"
    return stage, states, detail


def audit(root, target=None, verify=False, runs=None, tree=None):
    def names(folder, suffix):
        if tree:
            return {Path(p).stem for p in tree.entries
                    if Path(p).parent.as_posix() == folder and p.endswith(suffix)}
        return {p.stem for p in (root / folder).glob("*"+suffix)}

    items = inventory(root, verify, tree)["items"]
    plans = names("plans", ".toml")
    print(f"Migration inventory: {len(items)} items, {len(items.keys() - plans)} without plans.")
    for folder, suffix in (("oracles", ".toml"), ("evidence", ".json")):
        for key in names(folder, suffix):
            require(key in plans, f"missing plan for {key}")
    if target is not None:
        require(target in plans, f"unknown capability: {target}")
    if not plans:
        print("0 capabilities. Framework only. No numerical or performance results.")
    ok = True
    for name in sorted(plans):
        try:
            stage, states, details = evaluate(root, name, runs, tree)
            print(name, stage, *(f"{g}={s}" for g, s in states.items()))
            for line in details:
                print("  " + line)
            mandatory = {"candidate": GATES[:2], "supported": states}.get(stage, ())
            expected = "PENDING" if name in LIVE and stage == "candidate" and runs is None else "PASS"
            if any(states[g] != expected for g in mandatory) or (name == target and stage != "supported"):
                print(f"{name}: admission refused", file=sys.stderr)
                ok = False
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(f"{name}: {error}", file=sys.stderr)
            ok = False
    return ok


def coverage(tree):
    covered = set()
    for path in tree.entries:
        if not re.fullmatch(r"plans/[^/]+[.]toml", path):
            continue
        plan, checks = contract(tree.root, Path(path).stem, tree)
        registered = plan["stage"] in ("candidate", "supported")
        if plan["stage"] == "research":
            gates = {c["gate"] for c in checks.values()}
            registered = (set(GATES[:2]) <= gates and
                          any(p.startswith("tests/") and not p.endswith("/.gitkeep")
                              for p in plan["inputs"]))
        if registered:
            covered.update(plan["inputs"])
    products = tree.products()
    missing = sorted(products - covered)
    require(not missing, "unregistered implementation files: " + ", ".join(missing))
    for path in sorted(products):
        if path.lower().endswith(arch_guard.CPP):
            arch_guard.inspect(path, tree.read(path).decode())


def boundary(old, new):
    changed = {p for p in old.entries.keys() | new.entries.keys()
               if old.entries.get(p) != new.entries.get(p)}
    require(not any(p.startswith("plans/") and p not in new.entries for p in changed),
            "retain the plan as retired")
    return bool(changed & (old.products() | new.products())), any(p.startswith(POLICY) for p in changed)


def check_change(root, base):
    # Resolve names locally, freeze both trees. An unstaged plan cannot cover a
    # staged file, nor can restoring a file in the index hide a change in HEAD.
    require(base and base.strip("0"), "empty base: select a trusted bootstrap commit")
    start = git(root, "rev-parse", "--verify", "--end-of-options", base+"^{commit}").decode().strip()
    head = Tree(root, "HEAD")
    index = Tree(root, git(root, "write-tree").decode().strip())
    committed = boundary(Tree(root, start), head)
    staged = boundary(head, index)
    require(not ((committed[0] or staged[0]) and (committed[1] or staged[1])),
            "review policy and implementation in separate changes")
    coverage(head)
    if head.entries != index.entries:
        coverage(index)
    return index


def check_initial_push(root, anchor):
    # dev has an independent history. Check each new commit since the last
    # audited pre-policy tree, including the first commit of the new rules.
    require(subprocess.run(["git", "merge-base", "--is-ancestor", anchor, "HEAD"],
                           cwd=root).returncode == 0, "unknown initial push history")
    commits = git(root, "rev-list", "--reverse", "--topo-order", "--parents",
                  anchor+"..HEAD").decode().splitlines()
    require(commits, "initial push must extend the reviewed baseline")
    for row in commits:
        revision, *parents = row.split()
        require(parents, "unrelated root in initial push")
        new = Tree(root, revision)
        require(not all(boundary(Tree(root, parents[0]), new)),
                f"mixed policy and implementation at {revision}")
        coverage(new)
    return Tree(root, "HEAD")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    bases = cli.add_mutually_exclusive_group()
    bases.add_argument("--base", help="check committed and staged changes against a Git commit")
    bases.add_argument("--initial-from", help="check first push from a reviewed lineage")
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--require", metavar="ID", help="also require a supported capability")
    action.add_argument("--inventory", action="store_true", help="check pinned Git references and list old capabilities")
    action.add_argument("--fingerprint", metavar="ID", help="identify a measurement input set")
    args = cli.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        tree = None
        if args.initial_from is not None:
            tree = check_initial_push(root, args.initial_from)
        if args.base is not None:
            tree = check_change(root, args.base)
        if args.fingerprint is not None:
            print(fingerprint(root, args.fingerprint, *contract(root, args.fingerprint, tree), tree))
            return 0
        return 0 if audit(root, args.require, args.inventory, tree=tree) else 1
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"gate: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
