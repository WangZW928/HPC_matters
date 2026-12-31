"""Narrow source checks. Size and allocation diagnostics require human review."""
from pathlib import PurePosixPath
import re
import sys

CPP = (".cpp", ".cc", ".cxx", ".cu", ".h", ".hpp", ".cuh")
NONCODE = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'', re.S)
ROUTINE = re.compile(
    r'\b(\w+)\s*\([^;{}]*?\)\s*(?:(?:const|noexcept|override|final)\b\s*)*'
    r'(?::\s*(?:[\w:<>]+\s*(?:\([^;{}]*?\)|\{[^;{}]*\})\s*,?\s*)+)?\{')
HOT = re.compile(r'advance|project|transfer|^(step|evolve|log_step|begin_fixed_trial|start_trial|finish_trial|'
                 r'assemble_rhs|check_compatibility|spread|sample|synchronize|impose|measure|'
                 r'prolong_ghosts|reconstruct|momentum|predict|refresh_trial|fill_physical|fill_velocity)$', re.I)
COLLECTIVE = re.compile(r'\b(?:Bcast|Reduce(?:Real|Int|Long)(?:Sum|Max|Min)|MPI_(?:Allreduce|Bcast|Reduce))\s*\(')
SCAN = re.compile(r'\b(?:finite_state|contains_nan|contains_inf|norm0|sum)\s*\(')


def inspect(path, source):
    if not path.lower().endswith(CPP):
        return
    code = NONCODE.sub(lambda m: "\n"*m[0].count("\n"), source)
    if len(source.splitlines()) > 600:
        print(f"review {path}: over 600 lines", file=sys.stderr)
    if re.search(r"\b(?:bool|enum(?:\s+class)?)\s+\w*experimental\w*", code, re.I):
        raise ValueError(f"{path}: keep experimental switches in experiments/")
    if len(re.findall(r"^\s*bool\s+\w+\s*(?:=|;|\{)", code, re.M)) > 10:
        print(f"review {path}: many boolean declarations", file=sys.stderr)
    for match in ROUTINE.finditer(code):
        name = match[1]
        if name in ("if", "for", "switch", "while", "catch"):
            continue
        depth = 1
        i = match.end()
        for i in range(match.end(), len(code)):
            depth += (code[i] == "{") - (code[i] == "}")
            if depth == 0:
                break
        body = code[match.end():i+1]
        where = f"{path}:{code.count(chr(10),0,match.start())+1} {name}"
        if body.count("\n") > 100:
            print(f"review {where}: over 100 lines", file=sys.stderr)
        if HOT.search(name) or HOT.search(PurePosixPath(path).stem) or "/projection/" in path:
            if re.search(r"\bBoxIterator\b", body):
                raise ValueError(f"{where}: host grid iteration in a hot path")
            if re.search(r"\b(new|DeviceVector|cudaMalloc|malloc|ReduceData)\b", body):
                print(f"review {where}: possible hot allocation", file=sys.stderr)
            if re.search(r"\b(is_finite|streamSynchronizeAll)\s*\(", body):
                print(f"review {where}: scan or device fence", file=sys.stderr)
            if len(SCAN.findall(body)) > 1 or len(COLLECTIVE.findall(body)) > 1:
                print(f"review {where}: repeated scans or collectives", file=sys.stderr)
