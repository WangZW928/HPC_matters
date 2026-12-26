"""Guard the original fixed-cylinder -imm 1/2/3 modes and their restart contracts."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from cylinder_audit import CASES, check, close, run
from face_cli_audit import compare, read
from regular_translation_restart import LIMITS, field


CASE = CASES/"static_cylinder.in"
OPTIONS = dict(projection_scheme="legacy_regular", momentum_scheme="legacy_cn", load_scheme="legacy_faces")
FIELDS = ("Velocity", "Pressure", "Inlet", "Fx", "Fy", "Fz")


def check_faces(chk, tags, mode):
    """Inspect every forced face and both copies of the periodic seam."""
    check(not np.any(field(chk, "Pressure")[0][tags != 0]), "pressure outside regular domain")
    seen = set()
    for d, name in enumerate(("Fx", "Fy", "Fz")):
        axis = 2-d
        left = np.take(tags, np.arange(-1, tags.shape[axis]), axis=axis, mode="wrap")
        right = np.take(tags, np.arange(1+tags.shape[axis]), axis=axis, mode="wrap")
        # Neither outer x/y plane intersects this cylinder.
        values = field(chk, name)[0]
        touched = (left == 1) | (right == 1)
        seen.update(zip(left[touched], right[touched]))
        if mode == 3:
            check(not np.any(values[touched]), "nonzero forced flux "+name)
        elif d == 0:
            for a, b in ((0,1), (1,0), (3,1), (1,3)):
                check(np.any(values[(left == a) & (right == b)]), f"lost {a}/{b} flux")
        inner = values[(left == 3) & (right == 3)]
        check(inner.size and np.all(inner == (.125**2 if d == 0 else 0.)), "changed solid core "+name)
    check(seen == {(0,1), (1,0), (1,1), (3,1), (1,3)}, "incomplete forced-face coverage")
    vel = field(chk, "Velocity")
    check(not np.any(vel[:,tags == 3]) and np.any(vel[:,tags == 1]), "lost forced velocity")


def checkpoint_history(path, rows):
    lines = (path/"Header").read_text().splitlines()
    check(len(lines) == 10, f"{path}: unexpected header length")
    step = int(rows[-1]["step"])
    check(list(map(float, lines[7].split())) == [0.]*13, f"{path}: nonzero static motion")
    check(lines[8] == str(int(step == 0)), f"{path}: wrong CN flag")
    tokens = json.loads(lines[9]).split()
    check(tokens[:2] == ["history-v1", str(step)] and len(tokens) == 27, f"{path}: bad history")
    values = list(map(float, tokens[2:]))
    check(values[:16] == [0.]*16, f"{path}: changed static history")
    for d, axis in enumerate("xyz"):
        def summed(row, key):
            return row[f"pressure_{key}_{axis}"]+row[f"viscous_{key}_{axis}"]
        close(values[16+d], summed(rows[-2], "moment"), 0., f"{path}: previous_moment_{axis}")
        close(values[19+d], summed(rows[-1], "force"), 0., f"{path}: force_{axis}")
        close(values[22+d], summed(rows[-1], "moment"), 0., f"{path}: moment_{axis}")
    return values[16:]


def compare_default(a, b, actual, expected):
    # The driver contract is the exact seven-line prefix. The final line
    # includes reduced forces and moments. Audit each against its own CSV.
    left, right = ((path/"Header").read_bytes().splitlines(True) for path in (a,b))
    for i, name in enumerate(("format", "surface", "x grid", "y grid", "z grid", "flow", "model")):
        check(left[i] == right[i], f"{name} signature changed: {left[i]!r} vs {right[i]!r}")
    first = checkpoint_history(a, actual)
    second = checkpoint_history(b, expected)
    labels = [f"{key}_{axis}" for key in ("previous_moment", "force", "moment") for axis in "xyz"]
    for label, x, y in zip(labels, first, second):
        if x != y:
            print("reduction difference", label, x, y, x-y)
        # Same 160 exposed faces. Allow only summation roundoff.
        close(x, y, 64*np.finfo(float).eps*160*max(1.,abs(x),abs(y)), label)


def compare_checkpoint(a, b):
    for key in FIELDS:
        delta = np.max(np.abs(field(a,key)-field(b,key)))
        check(delta <= LIMITS[key], f"{key} restart mismatch {delta}")


def audit(command, work, before=None):
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "mesh")

    def solve(name, mode, steps, *, start=None, error=None, exe=None, plot=False, **extra):
        opts = dict(OPTIONS, output=name+".csv", steps=steps, checkpoint=name+".chk", max_grid_size=16)
        if mode is not None:
            opts["legacy_imm"] = mode
        if plot:
            opts.update(plot_interval=1, plot_dir=name+".plt")
        if start:
            opts.update(restart=start+".chk", max_grid_size=8)
        opts.update(extra)
        cmd = (exe or command)+[str(CASE)]+[f"ibm.{k}={v}" for k, v in opts.items()]
        run(cmd, work, name, error)
        if error:
            check(not (work/opts["checkpoint"]).exists(), "checkpoint after failure "+name)
            return
        header = (work/opts["checkpoint"]/"Header").read_text().splitlines()
        expected = "" if mode in (1, None) else f" legacy-imm-v1 {mode}"
        check(header[5].endswith(" legacy-regular-v1 uniform"+expected), "wrong mode signature")
        first = 0
        if start:
            stored = (work/opts["restart"]/"Header").read_text().splitlines()
            first = int(json.loads(stored[9]).split()[1])+1
        return read(work/opts["output"], first, steps, True)

    for m in (1,2,3):
        name = f"m{m}"
        baseline = solve(name, m, 4, plot=True)
        for step, row in enumerate(baseline):
            close(row["regular_selected_area"], 2.5 if m == 3 else 1.25, 0., "selected area")
            close(row["regular_corrected_flux"], 0., 1.e-12, "IBM interface")
            close(row["regular_net"], 0., 1.e-12, "regular-domain balance")
            close(row["outlet_flux"], 2., 1.e-12, "outlet flow")
            close(row["inlet_flux"], 2., 1.e-12, "inlet flow")
            check(row["regular_projected"] == int(step > 0), "incorrect startup")
            check(row["regular_rejected_stencils"] == (0 if step else 32), "changed stencil")
            check(row["wall_flux_error"] == 0 if m == 3 else row["wall_flux_error"] > .001,
                  "wrong forced-solid flux")
            if step:
                check(row["divergence"] <= 1.e-10 and row["momentum_residual"] <= 1.e-12,
                      "failed nonlinear or projection solve")
        tags = field(work/(name+".plt/plt00000/Level_0"), "Cell")[4]
        check_faces(work/(name+".chk"), tags, m)
        for n in (0, 2):
            prefix = name+f"-{n}"
            suffix = prefix+"-restored"
            early = solve(prefix, m, n)
            check_faces(work/(prefix+".chk"), tags, m)
            later = solve(suffix, m, 4, start=prefix)
            compare(baseline, early+later)
            compare_checkpoint(work/(name+".chk"), work/(suffix+".chk"))
        solve(name+"-cross", (m%3)+1, 4, start=name+"-2", error="incompatible format")
        if m == 1:
            implicit = solve("implicit", None, 4)
            compare(baseline, implicit)
            compare_default(work/"m1.chk", work/"implicit.chk", baseline, implicit)
            compare_checkpoint(work/"m1.chk", work/"implicit.chk")
            compare(solve("from-default", 1, 5, start="implicit"), solve("from-one", None, 5, start="m1"))
            compare_checkpoint(work/"from-default.chk", work/"from-one.chk")
            if before:
                old = solve("previous-2", None, 2, exe=before)
                resumed = solve("current", 1, 4, start="previous-2")
                compare(baseline, old+resumed)
                compare_checkpoint(work/"m1.chk", work/"current.chk")
                compare(baseline[3:], solve("backward", None, 4, start="m1-2", exe=before))
    for value in (0,4):
        solve("invalid"+str(value), value, 0, error="legacy_imm requires 1, 2 or 3")
    solve("vector", "2 3", 0, error="one value for ibm.legacy_imm")
    solve("fluid", 1, 0, error="legacy_imm requires ibm.projection_scheme", projection_scheme="fluid")
    solve("explicit", 2, 0, error="legacy_imm 2/3 requires", momentum_scheme="explicit")
    solve("projected", 3, 0, error="legacy_imm 2/3 requires", regular_start="projected")
    solve("refresh", 2, 0, error="legacy_imm 2/3 requires", regular_refresh=1)
    solve("moving", 3, 0, error="legacy_imm 2/3 requires", fsi=1, dgf="1 0 0", red_vel=2,
          mu_s=.01, damp=.1, regular_translation="moving_wall")
    # Streamwise offset breaks the interface cancellation of the centered cylinder.
    solve("unbalanced", 2, 1, error="Incompatible regular pressure RHS", offset=".002 0 0")
    rejected, = read(work/"unbalanced.csv", 0, 0, True)
    check(abs(rejected["regular_raw_flux"]) > 1.e-8, "missing asymmetric interface imbalance")
    print("VERIFIED_LEGACY_IMM_RESTART", "old driver paired" if before else "current driver")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--work-root", required=True, type=Path)
    parser.add_argument("--ranks", default=1, type=int)
    args = parser.parse_args()
    check(args.ranks > 0, "invalid rank count")
    prefix = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as tmp:
        audit(prefix+[str(args.exe.resolve())], Path(tmp),
              prefix+[str(args.before.resolve())] if args.before else None)
