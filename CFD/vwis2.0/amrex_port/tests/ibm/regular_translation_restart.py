"""Check full precision moving-wall and diagnostic FSI restart across CPU, MPI and CUDA."""

import argparse
import json
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

from cylinder_audit import CASES, INTEGER_COLUMNS, NX, NY, NZ, check, close, run
from face_cli_audit import read
from fsi_audit import DAMP, MU, R, TOL
from native_fsi_compare import scaled_force
from regular_fsi_audit import verify


# Compare binary64 field values directly, without pressure shifts, decimal
# rounding or normalization by the magnitude of an impulsive startup load.
LIMITS = {"Velocity": 2.e-10, "Pressure": 2.e-8, "Inlet": 2.e-10,
          "Fx": 2.e-11, "Fy": 2.e-11, "Fz": 2.e-11, "tags": 0., "div": 3.e-9,
          "structure": 2.e-12, "loads": 1.e-8, "scaled_force": 1.e-8, "budget": 2.e-10}
STAGGER = {"Fx": (1, 0, 0), "Fy": (0, 1, 0), "Fz": (0, 0, 1)}
# VisMF writes FAB payloads in component, z, y, x order. Shared normal
# faces appear in two neighboring FABs. Inlet starts at index -1.
VECTOR = r"\((-?\d+),(-?\d+),(-?\d+)\)"
BOX = re.compile(r"\("+VECTOR+" "+VECTOR+" "+VECTOR+r"\) (\d+)$")


def field(path, name, *, grid=None, max_width=None, cell_components=6):
    """Read all native binary64 FABs, including nonzero origins and overlapping faces."""
    stagger = STAGGER.get(name, (0, 0, 0))
    components = {"Cell": cell_components, "Velocity": 3, "Inlet": 3}.get(name, 1)
    origin = (-1, 0, 0) if name == "Inlet" else (0, 0, 0)
    nx, ny, nz = grid if grid is not None else (NX, NY, NZ)
    shape = (1, ny, nz) if name == "Inlet" else tuple(v+s for v, s in zip((nx, ny, nz), stagger))
    largest_width = 0
    result = np.full((components, *shape[::-1]), np.nan)
    records = re.findall(r"FabOnDisk:\s+(\S+)\s+(\d+)", (path/(name+"_H")).read_text())
    check(records, f"{path}: missing {name} FABs")
    for file, offset in records:
        with (path/file).open("rb") as stream:
            stream.seek(int(offset))
            header = stream.readline().decode("ascii").strip()
            match = BOX.search(header)
            check(header.startswith("FAB ") and "8 7 6 5 4 3 2 1" in header and match,
                  f"{path}: unsupported {name} FAB {header}")
            data = tuple(map(int, match.groups()))
            check(data[6:9] == stagger and data[9] == components, f"{path}: wrong {name} layout")
            limits = [slice(a-o, b-o+1) for a, b, o in zip(data[:3], data[3:6], origin)]
            check(all(0 <= s.start < s.stop <= n for s, n in zip(limits, shape)),
                  f"{path}: invalid {name} bounds")
            width = max(s.stop-s.start-extra for s, extra in zip(limits, stagger))
            largest_width = max(largest_width, width)
            block = result[(slice(None), *limits[::-1])]
            values = np.fromfile(stream, dtype="<f8", count=block.size).reshape(block.shape)
        check(np.isfinite(values).all(), f"{path}: nonfinite {name} FAB")
        old = np.isfinite(block)
        check(not old.all() and (not old.any() or
              (name in STAGGER and np.array_equal(values[old], block[old]))),
              f"{path}: unexpected overlap or inconsistent {name} faces")
        block[:] = values
    if max_width is not None:
        check(largest_width == max_width, f"{path}: {name} maximum box width {largest_width}, expected {max_width}")
    check(np.isfinite(result).all(), f"{path}: incomplete {name} field")
    if name == "Fz":
        check(np.array_equal(result[:, 0], result[:, -1]), f"{path}: z seam differs")
    return result


def moment(row, quantity="moment"):
    return [row[f"pressure_{quantity}_{d}"]+row[f"viscous_{quantity}_{d}"] for d in "xyz"]


def state(row):
    return [row["position_x"], row["position_y"], row["position_z"]-.25,
            row["velocity_x"], row["velocity_y"], row["velocity_z"], row["fsi_angle"], row["fsi_omega"]]


def check_header(path, history, n, mode, strong):
    lines = (path/"Header").read_text().splitlines()
    marker = "regular-"+mode.replace("_", "-")+"-v1"
    check(len(lines) == 10 and lines[0].startswith("avwis-ibm-checkpoint-v1 ") and
          marker in lines[5] and "legacy-cn-v1" in lines[5] and lines[-2] == str(int(n == 0)),
          f"{path}: wrong mode or CN startup flag")
    row, previous = history[n], history[max(0, n-1)]
    motion = list(map(float, lines[-3].split()))
    check(len(motion) == 13 and motion[:6] == state(row)[:6] and motion[9:] == [0.]*4,
          f"{path}: accepted pose differs from flow output")
    payload = lines[-1].strip('"').split()
    check(payload[:2] == ["history-v2", str(n)], f"{path}: wrong history step or format")
    # Weak mode commits the previous load's moment, strong mode the
    # converged current one. Initialization has no preceding moment.
    prior = moment(row if strong else previous) if n else [0.]*3
    expected = (state(row)+state(previous)+prior+moment(row, "force")+moment(row)+
                [row["fsi_area_"+d] for d in "xyz"])
    check(list(map(float, payload[2:])) == expected,
          f"{path}: structure histories, previous moment, body load or projected area differ")


def compare_rows(expected, actual, maxima):
    check(len(expected) == len(actual), "accepted step count changed")
    exact = INTEGER_COLUMNS | {"fsi_iterations", "regular_projected", "regular_native_replay",
                               "regular_rejected_stencils", "momentum_iterations"}
    for n, (a, b) in enumerate(zip(expected, actual)):
        check(a.keys() == b.keys(), "restart columns changed")
        for key, x in a.items():
            if key == "projection_iterations":
                continue  # Krylov reductions depend on execution order.
            if key in exact or key.startswith("fsi_area_"):
                close(b[key], x, 0., key)
                continue
            if key.startswith(("position_", "velocity_", "fsi_")):
                group = "structure"
            elif "force" in key or "moment" in key or key in ("Cd", "Cl"):
                group = "loads"
            else:
                group = "budget"
            maxima[group] = max(maxima[group], abs(b[key]-x))
            close(b[key], x, LIMITS[group], f"step {n} {key}")
        delta = abs(scaled_force(a)-scaled_force(b))
        maxima["scaled_force"] = max(maxima["scaled_force"], delta)
        check(delta <= LIMITS["scaled_force"], f"step {n} scaled force changed by {delta}")


def case(work, commands, mode, strong):
    opts = dict(fsi=1, dgf="1 0 0", red_vel=R, mu_s=MU, damp=DAMP, str=24 if strong else 1,
                str_tol=TOL, relaxation=.7, aitken=1, legacy_force_scaling=1,
                load_scheme="legacy_faces", projection_scheme="legacy_regular",
                momentum_scheme="legacy_cn", regular_translation=mode)
    work.mkdir()
    opts["surface"] = str(work.parent/"cylinder.ucd")

    def solve(label, backend, grid, first, last, restart=None):
        inputs = dict(opts, steps=last, max_grid_size=grid, output=label+".csv",
                      checkpoint=label+".chk", plot_interval=1, plot_dir=label+".plt")
        if restart:
            inputs["restart"] = restart+".chk"
        run(commands[backend]+[str(CASES/"static_cylinder.in")]+
            [f"ibm.{k}={v}" for k, v in inputs.items()], work, label)
        return read(work/inputs["output"], first, last, True)

    cpu = solve("continuous", "cpu", 64, 0, 4)
    reference = {0: "start", 2: "second", 4: "continuous"}
    ref0 = solve("start", "cpu", 64, 0, 0)
    ref2 = solve("second", "cpu", 64, 0, 2)
    chain = solve("seed", "cpu", 16, 0, 0)
    chain += solve("parallel", "mpi", 8, 1, 2, "seed")
    chain += solve("device", "cuda", 12, 3, 4, "parallel")
    maxima = dict.fromkeys(LIMITS, 0.)
    for rows in (cpu, chain):
        verify(rows, strong=strong, replay=(mode == "native_replay"))
    compare_rows(cpu[:1], ref0, maxima)
    compare_rows(cpu[:3], ref2, maxima)
    compare_rows(cpu, chain, maxima)

    def compare(name, expected, actual):
        delta = float(np.max(np.abs(expected-actual)))
        maxima[name] = max(maxima[name], delta)
        check(delta <= LIMITS[name], f"{work.name} level {n} {name} max error {delta}")

    def plot(label, level):
        return field(work/(label+".plt")/f"plt{level:05d}"/"Level_0", "Cell")

    # Use the preceding accepted valid cells to reconstruct the old-time
    # inlet independently. It cannot be recovered from just the current step.
    previous = None
    for n, label in enumerate(("seed", "parallel", "parallel", "device", "device")):
        baseline = plot("continuous", n)
        result = plot(label, n)
        for name, key in (("Velocity", slice(3)), ("Pressure", 3), ("tags", 4), ("div", 5)):
            compare(name, baseline[key], result[key])
        if n in reference:
            ref = work/(reference[n]+".chk")
            chk = work/(label+".chk")
            check_header(ref, cpu, n, mode, strong)
            check_header(chk, chain, n, mode, strong)
            for name in ("Velocity", "Pressure", "Fx", "Fy", "Fz", "Inlet"):
                value = field(chk, name)
                compare(name, field(ref, name), value)
                if name == "Velocity":
                    check(np.array_equal(value, result[:3]), f"{chk}: accepted velocity differs from plot")
                elif name == "Pressure":
                    check(np.array_equal(value, result[3:4]), f"{chk}: accepted pressure differs from plot")
                elif name == "Inlet":
                    uniform = np.zeros_like(value)
                    uniform[0] = 1.
                    expected = uniform if not n else 2*uniform-previous[:3, :, :, 0:1]
                    check(np.array_equal(value, expected), f"{chk}: wrong reflected inlet history")
                    if n:
                        check(np.max(np.abs(value-uniform)) > 1.e-6, f"{chk}: trivial inlet test")
        previous = result
    print(work.name, "max absolute error", maxima, flush=True)
    return maxima


def audit(args, work):
    commands = {"cpu": [str(args.cpu.resolve())],
                "mpi": ["mpiexec", "-n", str(args.ranks), str(args.mpi.resolve())],
                "cuda": [str(args.cuda.resolve())]}
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "mesh")
    report = dict(commands=commands, limits=LIMITS, stages=["cpu@0:16", "mpi@2:8", "cuda@4:12"])
    for mode, strong in (("moving_wall", False), ("moving_wall", True), ("native_replay", False)):
        label = mode+("_strong" if strong else "_weak")
        report[label] = case(work/label, commands, mode, strong)
    (work/"restart.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "mpi", "cuda"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=4)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--work", type=Path, help="new directory for checkpoints, plots, CSV and error report")
    target.add_argument("--work-root", type=Path, help="parent of an automatically removed directory")
    args = parser.parse_args()
    if args.ranks < 2:
        parser.error("at least two MPI ranks required")
    if args.work:
        args.work.resolve().mkdir(parents=True)
        audit(args, args.work.resolve())
    else:
        with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as directory:
            audit(args, Path(directory))
