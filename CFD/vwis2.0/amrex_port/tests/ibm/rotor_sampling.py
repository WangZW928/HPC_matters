"""Audit rotor load sampling offsets on identical prescribed-motion trajectories."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from rotor_budget import CASES, TOL, close, read_state, require
from rotor_feedback import PREFIX
from rotor_surface_split import DEFAULT_OFFSET, analyze, header, load_row


OFFSETS = (1., DEFAULT_OFFSET, 2.)
STEPS = range(3)
FIELDS = ("tags", "face_flux_x", "face_flux_y", "face_flux_z", "pressure", "velocity")


def run(command, work, label):
    log = work / f"{label}.log"
    with log.open("x") as stream:
        result = subprocess.run(command, cwd=work, stdout=stream, stderr=subprocess.STDOUT, timeout=240)
    return result.returncode, log


def flattened_state(work, step, grid):
    tags, flux, pressure, velocity = read_state(work, step, grid)
    return tags, *flux, pressure, velocity


def compare_loads(trial, expected, label):
    for key in ("moments", "work"):
        for component, value in expected[key].items():
            close(trial[key][component], value, f"{label}: {key}.{component}")
    close(trial["tangent_slip_proxy_rms"], expected["tangent_slip_proxy_rms"], f"{label}: tangent RMS")
    for got, want in zip(trial["blades"], expected["blades"]):
        require(got["blade"] == want["blade"], f"{label}: blade order")
        for key in ("moments", "work"):
            for component, value in want[key].items():
                close(got[key][component], value, f"{label}: blade {want['blade']} {key}.{component}")
        for key in ("wetted_area", "tangent_slip_proxy_rms"):
            close(got[key], want[key], f"{label}: blade {want['blade']} {key}")


def audit(args, root):
    width = args.width
    grid = width, width*8//9, width*8//9
    command = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    command += [str(args.exe.resolve()), str(CASES / "rotor.in"),
                f"ibm.n_cell={grid[0]} {grid[1]} {grid[2]}",
                "ibm.rotor_reaction=1", "ibm.plot_interval=1"]

    reference = root / "rotor.ucd"
    subprocess.run([sys.executable, "-B", str(CASES / "make_rotor.py"), reference.name],
                   cwd=root, check=True)
    directories = {}
    reports = {}
    for offset in OFFSETS:
        work = root / f"offset-{offset:g}"
        work.mkdir()
        (work / reference.name).write_bytes(reference.read_bytes())
        directories[offset] = work
        for step in STEPS:
            label = f"step-{step:04d}"
            options = [f"ibm.load_offset={offset:g}", f"ibm.steps={step}", f"ibm.output={label}.csv",
                       f"ibm.checkpoint={label}.chk", f"ibm.plot_dir={label}.plt"]
            if step:
                options.append(f"ibm.restart=step-{step-1:04d}.chk")
            code, log = run(command + options, work, label)
            require(code == 0, f"offset {offset:g}, {label}: solver exited with {code}. See {log}")
        # Only the reference trajectory needs all offline recalculations.
        reports[offset] = analyze(work, [(1, 2)], OFFSETS if offset == DEFAULT_OFFSET else ())
        require(reports[offset]["load_offset"] == offset, f"offset {offset:g}: checkpoint signature differs")

    baseline = directories[DEFAULT_OFFSET]
    dt = reports[DEFAULT_OFFSET]["dt"]
    contracts = {offset: header(work, 0)[:7] for offset, work in directories.items()}
    field_errors = dict.fromkeys(FIELDS, 0.)
    reaction_errors = {}
    for step in STEPS:
        reference_state = flattened_state(baseline, step, grid)
        reference_row = load_row(baseline, step, contracts[DEFAULT_OFFSET], dt)
        close(reference_row["rotor_omega"], .5, f"step {step}: prescribed speed")
        require(reference_row[PREFIX + "recorded"] == int(step > 0), f"step {step}: reaction recording flag")
        reaction_keys = [key for key in reference_row if key.startswith(PREFIX)]
        for offset in OFFSETS:
            if offset == DEFAULT_OFFSET:
                continue
            work = directories[offset]
            state = flattened_state(work, step, grid)
            label = f"offset {offset:g}, step {step}"
            for key, value, expected in zip(FIELDS, state, reference_state):
                if key == "tags":
                    np.testing.assert_array_equal(value, expected, err_msg=f"{label}: {key}")
                else:
                    np.testing.assert_allclose(value, expected, rtol=TOL, atol=TOL, equal_nan=False,
                                               err_msg=f"{label}: {key}")
                field_errors[key] = max(field_errors[key], float(np.max(np.abs(value-expected))))
            row = load_row(work, step, contracts[offset], dt)
            for key in ("rotor_angle", "rotor_omega", *reaction_keys):
                close(row[key], reference_row[key], f"{label}: {key}")
            for key in reaction_keys:
                reaction_errors[key] = max(reaction_errors.get(key, 0.), abs(row[key]-reference_row[key]))

    for trial in reports[DEFAULT_OFFSET]["offset_sweep"]:
        offset = trial["load_offset"]
        window, expected = trial["windows"][0], reports[offset]["windows"][0]
        compare_loads(window, expected, f"offset {offset:g}, window")
        for got, want in zip(window["steps"], expected["steps"]):
            require(got["step"] == want["step"], "offline and solver step sequences differ")
            compare_loads(got, want, f"offset {offset:g}, step {want['step']}")

    rejected = {}
    scenarios = (
        ("restart-offset", ["ibm.load_offset=2", "ibm.steps=1", "ibm.restart=step-0000.chk"],
         "incompatible format, geometry, surface or configuration"),
        ("below-range", ["ibm.load_offset=0.999", "ibm.steps=0"], "ibm.load_offset must be finite and in [1, 2]"),
        ("above-range", ["ibm.load_offset=2.001", "ibm.steps=0"], "ibm.load_offset must be finite and in [1, 2]"),
    )
    for label, options, diagnostic in scenarios:
        outputs = [f"ibm.output={label}.csv", f"ibm.plot_dir={label}.plt", f"ibm.checkpoint={label}.chk"]
        code, log = run(command + options + outputs, baseline, label)
        require(code != 0 and diagnostic in log.read_text(errors="replace"), f"{label}: see {log}")
        for suffix in ("csv", "plt", "chk"):
            require(not (baseline / f"{label}.{suffix}").exists(),
                    f"{label}: rejected run published {suffix} output")
        rejected[label] = diagnostic

    return dict(status="PASS", work=str(root), ranks=args.ranks, grid=grid, max_field_error=field_errors,
                max_reaction_error=reaction_errors, rejected=rejected, reports=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--ranks", type=int, choices=(1, 4), default=1)
    parser.add_argument("--width", type=int, choices=(36, 54, 72), default=36)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--work", type=Path, help="new directory for checkpoints and reports")
    target.add_argument("--work-root", type=Path, help="parent for a new retained audit directory")
    args = parser.parse_args()
    if args.work:
        root = args.work.resolve()
        root.mkdir(parents=True)
    else:
        parent = args.work_root.resolve()
        parent.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="rotor-sampling-", dir=parent))
    print(f"Rotor sampling artifacts in {root}", file=sys.stderr)
    report = audit(args, root)
    output = json.dumps(report, indent=2, allow_nan=False)
    (root / "summary.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
