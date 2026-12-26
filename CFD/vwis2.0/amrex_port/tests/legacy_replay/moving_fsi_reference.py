"""Compare the four weak steps against observed VWiS and two explicit controls."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from ibm_replay import ADVANCES, DT, TO_NATIVE, check, compare_fields, surface, write_json
from joint_state_audit import audit_archive, check_inlet, convert, fields, peak
from moving_fsi_probe import history, native_runs
from regular_cn_checks import ABS_LOAD, LIMITS as CN_LIMITS, integrate
from joint_restart import OPTIONS, checkpoint, negative_tests, verify_update
from cylinder_audit import CASES, run, vector
from face_cli_audit import read
from native_fsi_compare import response_defect, scaled_force
from regular_translation_restart import LIMITS, check_header, compare_rows, field

TARGETS = {"native_replay": "history", "moving_wall": "wall"}
BOUNDS = dict(CN_LIMITS, force=ABS_LOAD, pressure_force=ABS_LOAD, viscous_force=ABS_LOAD,
              moment=ABS_LOAD, position=2.e-12, velocity=2.e-12, forced=1.e-9,
              solid=1.e-9, face_flux=1.e-10, inlet=1.e-9, scaled_force=1.e-8)


def reference(native, mode, tags, report):
    shifts, force, areas, inputs, moments = history(*native, mode)
    report.update(controlled=mode != "observe", structure=shifts, fields=[])
    result = []
    for n in range(ADVANCES+1):
        state, item = fields(native[0], n, tags)
        if n:
            item["inlet_history"] = check_inlet(result[-1][0], state)
            check(item["inlet_history"] < 2.e-13, "incorrect native inlet history")
        u = state["Velocity"]
        if n and mode != "wall":
            check(np.array_equal(u[tags != 0], result[0][0]["Velocity"][tags != 0]),
                  "frozen native boundary changed")
        if n and mode == "wall":
            check(peak(u[tags == 3]-[shifts[n-1]["velocity"], 0., 0.]) < 2.e-15,
                  "native solid motion missing")
        loads, area, count = integrate((u, state["Pressure"], tags))
        check(np.array_equal(area, areas[n]) and count == 160 and
              peak(loads["force"]-force[n]) < 1.e-10 and peak(loads["moment"]-moments[n]) < 1.e-10,
              f"{mode} n={n} native load reconstruction")
        # The native arm is relative to the initial center. AMReX reports
        # about the displaced center. Change the arm before differencing.
        x = shifts[n-1]["position"] if n else 0.
        v = shifts[n-1]["velocity"] if n else 0.
        loads["force"] = force[n]
        loads["moment"] = moments[n]-np.cross([x, 0., 0.], force[n])
        item.update(position=x, velocity=v, scaled_force=inputs[n, 0],
                    **{k: value.tolist() for k, value in loads.items()})
        report["fields"].append(item)
        result.append((state, item))
    print(mode, "n, x, v, next force", [(n, item["position"], item["velocity"], item["scaled_force"])
                                        for n, (_, item) in enumerate(result)], flush=True)
    return result


def solve(command, root, mode, grid, name, last, restart=None, error=None):
    opts = dict(OPTIONS, regular_translation=mode, steps=last, max_grid_size=grid,
                output=name+".csv", checkpoint=name+".chk")
    if restart:
        opts.update(restart=restart)
    if name in ("full", "imported"):
        opts.update(plot_interval=1, plot_dir=name+".plt")
    cmd = command+[str(CASES/"static_cylinder.in")]+[f"ibm.{k}={v}" for k, v in opts.items()]
    write_json(root/(name+".json"), cmd)
    run(cmd, root, name, error)
    if error:
        check(not (root/opts["checkpoint"]).exists(), "published a rejected restart")
        return
    return read(root/opts["output"], 3 if restart else 0, last, True)


def driver(command, root, mode, grid):
    root.mkdir()
    shutil.copyfile(root.parent/"cylinder.ucd", root/"cylinder.ucd")
    rows = solve(command, root, mode, grid, "full", ADVANCES)
    split = solve(command, root, mode, grid, "half", 2)
    split += solve(command, root, mode, grid, "continued", ADVANCES, "half.chk")
    errors = dict.fromkeys(LIMITS, 0.)
    compare_rows(rows, split, errors)
    for name, position, sample in (("full", 4, rows), ("half", 2, split), ("continued", 4, split)):
        check_header(root/(name+".chk"), sample, position, mode, False)
    for key in ("Velocity", "Pressure", "Fx", "Fy", "Fz", "Inlet"):
        errors[key] = peak(field(root/"full.chk", key)-field(root/"continued.chk", key))
        check(errors[key] <= LIMITS[key], "split restart "+key)
    check_rows(rows, mode)
    for n in range(1, ADVANCES+1):
        check(response_defect(rows, n, scaled_force(rows[n-1])) <= 2.e-12, "wrong BDF2 response")
    return rows, errors


def check_rows(rows, mode):
    for row in rows:
        n = row["step"]
        check(abs(row["time"]-n*DT) <= 1.e-14 and
              row["regular_native_replay"] == int(mode == "native_replay") and
              row["newly_covered"] == row["newly_revealed"] == row["fallback_stencils"] == 0 and
              row["fsi_area_x"] == row["fsi_area_y"] == .625 and row["fsi_area_z"] == 0 and
              row["position_z"] == .25 and row["position_y"] == row["velocity_y"] ==
              row["velocity_z"] == row["fsi_angle"] == row["fsi_omega"] == 0,
              "wrong AMReX mode, mask or time")
        if n:
            check(row["fsi_iterations"] == row["regular_projected"] == 1 and
                  row["projection_iterations"] > 0 and 0 <= row["divergence"] <= 1.e-10 and
                  1 <= row["momentum_iterations"] <= 40 and 0 <= row["momentum_residual"] <= 1.e-12,
                  "failed weak update")


def maxima(items, levels, checkpoint_levels):
    check([item["advance"] for item in items] == levels, "missing comparison level")
    extra = {"inlet", "face_flux"}
    for item in items:
        expected = set(BOUNDS) if item["advance"] in checkpoint_levels else set(BOUNDS)-extra
        check(set(item["delta"]) == expected and np.isfinite(list(item["delta"].values())).all()
              and np.isfinite(item["regular_pressure_offset"]), "missing or nonfinite difference")
        if item["advance"] in checkpoint_levels:
            check(set(item["flux"]) == {"Fx", "Fy", "Fz"} and np.isfinite(list(item["flux"].values())).all(),
                  "incomplete flux comparison")
        check(np.isfinite(list(item["signed_vectors"].values())).all(), "nonfinite load vector")
    return {key: max(abs(item["delta"][key]) for item in items if item["advance"] in
                     (checkpoint_levels if key in extra else levels)) for key in BOUNDS}


def comparison(root, rows, native, tags, imported=False):
    items = []
    levels = [3, 4] if imported else list(range(ADVANCES+1))
    checkpoint_levels = [4] if imported else [2, 4]
    label = "imported" if imported else "full"
    check(len(native) == ADVANCES+1 and [row["step"] for row in rows] == levels, "incomplete trajectory")
    for n, row in zip(levels, rows):
        state, expected = native[n]
        check(expected["advance"] == n, "wrong native comparison time")
        frame = field(root/(label+".plt")/f"plt{n:05d}"/"Level_0", "Cell")
        check(np.array_equal(frame[4], tags), "different native and AMReX cell tags")
        velocity = np.moveaxis(frame[:3], 0, -1)
        data = compare_fields((state["Velocity"], state["Pressure"], tags), (velocity, frame[3], tags))
        delta = {k: data[k] for k in CN_LIMITS}
        diff = velocity-state["Velocity"]
        delta.update(forced=peak(diff[tags == 1]), solid=peak(diff[tags == 3]),
                     position=row["position_x"]-expected["position"],
                     velocity=row["velocity_x"]-expected["velocity"],
                     scaled_force=scaled_force(row)-expected["scaled_force"])
        fp = np.array(vector(row, "pressure_force"))
        fv = np.array(vector(row, "viscous_force"))
        moment = np.array(vector(row, "pressure_moment"))+vector(row, "viscous_moment")
        vectors = {}
        for key, value in (("pressure_force", fp), ("viscous_force", fv),
                           ("force", fp+fv), ("moment", moment)):
            d = value-expected[key]
            delta[key] = peak(d)
            vectors[key] = d.tolist()
        details = dict(advance=n, delta=delta, signed_vectors=vectors,
                       regular_pressure_offset=data["amrex_pressure_mean"]-data["native_pressure_mean"])
        if n in checkpoint_levels:
            chk = root/("half.chk" if n == 2 else label+".chk")
            details["flux"] = {key: peak(field(chk, key)[0]-state[key]) for key in ("Fx", "Fy", "Fz")}
            delta["face_flux"] = max(details["flux"].values())
            delta["inlet"] = peak(np.moveaxis(field(chk, "Inlet"), 0, -1)-state["Inlet"])
        items.append(details)
    return dict(steps=items, maxima=maxima(items, levels, checkpoint_levels))


def import_wall(writer, work, archive, native, tags):
    four, five, steps = native
    source = work/"wall-source"
    convert(archive/"weak", four, five, tags, steps, source, controlled_wall=True)
    record = json.loads((source/"states.json").read_text())
    negative_tests(record, source)
    for n in range(1, ADVANCES+1):
        memory = record["records"][n]["native_memory"]
        previous = record["records"][n-1]["native_memory"]
        check(memory["S_new"] == memory["S_real"] and memory["S_realm1"] == previous["S_new"],
              "invalid imported wall motion")
    # Only the configuration prefix comes from the CPU application.
    header = (work/"cpu-moving_wall/half.chk/Header").read_text().splitlines(True)
    check(len(header) == 10 and "regular-moving-wall-v1" in header[5] and
          "legacy-force-v1" in header[6], "unsupported moving-wall contract")
    written = checkpoint(writer.resolve(), work, source, record, "".join(header[:7]), 2)
    print("Native wall exact readback", written, flush=True)
    return record, written


def imported_steps(command, root, grid, record, native, tags):
    bad = root.parent/"missing-prior-2"
    solve(command, root, "moving_wall", grid, "invalid", 4, bad, "Invalid IBM history")
    rows = solve(command, root, "moving_wall", grid, "imported", 4, root.parent/"step-2")
    check_rows(rows, "moving_wall")
    verify_update(record, rows, 2, replay=False)
    result = comparison(root, rows, native, tags, imported=True)
    result.update(target="wall", imported_physical_level=2, missing_prior_rejected=True)
    return result


def record_case(report, label, result):
    report["comparisons"][label] = result
    for key, value in result["maxima"].items():
        if value > BOUNDS[key]:
            report["problems"].append(f"{label} {key}={value}")
    print(label, "vs", result["target"], result["maxima"], flush=True)


def compare(args, work, report):
    archive = args.archive.resolve()
    tags, _ = audit_archive(archive/"weak", archive/"strong", work/"archive")
    probe = args.observed.resolve() if args.observed else work/"probe"
    runs = native_runs(args.source, archive/"weak", archive/"import/probe",
                       probe, args.jobs, bool(args.observed))
    report.update(native={}, comparisons={}, problems=[], bounds=BOUNDS, probe=str(probe))
    native = {mode: reference(case, mode, tags, report["native"].setdefault(mode, {}))
              for mode, case in runs.items()}
    check(abs(native["wall"][1][1]["scaled_force"]-native["history"][1][1]["scaled_force"]) > 1.e-8,
          "no native wall feedback")
    check(abs(native["history"][4][1]["velocity"]-native["observe"][4][1]["velocity"]) > 1.e-4,
          "no native physical-history effect")
    shutil.copyfile(archive/"import/observed/cylinder.ucd", work/"cylinder.ucd")
    orig, connectivity = surface(archive/"weak/ibmdata00")
    points, faces = surface(work/"cylinder.ucd")
    check(np.array_equal(orig @ TO_NATIVE, points) and connectivity == faces, "different surface")
    commands = {"cpu": ([str(args.cpu.resolve())], 16)}
    if args.mpi:
        commands["mpi"] = (["mpiexec", "-n", str(args.ranks), str(args.mpi.resolve())], 8)
    if args.cuda:
        commands["cuda"] = ([str(args.cuda.resolve())], 12)
    for mode, target in TARGETS.items():
        for backend, (command, grid) in commands.items():
            label = backend+"-"+mode
            root = work/label
            rows, restart = driver(command, root, mode, grid)
            if backend == "cpu":
                baseline = rows
            else:
                compare_rows(baseline, rows, dict.fromkeys(LIMITS, 0.))
            result = comparison(root, rows, native[target], tags)
            result.update(target=target, restart=restart)
            record_case(report, label, result)
            if backend == "cpu":
                original = comparison(root, rows, native["observe"], tags)
                result["unmodified_loop_diagnostic"] = original
                print(label, "vs original loop (diagnostic)", original["maxima"], flush=True)
    if args.writer:
        record, report["import"] = import_wall(args.writer, work, archive, runs["wall"], tags)
        for backend, (command, grid) in commands.items():
            root = work/(backend+"-moving_wall")
            result = imported_steps(command, root, grid, record, native["wall"], tags)
            record_case(report, backend+"-wall-import", result)
    check(not report["problems"], "control mismatch: "+str(report["problems"]))
    report["status"] = "MATCHED_CONTROLLED_WEAK_TRANSLATION"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "cpu", "work"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--writer", type=Path, help="also import native step two with avwis_ibm_joint_checkpoint")
    parser.add_argument("--mpi", type=Path)
    parser.add_argument("--cuda", type=Path)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=4)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", type=Path, help="original vwis2.0 source for a private build")
    group.add_argument("--observed", type=Path, help="existing complete controlled probe")
    args = parser.parse_args()
    if args.jobs < 1 or args.ranks < 1:
        parser.error("positive build and process counts required")
    work = args.work.resolve()
    work.mkdir(parents=True)
    report = dict(status="INCOMPLETE", convention="AMReX minus VWiS in (K,J,-I). "
                  "Only observe preserves the original time loop. History and wall are controls.")
    try:
        compare(args, work, report)
    finally:
        write_json(work/"comparison.json", report)


if __name__ == "__main__":
    main()
