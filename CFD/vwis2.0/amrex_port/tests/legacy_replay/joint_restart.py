"""Build and verify diagnostic AMReX checkpoints from observed weak-cylinder steps."""

import argparse
import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from ibm_replay import DT, TO_NATIVE, check, digest, write_json
from joint_state_audit import audit_archive, convert, peak
from joint_state_probe import check_observed
from regular_cn_checks import LIMITS as NATIVE_LIMITS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"ibm"))
from cylinder_audit import CASES, run
from face_cli_audit import read
from regular_translation_restart import LIMITS, compare_rows, field

OPTIONS = dict(fsi=1, dgf="1 0 0", red_vel=2, damp=.1, mu_s=.01, str=1,
               str_tol=1.e-9, relaxation=.7, aitken=1, legacy_force_scaling=1,
               projection_scheme="legacy_regular", momentum_scheme="legacy_cn",
               load_scheme="legacy_faces", regular_translation="native_replay")
SHAPES = dict(Velocity=(4,32,48,3), Inlet=(4,32,1,3), Pressure=(4,32,48), tags=(4,32,48),
              Fx=(4,32,49), Fy=(4,33,48), Fz=(5,32,48))


def validate_record(record, n):
    check(record.get("status") == "OBSERVED_NATIVE_STATES" and
          record.get("native_axes_to_amrex") == ["K", "J", "-I"] and
          record.get("center") == [0., 0., .25] and record.get("dt") == DT, "wrong observed model")
    rows = record["records"]
    check([r["advance"] for r in rows] == list(range(5)), "missing physical time level")
    row = rows[n]
    check(row["ti"] == n-1 and row["time"] == n*DT and row["inlet_history_error"] <= 2.e-13,
          "incorrect time index or inlet")
    h = row["accepted_history"]
    check(h["cn_seed"] is False and h["projected_area"] == [.625,.625,0.], "pose or area")
    data = []
    for k, key in ((n, "current"), (n-1, "prior")):
        memory = rows[k]["native_memory"]
        observed = np.array(memory["S_new"]).reshape(3, 2).T @ TO_NATIVE
        check(np.array_equal(h[key], observed), "misaligned "+key+" structure history")
        angle = memory["S_ang_n"]
        check(len(angle) == 6 and all(x == 0. for x in angle), "unexpected angle channels")
        data.extend(observed.flatten())
        data.extend(angle[4:6])  # Measured inactive pair. Native K is AMReX x.
    for key in ("previous_moment", "force", "moment", "projected_area"):
        check(len(h[key]) == 3, "wrong vector width "+key)
        data.extend(h[key])
    check(len(data) == 28 and np.isfinite(data).all(), "missing history channels")
    return np.array(data, dtype=np.float64)


def validate_fields(fields):
    check(fields.keys() == SHAPES.keys(), "missing or extra field")
    for key, shape in SHAPES.items():
        x = fields[key]
        check(x.dtype == np.float64 and x.shape == shape and np.isfinite(x).all(), "bad "+key)
    check(np.array_equal(fields["Fz"][0], fields["Fz"][-1]), "invalid periodic faces")


def observations(args, stage):
    # Reconstruct from the original files and the probes before trusting
    # the serialized transfer. Compare every state, field and surface.
    observed = args.audit.resolve()/"observed"
    tags, steps = audit_archive(args.weak, args.strong, stage/"archive")
    base, extra = check_observed(args.weak, args.audit.resolve()/"probe")
    rebuilt = stage/"rebuilt"
    convert(args.weak, base, extra, tags, steps, rebuilt)
    actual = json.loads((observed/"states.json").read_text())
    expected = json.loads((rebuilt/"states.json").read_text())
    check(digest(observed/"cylinder.ucd") == expected["mesh_sha256"], "changed mesh")
    for n in range(1, 5):
        validate_record(actual, n)
        path = observed/f"fields-{n}.npz"
        check(digest(path) == actual["records"][n]["fields_sha256"], "changed field container")
        with np.load(path, allow_pickle=False) as given, np.load(rebuilt/path.name, allow_pickle=False) as match:
            validate_fields(dict(given))
            check(all(np.array_equal(match[k], given[k]) for k in SHAPES), "changed observed fields")
        # Compare arrays, independent of zip metadata in an NPZ container.
        expected["records"][n]["fields_sha256"] = actual["records"][n]["fields_sha256"]
    check(actual == expected, "changed observed state or load")
    return rebuilt, actual


def negative_tests(record, source):
    def reject(action, label):
        try:
            action()
        except (KeyError, RuntimeError):
            return
        raise RuntimeError("accepted "+label)

    bad = copy.deepcopy(record)
    del bad["records"][2]["accepted_history"]["previous_moment"]
    reject(lambda: validate_record(bad, 2), "missing moment")
    bad = copy.deepcopy(record)
    bad["records"][2]["accepted_history"]["prior"] = bad["records"][2]["accepted_history"]["current"]
    reject(lambda: validate_record(bad, 2), "misaligned history")
    bad = copy.deepcopy(record)
    bad["native_axes_to_amrex"] = ["K", "J", "I"]
    reject(lambda: validate_record(bad, 2), "changed axis")
    with np.load(source/"fields-2.npz", allow_pickle=False) as data:
        truncated = dict(data)
    del truncated["Inlet"]
    reject(lambda: validate_fields(truncated), "missing inlet")


def flow(command, work, name, **overrides):
    opts = dict(OPTIONS, output=name+".csv", surface="cylinder.ucd")
    opts.update(overrides)
    run(command+[str(CASES/"static_cylinder.in")]+[f"ibm.{k}={v}" for k, v in opts.items()], work, name)
    check("native_replay is diagnostic only" in (work/(name+".log")).read_text(), "wrong flow mode")


def contract(cpu, stage):
    # Match the exact driver signature, including option encoding. Only
    # lines 1..7 contain the configuration. No step-zero values are used.
    flow(cpu, stage, "seed", steps=0, checkpoint="template")
    header = (stage/"template/Header").read_text().splitlines(True)
    check(len(header) == 10 and "regular-native-replay-v1" in header[5] and
          "legacy-force-v1" in header[6] and header[8].strip() == "1", "unsupported checkpoint")
    shutil.rmtree(stage/"template")
    return "".join(header[:7])


def checkpoint(writer, stage, source, record, signature, n):
    history = validate_record(record, n)
    with tempfile.TemporaryDirectory(dir=stage) as name:
        scratch = Path(name)
        shutil.copyfile(source/"cylinder.ucd", scratch/"cylinder.ucd")
        (scratch/"contract.txt").write_text(signature)
        with np.load(source/f"fields-{n}.npz", allow_pickle=False) as payload:
            fields = dict(payload)
        validate_fields(fields)
        with (scratch/"joint.bin").open("xb") as f:
            np.array([n], dtype=np.float64).tofile(f)
            history.tofile(f)
            for key in SHAPES:
                value = fields[key]
                if value.ndim == 4:
                    value = np.moveaxis(value, -1, 0)
                np.ascontiguousarray(value).tofile(f)
        run([str(writer)], scratch, "write")
        chk = scratch/"checkpoint"
        header = (chk/"Header").read_text().splitlines()
        check(len(header) == 10 and header[8] == "0" and
              np.array_equal(np.array(header[7].split()[:6], float), history[:6]), "wrong checkpoint motion")
        saved = json.loads(header[9]).split()
        check(saved[:2] == ["history-v2", str(n)] and
              np.array_equal(np.array(saved[2:], float), history), "wrong checkpoint history")
        for key, values in fields.items():
            if key == "tags":
                continue  # C++ checks tags reconstructed from the mesh at the saved pose.
            expected = np.moveaxis(values,-1,0) if values.ndim == 4 else values[None,...]
            check(np.array_equal(field(chk, key), expected), "restored "+key+" differs")
        errors = np.loadtxt(scratch/"readback.dat")
        check(errors.shape == (2,) and peak(errors) <= 1.e-10, "invalid force reconstruction")
        if record.get("control") == "wall":
            (scratch/"missing-prior").rename(stage/f"missing-prior-{n}")
        chk.rename(stage/f"step-{n}")
        return dict(step=n, force_error=float(errors[0]), moment_error=float(errors[1]))


def compare_native(chk, source, record, row, target):
    with np.load(source/f"fields-{target}.npz", allow_pickle=False) as data:
        regular = data["tags"] == 0
        result = {}
        for key in SHAPES:
            if key == "tags":
                continue
            value = field(chk, key)
            d = np.moveaxis(value,0,-1)-data[key] if value.shape[0] == 3 else value[0]-data[key]
            result[key] = peak(d)
            if key == "Velocity":
                result["velocity_vector_rms_delta"] = float(np.sqrt(np.mean(np.sum(d[regular]**2, axis=-1))))
            if key == "Pressure":
                delta = d[regular]
                result["centered_pressure_rms_delta"] = float(np.sqrt(np.mean((delta-delta.mean())**2)))
                result["pressure_offset"] = float(delta.mean())
    for name, limit in NATIVE_LIMITS.items():
        check(result[name] <= limit, f"native field mismatch {name}={result[name]}")
    h = record["records"][target]["accepted_history"]
    f = np.array([row["pressure_force_"+d]+row["viscous_force_"+d] for d in "xyz"])
    result["force"] = peak(f-h["force"])
    check(result["force"] <= 1.e-9, "native integrated force mismatch")
    result["position_delta"] = row["position_x"]-h["current"][0][0]
    result["speed_delta"] = row["velocity_x"]-h["current"][1][0]
    return result


def verify_update(record, rows, start, *, replay=True):
    initial = record["records"][start]["accepted_history"]
    history = [initial["prior"], initial["current"]]
    force = initial["structure_input"][0]
    for row in rows:
        x, v = row["position_x"], row["velocity_x"]
        old, last = history[-2:]
        dx = (3*x-4*last[0][0]+old[0][0])/(2*DT)-v
        dv = (3*v-4*last[1][0]+old[1][0])/(2*DT)+.4*v+4*x-.01*force
        check(max(abs(dx), abs(dv)) < 2.e-11, "weak step did not use the imported histories")
        check(row["fsi_iterations"] == 1 and row["regular_native_replay"] == int(replay) and
              row["divergence"] <= 1.e-10 and row["momentum_residual"] <= 1.e-12 and
              row["newly_covered"] == row["newly_revealed"] == 0, "wrong mode or fluid convergence")
        force = 2*(row["pressure_force_x"]+row["viscous_force_x"])/row["fsi_area_x"]
        history.append([[x], [v]])


def audit(args, stage):
    source, record = observations(args, stage)
    negative_tests(record, source)
    commands = {"cpu": [str(args.cpu.resolve())]}
    if args.mpi:
        commands["mpi"] = ["mpiexec", "-n", str(args.ranks), str(args.mpi.resolve())]
    if args.cuda:
        commands["cuda"] = [str(args.cuda.resolve())]
    ready = stage/"ready"
    ready.mkdir()
    shutil.copyfile(source/"cylinder.ucd", ready/"cylinder.ucd")
    signature = contract(commands["cpu"], ready)
    written = [checkpoint(args.writer.resolve(), ready, source, record, signature, n) for n in range(1, 5)]
    print("exact field and history readback", written, flush=True)
    reference, reports = {}, {}
    layouts = {"cpu": 16, "mpi": 8, "cuda": 12}
    for mode, command in commands.items():
        comparisons = []
        for start, end in ((1,2), (2,3), (2,4), (3,4)) if mode == "cpu" else ((2,3), (2,4)):
            name = f"{mode}-{start}-{end}"
            with tempfile.TemporaryDirectory(dir=ready) as out:
                chk = Path(out)/"end"
                flow(command, ready, name, steps=end, max_grid_size=layouts[mode],
                     restart=f"step-{start}", checkpoint=chk)
                rows = read(ready/(name+".csv"), start+1, end, True)
                verify_update(record, rows, start)
                metrics = compare_native(chk, source, record, rows[-1], end)
                comparisons.append(dict(start=start, end=end, delta=metrics))
                if mode == "cpu":
                    reference[start,end] = rows
                    if start == 2 and end == 4:
                        compare_rows(reference[2,3], rows[:1], dict.fromkeys(LIMITS, 0.))
                else:
                    compare_rows(reference[start,end], rows, dict.fromkeys(LIMITS, 0.))
                print(name, metrics, flush=True)
        reports[mode] = comparisons
    result = dict(status="VERIFIED_OBSERVED_WEAK_CONTINUATION", options=OPTIONS, written=written,
                  continuation=reports, signature=signature,
                  scope="Single cylinder, native_replay only. Corrected physical history, frozen forced layer.")
    write_json(ready/"continuation.json", result)
    ready.rename(args.work.resolve()/"verified")
    print(result["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "weak", "strong", "writer", "cpu", "work"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--mpi", type=Path)
    parser.add_argument("--cuda", type=Path)
    parser.add_argument("--ranks", type=int, default=4)
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("positive ranks required")
    args.work.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=args.work.resolve()) as tmp:
        audit(args, Path(tmp))
