#!/usr/bin/env python3
"""Replay the fixed IBM cylinder in original VWiS and the Cartesian AMReX driver.

Generate both inputs in a fresh --work directory. Supply --legacy and/or --amrex
to run the serial executables. With --analyze, read a completed pair again.
Differences are measurements, not a pass criterion for solver equivalence.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

# Native VWiS uses K as the inlet direction. A proper rotation (det = +1)
# preserves the winding of the surface and the sign of moments.
TO_NATIVE = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
NATIVE_SIZE = (4, 32, 48)
DT = .005
ADVANCES = 4
H = .125


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


def surface(path):
    lines = path.read_text().splitlines()
    nv, ne = map(int, lines[3].split()[:2])
    points = np.loadtxt(lines[4:4+nv])
    faces = [line.split() for line in lines[4+nv:]]
    check((nv, ne) == (130, 256) and len(faces) == ne and
          np.array_equal(points[:, 0], np.arange(1, nv+1)) and
          all(row[2] == "tri" and len(row) == 6 for row in faces), "unexpected UCD mesh")
    return points[:, 1:], faces


def prepare(work, port, channel, write_cylinder, imp_tol, step_tol, mffd_err):
    native, amrex = work / "native", work / "amrex"
    native.mkdir()
    amrex.mkdir()
    inputs = port / "cases/ibm/static_cylinder.in"
    (amrex / inputs.name).write_bytes(inputs.read_bytes())
    params = {key.strip(): val.split() for key, val in
              (line.split("=", 1) for line in inputs.read_text().splitlines() if "=" in line)}
    for name, target in (("n_cell", [48, 32, 4]), ("prob_lo", [-2, -2, 0]),
                         ("prob_hi", [4, 2, .5]), ("dt", [DT]), ("viscosity", [.01]),
                         ("inlet_velocity", [1]), ("moment_center", [0, 0, .25]),
                         ("reference_area", [.5])):
        check(np.array_equal(np.array(params["ibm."+name], float), target),
              "static_cylinder.in no longer has the expected " + name)
    write_cylinder(amrex / "cylinder.ucd")
    nodes, faces = surface(amrex / "cylinder.ucd")
    with (native / "ibmdata00").open("x") as out:
        out.write("# Native VWiS static cylinder\n# (i,j,k) = (-z,y,x)\n# center (-.25,0,0)\n")
        out.write(f"{len(nodes)} {len(faces)} 0 0 0\n")
        for i, (x, y, z) in enumerate(nodes @ TO_NATIVE.T, 1):
            out.write(f"{i} {x:.17g} {y:.17g} {z:.17g}\n")
        for row in faces:
            out.write(" ".join(row) + "\n")
    back, same_faces = surface(native / "ibmdata00")
    check(np.array_equal(back @ TO_NATIVE, nodes) and same_faces == faces,
          "the native surface changed coordinates or connectivity")

    # Plot3D / DMDA have the i coordinate contiguous. The native uniform
    # inlet is U=(0,0,1), with an integrated flux h*h on each K face.
    k, j, i = np.meshgrid(np.linspace(-2, 4, 49), np.linspace(-2, 2, 33),
                          np.linspace(-.5, 0, 5), indexing="ij")
    grid = np.stack((i, j, k), axis=-1)
    flux = [np.zeros((48, 32, 5)), np.zeros((48, 33, 4)), H**2 * np.ones((49, 32, 4))]
    u = np.zeros((48, 32, 4, 3))
    u[..., 2] = 1.
    channel.write_amrex_inputs(native, grid, flux)
    (native / "initial_faces.dat").unlink()  # auxiliary file for the channel driver only
    channel.write_native_seed(native, flux, u, ADVANCES, DT, .01, physical_inlet_restart=True,
                              pressure_absolute_target=channel.PRESSURE_ABSOLUTE_LIMIT,
                              pressure_relative_target=channel.PRESSURE_LIMIT)
    control = native / "control.dat"
    base = control.read_text()
    check(base.count("-imm 0\n") == 1, "channel fixture no longer sets the immersed flag")
    check(base.count("-imp_tol 1e-11\n") == 1, "channel fixture momentum tolerance changed")
    base = base.replace("-imp_tol 1e-11\n", f"-imp_tol {imp_tol}\n")
    check(base.count("-replay_snes_step_tolerance 1e-13\n") == 1, "channel step tolerance changed")
    base = base.replace("-replay_snes_step_tolerance 1e-13\n",
                        f"-replay_snes_step_tolerance {step_tol}\n")
    if mffd_err is not None:
        base += f"-mat_mffd_err {mffd_err}\n"
    control.write_text(base.replace("-imm 0\n", "-imm 1\n") +
                       "-body 1\n-fsi 0\n-rfsi 0\n-str 1\n-char_length_ibm 1\n"
                       "-x_c -0.25\n-y_c 0\n-z_c 0\n"  # FSI.C resets the moment center to *_r.
                       "-x_r -0.25\n-y_r 0\n-z_r 0\n")
    # VWiS UData.C uses BC 10 to reflect the normal velocity at slip walls.
    (native / "bcs.dat").write_text("7 7 10 10 5 4\n")
    def seed(name, components):
        return channel.read_native(native / f"{name}000000_0.dat", NATIVE_SIZE, components)

    raw = seed("vfield", 3)
    check(np.array_equal(seed("ufield", 3)[channel.PHYSICAL], u)
          and not seed("pfield", 1).any() and not seed("nvfield", 1).any()
          and not raw[..., :2].any() and np.array_equal(raw[:-1, 1:-1, 1:-1, 2], flux[2]),
          "native restart is inconsistent with the uniform pre-IBM seed")
    manifest = {"seed": "uniform", "legacy_xyz_from_amrex": TO_NATIVE.tolist(), "nodes": len(nodes),
                "triangles": len(faces), "native_size": NATIVE_SIZE, "spacing": H,
                "dt": DT, "native_advances": ADVANCES, "density": 1., "viscosity": .01,
                "native_imp_tol": imp_tol, "step_tol": step_tol, "mffd_err": mffd_err,
                "pre_ibm_velocity_amrex": [1, 0, 0], "inlet_flux": float(flux[2][0].sum()),
                "input_sha256": {str(p.relative_to(work)): digest(p)
                                 for d in (native, amrex) for p in sorted(d.iterdir())}}
    write_json(work / "inputs.json", manifest)


def observations(directory, channel, *, viscosity=.01):
    log = (directory / "original.log").read_text(errors="replace")
    times = re.findall(r"^Time: (\d+)\s+(\S+)", log, re.M)
    snes = re.findall(r"^REPLAY_SNES (.*)$", log, re.M)
    hypre = re.findall(r"^REPLAY_HYPRE (.*)$", log, re.M)
    div = re.findall(r"^Maxdiv (\d+) \d+ (\S+)", log, re.M)
    check("number of nodes: 130 elements: 256" in log and "IBM Search: Point Search Finished" in log,
          "original solver did not read and search the cylinder")
    check(len(times) == len(snes) == len(hypre) == len(div) == ADVANCES,
          "incomplete native solve, see native/original.log")

    def decode(line):
        data = {k: float(v) for k, v in (token.split("=") for token in line.split())}
        check(np.isfinite(list(data.values())).all(), "nonfinite native solver status")
        return data

    rows, failures = [], []
    for n, ((step, time), momentum, pressure, (div_step, value)) in enumerate(zip(times, snes, hypre, div)):
        check(int(step) == int(div_step) == n and abs(float(time)-n*DT) < 5e-7 and
              np.isfinite(float(value)), f"invalid native solver diagnostics at loop {n}")
        row = {"advance": n+1, "snes": decode(momentum), "hypre": decode(pressure),
               "maxdiv": float(value)}
        failures.extend(channel.verify_native_solver(row))
        rows.append(row)
    centers = re.findall(r"^Mu:\s+(\S+) X_c:\s+(\S+)\s+(\S+)\s+(\S+)", log, re.M)
    if len(centers) != ADVANCES or not np.allclose(np.asarray(centers, dtype=float),
                                                  (viscosity, -.25, 0., 0.), atol=1e-14, rtol=0):
        failures.append("native viscosity or moment center does not match the cylinder controls")
    for warning in ("IBM Searching Fail!", "Nearest Cell Searching Error!", "PETSC ERROR:"):
        if warning in log:
            failures.append(f"original.log contains {log.count(warning)} occurrences of {warning}")
    return rows, failures


def native_loads(native):
    def table(name, width):
        data = np.loadtxt(native / f"{name}_Coeff_SI00_0.dat", ndmin=2)
        check(data.shape == (ADVANCES, width) and np.array_equal(data[:, 0], np.arange(ADVANCES))
              and np.isfinite(data).all(), f"invalid native {name} history")
        return data

    force = table("Force", 10)
    moment = table("Momt", 7)
    # FSI.C normalizes each force component independently when |A_d| > 1e-6.
    # Moments are already unscaled. Native text files have six decimal places.
    area = force[:, 7:10]
    scale = np.where(np.abs(area) > 1e-6, area * .5, 1.)
    total, pressure = (force[:, i:i+3] * scale @ TO_NATIVE for i in (1, 4))
    return {"force": total, "structure_input": force[:, 1:4] @ TO_NATIVE,
            "pressure_force": pressure, "viscous_force": total-pressure,
            # FSI.C accumulates minus r cross dF for every face. Keep its
            # reported sign and compare in the Cartesian reaction convention.
            "native_raw_moment": moment[:, 1:4] @ TO_NATIVE,
            "moment": -(moment[:, 1:4] @ TO_NATIVE), "projected_area": area[:, [2, 1, 0]]}


def native_fields(native, n, channel):
    # main.C writes AFTER flow->Solve. At ti=0 the restart guard skips the
    # output, so the first non-seed field is index 1 after two advances.
    def field(prefix, components=1):
        return channel.read_native(native / f"{prefix}{n-1:06d}_0.dat", NATIVE_SIZE,
                                   components)[channel.PHYSICAL]

    def reorder(a):
        return a.swapaxes(0, 2)[::-1]

    tags = reorder(field("nvfield"))
    check(np.isin(tags, (0, 1, 3)).all() and np.any(tags == 3) and np.any(tags == 1),
          "missing or invalid native IBM tags")
    return reorder(field("ufield", 3)) @ TO_NATIVE, reorder(field("pfield")), tags


def read_fab(level, name, components, nodal=(0, 0, 0)):
    # max_grid_size=64 produces one little-endian binary64 FAB per field.
    records = re.findall(r"FabOnDisk:\s+(\S+)\s+(\d+)", (level / f"{name}_H").read_text())
    check(len(records) == 1, f"expected one FAB in {name}")
    filename, offset = records[0]
    shape = tuple(n+d for n, d in zip(NATIVE_SIZE, nodal[::-1]))
    upper = ",".join(str(d-1) for d in shape[::-1])
    stagger = ",".join(str(d) for d in nodal)
    with (level / filename).open("rb") as data:
        data.seek(int(offset))
        hdr = data.readline().decode("ascii")
        check(hdr.startswith("FAB ") and "8 7 6 5 4 3 2 1" in hdr and
              f"((0,0,0) ({upper}) ({stagger})) {components}" in hdr, f"unsupported FAB format {hdr}")
        values = np.fromfile(data, dtype="<f8").reshape((components, *shape))
    check(np.isfinite(values).all(), f"nonfinite AMReX {name} data")
    return values


def projected_seed(work, channel, seed):
    """Transfer AMReX's actual step-zero checkpoint before native re-interpolation."""
    native, amrex = work / "native", work / "amrex"
    checkpoint = amrex / "seed"
    u, p, tags = amrex_fields(amrex, 0)
    check(np.array_equal(read_fab(checkpoint, "Velocity", 3), np.moveaxis(u, -1, 0)) and
          np.array_equal(read_fab(checkpoint, "Pressure", 1)[0], p),
          "step-zero plot and checkpoint disagree")
    faces = [read_fab(checkpoint, name, 1, tuple(int(i == d) for i in range(3)))[0]
             for d, name in enumerate(("Fx", "Fy", "Fz"))]
    check(np.array_equal(faces[2][0], faces[2][-1]), "periodic face flux mismatch")
    check(abs(faces[0][:, :, 0].sum()-2.) < 1.e-12, "incorrect projected inlet flux")

    def to_native(a):
        return a[::-1].swapaxes(0, 2)

    def to_amrex(a):
        return a.swapaxes(0, 2)[::-1]

    padded = tuple(n+2 for n in NATIVE_SIZE[::-1])
    velocity = np.zeros((*padded, 3))
    velocity[channel.PHYSICAL] = to_native(u) @ TO_NATIVE.T
    velocity[0, 1:-1, 1:-1] = np.array([0., 0., 2.]) - velocity[1, 1:-1, 1:-1]
    flux = np.zeros_like(velocity)
    flux[1:-1, 1:-1, :-1, 0] = -to_native(faces[2])
    flux[1:-1, :-1, 1:-1, 1] = to_native(faces[1])
    flux[:-1, 1:-1, 1:-1, 2] = to_native(faces[0])
    pressure, marker = np.zeros(padded), np.zeros(padded)
    pressure_target = p if seed == "projected" else np.zeros_like(p)
    pressure[channel.PHYSICAL] = to_native(pressure_target)
    marker[channel.PHYSICAL] = to_native(tags)
    manifest = json.loads((work/"inputs.json").read_text())
    manifest["seed"] = seed
    manifest["pressure_target"] = "amrex_checkpoint" if seed == "projected" else "zero"
    manifest["checkpoint_sha256"] = digest(checkpoint/"Manifest")
    manifest["pre_ibm_velocity_amrex"] = "step-zero projected checkpoint"
    readback = {}
    for name, array in (("ufield", velocity), ("vfield", flux), ("pfield", pressure), ("nvfield", marker)):
        path = native / f"{name}000000_0.dat"
        channel.write_native(path, array)
        actual = channel.read_native(path, NATIVE_SIZE, 3 if array.ndim == 4 else 1)
        check(np.array_equal(actual, array), f"native {name} restart did not round trip")
        manifest["input_sha256"][str(path.relative_to(work))] = digest(path)
        readback[name] = actual

    # Invert the coordinate and orientation transforms on the PETSc data.
    # No interpolation or pressure-gauge subtraction is used in this check.
    raw = readback["vfield"]
    restored = {"velocity": (to_amrex(readback["ufield"][channel.PHYSICAL]) @ TO_NATIVE, u),
                "pressure": (to_amrex(readback["pfield"][channel.PHYSICAL]), pressure_target),
                "tags": (to_amrex(readback["nvfield"][channel.PHYSICAL]), tags),
                "Fx": (to_amrex(raw[:-1, 1:-1, 1:-1, 2]), faces[0]),
                "Fy": (to_amrex(raw[1:-1, :-1, 1:-1, 1]), faces[1]),
                "Fz": (-to_amrex(raw[1:-1, 1:-1, :-1, 0]), faces[2])}
    errors = {key: float(np.max(np.abs(actual-expected))) for key, (actual, expected) in restored.items()}
    check(not any(errors.values()), f"native restart mapping errors {errors}")
    manifest["round_trip_linf"] = errors
    write_json(work/"inputs.json", manifest)


def amrex_fields(directory, n):
    frames = "seedframes" if n == 0 and (directory/"seedframes").exists() else "frames"
    frame = directory / frames / f"plt{n:05d}"
    lines = (frame / "Header").read_text().splitlines()
    check(lines[1:8] == ["6", "u", "v", "w", "p", "ib_tag", "div"]
          and int(lines[8]) == 3 and abs(float(lines[9])-n*DT) < 2e-15
          and int(lines[10]) == 0 and int(lines[15]) == n, f"invalid plot at step {n}")
    variables = read_fab(frame / "Level_0", "Cell", 6)
    return np.moveaxis(variables[:3], 0, -1), variables[3], variables[4]


def amrex_history(directory):
    rows = []
    paths = [directory/"static_cylinder.csv"]
    if (directory/"seed.csv").exists():
        paths.insert(0, directory/"seed.csv")
    for path in paths:
        with path.open() as data:
            rows.extend({k: float(v) for k, v in row.items()} for row in csv.DictReader(data))
    check(len(rows) == ADVANCES+1, "missing AMReX step")
    for n, row in enumerate(rows):
        check(row["step"] == n and abs(row["time"]-n*DT) < 2e-15 and
              np.isfinite(list(row.values())).all() and 0 <= row["divergence"] <= 1e-10,
              f"invalid AMReX diagnostics at step {n}")

    def vec(name):
        return np.array([[row[f"{name}_{axis}"] for axis in "xyz"] for row in rows])

    return rows, {"force": vec("pressure_force")+vec("viscous_force"),
                  "moment": vec("pressure_moment")+vec("viscous_moment"),
                  "pressure_force": vec("pressure_force"), "viscous_force": vec("viscous_force")}


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def counts(tags):
    return {key: int(np.count_nonzero(tags == value))
            for key, value in (("fluid", 0), ("forced", 1), ("solid", 3))}


def projected_area(tags):
    # Independently reconstruct the six-neighbor area in FSI.C on a Cartesian
    # grid. This cylinder is extruded in periodic z and separated from x/y walls.
    check(not tags[:, (0, -1), :].any() and not tags[:, :, (0, -1)].any(),
          "body touches a nonperiodic boundary")
    return [.5*H**2*sum(int(np.count_nonzero((tags == 1) & (np.roll(tags, s, axis) == 0)))
                        for s in (-1, 1)) for axis in (2, 1, 0)]


def compare_fields(native, amrex):
    u, p, a = native
    v, q, b = amrex
    fluid = (a == 0) & (b == 0)
    check(np.any(fluid), "no common regular cells")
    p, q = p[fluid], q[fluid]
    dp, dq = p-p.mean(), q-q.mean()
    return {"native_tags": counts(a), "amrex_tags": counts(b),
            "common_regular": int(fluid.sum()), "tag_mismatch": int((a != b).sum()),
            "velocity_vector_rms_delta": rms(np.linalg.norm(u[fluid]-v[fluid], axis=-1)),
            "velocity_linf_delta": float(np.max(np.abs(u[fluid]-v[fluid]))),
            "native_pressure_mean": float(p.mean()), "amrex_pressure_mean": float(q.mean()),
            "native_centered_p_rms": rms(dp), "amrex_centered_p_rms": rms(dq),
            "centered_pressure_rms_delta": rms(dp-dq),
            "centered_pressure_linf_delta": float(np.max(np.abs(dp-dq)))}


def audit(work, channel, use_native, use_amrex):
    native, amrex = work / "native", work / "amrex"
    report = {"status": "DIAGNOSTIC_ONLY", "problems": [],
              "moment_convention": "Native raw moment is minus r cross dF in AMReX axes. "
                                   "Both compared moments are r cross dF.",
              "time_convention": "Native force index n before advance, field n-1 after n advances. "
                                 "The ti=0 restart suppresses the first field output.",
              "comparison": "AMReX minus native in AMReX axes. Common fluid cells only. "
                            "Each pressure mean removed. Initial IBM interpolation and projection, "
                            "pressure time convention and load quadratures differ.",
              "steps": []}
    inputs = json.loads((work/"inputs.json").read_text())
    report["seed"] = inputs.get("seed", "uniform")
    if report["seed"] != "uniform":
        report["native_pressure_target"] = inputs.get("pressure_target", "amrex_checkpoint")
        report["round_trip_linf"] = inputs["round_trip_linf"]
        report["native_reinterpolation"] = ("The native restart has the projected velocity and face fluxes. "
                                             "Original main.C still applies IBMSearchAdvanced and "
                                             "IBMInterpolationAdvanced before measuring load 0.")
    if use_native:
        control = (native/"control.dat").read_text()
        report["native_settings"] = {k: float(v) for k, v in re.findall(
            r"^-(imp_tol|replay_snes_step_tolerance|mat_mffd_err)\s+(\S+)", control, re.M)}
        report["solver"], report["problems"] = observations(native, channel)
        old = native_loads(native)
    if use_amrex:
        csv_rows, new = amrex_history(amrex)
    for n in range(ADVANCES+1):
        row = {"step": n, "time": n*DT}
        if use_native and n < ADVANCES:
            row["native"] = {k: a[n].tolist() for k, a in old.items()}
        if use_amrex:
            row["amrex"] = {k: a[n].tolist() for k, a in new.items()}
            fields = amrex_fields(amrex, n)
            tags = counts(fields[2])
            check(all(csv_rows[n][k] == v for k, v in tags.items()), "CSV / plot marker disagreement")
            row["amrex_tags"] = tags
            row["amrex"]["projected_area"] = projected_area(fields[2])
        if use_native and n >= 2:
            previous = native_fields(native, n, channel)
            row["native_tags"] = counts(previous[2])
            row["native_area_from_tags"] = projected_area(previous[2])
            if n < ADVANCES and not np.array_equal(row["native_area_from_tags"], old["projected_area"][n]):
                report["problems"].append(f"native projected areas disagree with saved tags at step {n}")
            if use_amrex:
                row["field_comparison"] = compare_fields(previous, fields)
        if use_native and use_amrex and n < ADVANCES:
            row["load_delta"] = {k: (new[k][n]-old[k][n]).tolist() for k in new}
            row["area_delta"] = (np.asarray(row["amrex"]["projected_area"]) -
                                 old["projected_area"][n]).tolist()
        report["steps"].append(row)
    if report["problems"]:
        report["status"] = "INVALID_NATIVE_REFERENCE"
    write_json(work / "audit.json", report)
    print(report["status"], work / "audit.json", flush=True)
    check(not report["problems"], ", ".join(report["problems"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=Path, default=Path(__file__).resolve().parents[2],
                        help="amrex_port source directory")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--imp-tol", type=float, default=1e-11,
                        help="native SNES/KSP relative tolerance for a new replay (default 1e-11)")
    parser.add_argument("--mffd-err", type=float,
                        help="PETSc finite-difference step multiplier (unset uses sqrt(machine epsilon))")
    parser.add_argument("--step-tol", type=float, default=1e-13,
                        help="replay SNES relative step tolerance (default 1e-13)")
    parser.add_argument("--seed", choices=("uniform", "projected", "projected-velocity"), default="uniform",
                        help="uniform pre-IBM, projected checkpoint, or projected velocity/flux with zero pressure")
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--amrex", type=Path)
    parser.add_argument("--analyze", action="store_true", help="read an existing pair of completed runs")
    args = parser.parse_args()
    port, work = args.port.resolve(), args.work.resolve()
    sys.path[:0] = [str(port / "tests/legacy_replay"), str(port / "cases/ibm")]
    import bump_channel as channel
    from make_cylinder import write_cylinder

    if args.analyze:
        check(not (args.legacy or args.amrex), "--analyze does not launch solvers")
        audit(work, channel, True, True)
        return
    if not all(0 < x < 1 for x in (args.imp_tol, args.step_tol, args.mffd_err) if x is not None):
        parser.error("solver tolerances must be between zero and one")
    if args.seed != "uniform" and not args.amrex:
        parser.error("a projected seed requires --amrex")
    work.mkdir(parents=True, exist_ok=False)
    prepare(work, port, channel, write_cylinder, args.imp_tol, args.step_tol, args.mffd_err)
    jobs = []
    if args.amrex:
        driver = [str(args.amrex.resolve()), "static_cylinder.in",
                  "ibm.max_grid_size=64", "ibm.plot_interval=1"]
        if args.seed != "uniform":
            jobs.append(("amrex", "seed.log", driver + ["ibm.steps=0", "ibm.output=seed.csv",
                         "ibm.plot_dir=seedframes", "ibm.checkpoint=seed"]))
            driver += ["ibm.restart=seed"]
        jobs.append(("amrex", "amrex.log", driver + [f"ibm.steps={ADVANCES}", "ibm.plot_dir=frames"]))
    if args.legacy:
        jobs.append(("native", "original.log", [str(args.legacy.resolve())]))
    if not jobs:
        print("Prepared", work / "inputs.json")
        return
    try:
        execute(work, channel, jobs, bool(args.legacy), bool(args.amrex), args.seed)
    except Exception as exc:
        failure = {"status": "REPLAY_FAILED", "error": str(exc)}
        log = work / "native/original.log"
        if log.is_file():
            text = log.read_text(errors="replace")
            failure["native_milestones"] = {token: text.count(token) for token in
                ("READ ibmdata", "IBM Search: Point Search Finished", "Time: ",
                 "Finished Calculate Forces", "REPLAY_SNES ", "REPLAY_HYPRE ", "Maxdiv ")}
        write_json(work / "failure.json", failure)
        raise


def execute(work, channel, jobs, use_native, use_amrex, seed):
    for folder, log, command in jobs:
        directory = work / folder
        write_json(directory / ("seed_command.json" if log == "seed.log" else "command.json"), command)
        with (directory / log).open("x") as output:
            status = subprocess.run(command, cwd=directory, stdout=output, stderr=subprocess.STDOUT,
                                    timeout=300, check=False)
        check(status.returncode == 0, f"{folder} exited {status.returncode}, see {directory / log}")
        if log == "seed.log":
            projected_seed(work, channel, seed)
    audit(work, channel, use_native, use_amrex)


if __name__ == "__main__":
    main()
