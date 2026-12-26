"""Audit an original fixed-tag weak cylinder trajectory and optionally supplement it by observation."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from ibm_replay import (ADVANCES, DT, H, NATIVE_SIZE, TO_NATIVE, check, digest,
                        native_loads, projected_area, surface, write_json)
from joint_state_probe import probe
import native_fsi
from taylor_green import read_native

VECTORS = {"u": 3, "v": 3, "p": 1, "nv": 1}
SEEDS = {f"{name}field000000_0.dat" for name in VECTORS}
INPUTS = SEEDS | {"bcs.dat", "grid.dat", "ibmdata00", "control.dat"}
PHYSICAL = (slice(1, -1),)*3
LOAD_CENTER = np.array([0., 0., .25])


def peak(values):
    return float(np.max(np.abs(values)))


def archive(directory, iterations):
    record = json.loads((directory/"inputs.json").read_text())
    check(set(record["files"]) == INPUTS and
          all(digest(directory/k) == v for k, v in record["files"].items()), "changed native input")
    control = dict(line.split() for line in (directory/"control.dat").read_text().splitlines() if line.strip())
    required = dict(imm=1, fsi=1, rfsi=0, body=1, str=iterations, rstart=0, totalsteps=3, tio=1,
                    dt=DT, ren=100, dgf_x=0, dgf_y=0, dgf_z=1, red_vel=2, damp=.1, mu_s=.01,
                    i_periodic=1, x_c=-.25, y_c=0, z_c=0, x_r=-.25, y_r=0, z_r=0, second_order=1)
    check(all(float(control["-"+k]) == val for k, val in required.items()), "unexpected cylinder controls")
    check((directory/"bcs.dat").read_text().split() == "7 7 10 10 5 4".split(), "unexpected boundaries")
    grid = np.fromstring((directory/"grid.dat").read_text(), sep=" ")
    check(grid[:4].tolist() == [1, 5, 33, 49], "unexpected native grid size")
    k, j, i = np.meshgrid(np.linspace(-2., 4., 49), np.linspace(-2., 2., 33),
                          np.linspace(-.5, 0., 5), indexing="ij")
    check(np.array_equal(grid[4:].reshape(3, 49, 33, 5), np.array([i, j, k])), "wrong physical grid")
    old = json.loads((directory/"fsi.json").read_text())
    parsed = native_fsi.parse((directory/"original.log").read_text(), directory, iterations)
    check(old["status"] == parsed["status"] == "NATIVE_SOLVES_VERIFIED" and not old["problems"]
          and old["observations"] == parsed["observations"], "unverified or inconsistent solver log")
    per_step = [[r for r in parsed["observations"] if r["advance"] == n] for n in range(1, 5)]
    count = 1 if iterations == 1 else 3
    check(all(len(rows) == count for rows in per_step), "changed native convergence sequence")
    tables = sorted(directory.glob("DATA_FSI*_00.dat"))
    check(len(tables) == (0 if iterations == 1 else ADVANCES), "unexpected DATA_FSI count")
    return record, [rows[-1] for rows in per_step]


def native_arrays(directory, n):
    result = {}
    for name, components in VECTORS.items():
        path = directory/(f"joint-{name}-{n}.dat" if n <= 1 else f"{name}field{n-1:06d}_0.dat")
        result[name] = read_native(path, NATIVE_SIZE, components).astype(float)
    return result


def transform(a):
    """Change array indexing from K,J,I to z,y,x. Reverse the I coordinate."""
    return a.swapaxes(0, 2)[::-1]


def fields(directory, n, reference):
    raw = native_arrays(directory, n)
    u, q = raw["u"], raw["v"]
    velocity = transform(u[PHYSICAL]) @ TO_NATIVE
    pressure = transform(raw["p"][PHYSICAL])
    tags = transform(raw["nv"][PHYSICAL])
    check(np.array_equal(tags, reference), f"changing mask at n={n}")
    inlet = transform(u[:1, 1:-1, 1:-1]) @ TO_NATIVE
    fx = transform(q[:-1, 1:-1, 1:-1, 2])
    fy = transform(q[1:-1, :-1, 1:-1, 1])
    fz = -transform(q[1:-1, 1:-1, :-1, 0])
    # VWiS uses the upper face at I=mx-2 for the periodic pair. I=0
    # is a padding slot. Preserve its discrepancy separately in the audit.
    seam = peak(fz[-1]-fz[0])
    fz[-1] = fz[0]
    div = np.diff(fx, axis=2)+np.diff(fy, axis=1)+np.diff(fz, axis=0)
    regular = tags == 0
    maxdiv = peak(div[regular])/H**3
    recovered = np.stack((fx[..., 1:]+fx[..., :-1], fy[:, 1:]+fy[:, :-1],
                          fz[1:]+fz[:-1]), axis=-1)*(.5/H**2)
    mismatch = peak((recovered-velocity)[regular])
    check(mismatch <= 2.e-13, f"velocity/flux mismatch {mismatch} at n={n}")
    if n:
        check(maxdiv <= 1.e-9, f"divergence {maxdiv} at n={n}")
    check(abs(fx[..., 0].sum()-2.) < 1.e-12 and abs(fx[..., -1].sum()-2.) < 1.e-10,
          "wrong flux orientation")
    data = dict(Velocity=velocity, Pressure=pressure, Inlet=inlet, Fx=fx, Fy=fy, Fz=fz, tags=tags)
    # Preserve the absolute pressure gauge and original inlet. The conversion
    # must be reversible on every independently stored physical degree of freedom.
    reverse = lambda x: x[::-1].swapaxes(0, 2)
    check(np.array_equal(reverse(velocity @ TO_NATIVE.T), u[PHYSICAL]) and
          np.array_equal(reverse(inlet @ TO_NATIVE.T), u[:1, 1:-1, 1:-1]) and
          np.array_equal(reverse(pressure), raw["p"][PHYSICAL]) and
          np.array_equal(reverse(tags), raw["nv"][PHYSICAL]) and
          np.array_equal(reverse(fx), q[:-1, 1:-1, 1:-1, 2]) and
          np.array_equal(reverse(fy), q[1:-1, :-1, 1:-1, 1]) and
          np.array_equal(reverse(-fz)[..., 1:], q[1:-1, 1:-1, 1:-1, 0]), "axis round trip")
    return data, dict(advance=n, ti=n-1 if n else None, time=n*DT, maxdiv=maxdiv,
                      velocity_recovery=mismatch, periodic_padding_delta=seam)


def check_inlet(previous, current):
    expected = 2*np.array([1., 0., 0.])-previous["Velocity"][:, :, :1, :]
    return peak(current["Inlet"]-expected)


def audit_archive(weak, strong, work):
    work.mkdir()
    source, steps = archive(weak, 1)
    alternate, strong_steps = archive(strong, 4)
    check(all(source["files"][k] == alternate["files"][k] for k in INPUTS-{"control.dat"}),
          "the two runs do not have the same geometry and seed")
    vector = native_loads(weak)
    check([r["force"] for r in steps] == vector["structure_input"][:, 0].tolist(), "force timing")
    tags = transform(native_arrays(weak, 2)["nv"][PHYSICAL])
    check(np.isin(tags, [0., 1., 3.]).all() and [int((tags == t).sum()) for t in (0, 1, 3)]
          == [5792, 144, 208], "unexpected native mask")
    check(np.array_equal(projected_area(tags), [.625, .625, 0.]), "wrong periodic footprint")
    records = []
    previous = None
    for n in range(2, 5):
        values, diagnostics = fields(weak, n, tags)
        if previous is not None:
            diagnostics["inlet_history_error"] = check_inlet(previous, values)
        previous = values
        diagnostics["field_sha256"] = {
            k: digest(weak/f"{k}field{n-1:06d}_0.dat") for k in VECTORS}
        diagnostics["available_load_for_next_advance"] = n < ADVANCES
        diagnostics["accepted_printed"] = {k: steps[n-1][k] for k in ("position", "velocity")}
        records.append(diagnostics)
    stale = [max(abs(y["position_history"][2]-x["position"]),
                 abs(y["velocity_history"][2]-x["velocity"])) for x, y in zip(strong_steps, strong_steps[1:])]
    check(all(x > 0 for x in stale), "missing stale-history counterexample")
    report = dict(status="BLOCKED_MISSING_STATE", records=records,
                  weak_structure_tables=0, strong_adjacent_history_error=stale,
                  missing=["Post-interpolation seed and first advanced fields",
                           "Full-precision weak accepted states and their preceding physical states",
                           "Pre-normalization integrated forces and full-precision moments",
                           "End-of-step-four next load"],
                  excluded="Strong tables describe another trajectory and contain stale histories.")
    write_json(work/"archive.json", report)
    print(report["status"], "weak fields 2,3,4", flush=True)
    return tags, steps


def read_states(directory, steps):
    raw = np.loadtxt(directory/"joint-state.dat")
    check(raw.shape == (5, 58) and np.isfinite(raw).all() and np.array_equal(raw[:, 0], np.arange(5)),
          "incomplete native structure snapshots")
    check(np.all(raw[:, 1:7] == [2., .1, .01, -.25, 0., 0.]), "changed structure parameters or center")
    levels = raw[:, 7:55].reshape(5, 8, 6)
    check(np.all(levels[:, 4:] == 0) and np.all(levels[:, :4, :4] == 0), "unexpected angular/lateral motion")
    check(np.array_equal(levels[1:, 1], levels[:-1, 0]), "weak S_old is not the preceding S_new")
    check(all(float(f"{levels[n, 0, 4]:.6e}") == row["position"] and
              float(f"{levels[n, 0, 5]:.6e}") == row["velocity"]
              for n, row in enumerate(steps, 1)), "observed state and native log disagree")
    return raw, levels


def read_loads(base, extra):
    record = np.loadtxt(extra/"joint-load.dat")
    printed = np.loadtxt(extra/"Force_Coeff_SI00_0.dat")
    moments = np.loadtxt(extra/"Momt_Coeff_SI00_0.dat")
    check(record.shape == (5, 14) and np.isfinite(record).all() and
          np.array_equal(record[:, 0], np.arange(5)) and not record[:, 1].any(), "bad force timing")
    check(np.array_equal(record[:4], np.loadtxt(base/"joint-load.dat")), "load changed in extension")
    raw, areas, scaled, moment = (record[:, k:k+3] for k in (2, 5, 8, 11))
    check(np.all(areas == [0., .625, .625]), "unexpected native area")
    expected = raw.copy()
    active = np.abs(areas) > 1.e-6
    expected[active] = expected[active]/areas[active]*2.
    check(np.array_equal(scaled, expected), "incorrect native area scaling")
    for exact, text in ((scaled, printed[:, 1:4]), (areas, printed[:, 7:10]), (moment, moments[:, 1:4])):
        check(np.array_equal(np.char.mod("%.6e", exact).astype(float), text), "native load rounding")
    return raw @ TO_NATIVE, areas[:, [2, 1, 0]], scaled @ TO_NATIVE, -(moment @ TO_NATIVE)


def convert(weak, base, extra, tags, steps, work, *, controlled_wall=False):
    work.mkdir()
    raw, levels = read_states(base, steps)
    states = levels[:, 0].reshape(5, 3, 2).transpose(0, 2, 1) @ TO_NATIVE
    integrated, areas, inputs, at_reference = read_loads(base, extra)
    about_body = at_reference-np.cross(states[:, 0], integrated)
    nodes, faces = surface(weak/"ibmdata00")
    with (work/"cylinder.ucd").open("x") as stream:
        stream.write("# Converted VWiS surface\n# (x,y,z)=(K,J,-I)\n# Reference pose\n130 256 0 0 0\n")
        for i, point in enumerate(nodes @ TO_NATIVE, 1):
            print(i, *[format(v, ".17g") for v in point], file=stream)
        for face in faces:
            print(*face, file=stream)
    check(np.array_equal(surface(work/"cylinder.ucd")[0] @ TO_NATIVE.T, nodes), "mesh transfer")
    records, previous = [], None
    for n in range(5):
        data, item = fields(base, n, tags)
        item["native_memory"] = dict(
            zip(("S_new", "S_old", "S_real", "S_realm1", "S_ang_n", "S_ang_o", "S_ang_r", "S_ang_rm1"),
                levels[n].tolist()))
        item["native_memory"]["M_real"] = raw[n, -3:].tolist()
        if n:
            item["inlet_history_error"] = check_inlet(previous, data)
            item["accepted_history"] = dict(current=states[n].tolist(), prior=states[n-1].tolist(),
                previous_moment=about_body[n-1].tolist(), force=integrated[n].tolist(),
                projected_area=areas[n].tolist(), structure_input=inputs[n].tolist(),
                moment=about_body[n].tolist(), moment_at_reference=at_reference[n].tolist(),
                load_source="five" if n == ADVANCES else "four", cn_seed=False)
            # The original loop omits the structure history shift. In the
            # controlled wall run the probe follows that shift, so S_realm1
            # is the preceding accepted state and S_real is current.
            previous_slot = 3 if controlled_wall else 2
            item["native_previous_state_error"] = peak(levels[n, previous_slot]-levels[n-1, 0])
            out = work/f"fields-{n}.npz"
            np.savez(out, **data)
            with np.load(out, allow_pickle=False) as disk:
                check(all(np.array_equal(disk[key], value) for key, value in data.items()), "field round trip")
            item["fields_sha256"] = digest(out)
        previous = data
        records.append(item)
    report = dict(status="OBSERVED_NATIVE_STATES", restartable=False, dt=DT, records=records,
                  center=LOAD_CENTER.tolist(), mesh_sha256=digest(work/"cylinder.ucd"),
                  native_axes_to_amrex=["K", "J", "-I"], motion="streamwise translation only",
                  state_layout="rows are displacement and velocity, columns are x, y, z",
                  field_layout="float64 z,y,x,component (vector fields) or z,y,x (scalar fields)",
                  limitation="Supplementary trajectory data only. No AMReX checkpoint or continuation test.")
    if controlled_wall:
        report["control"] = "wall"
        check(all(r["native_previous_state_error"] == 0 for r in records[1:]),
              "stale wall control history")
    write_json(work/"states.json", report)
    check(max(r["inlet_history_error"] for r in records[1:]) <= 2.e-13, "inlet history mismatch")
    print(report["status"], [(r["advance"], r.get("native_previous_state_error")) for r in records])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weak", "strong", "work"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--source", type=Path, help="original vwis2.0 directory for instrumented build")
    parser.add_argument("--observed", type=Path, help="existing completed probe directory for read-only audit")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs <= 0 or (args.source and args.observed):
        parser.error("positive job count and at most one of --source or --observed required")
    weak, strong, work = args.weak.resolve(), args.strong.resolve(), args.work.resolve()
    work.mkdir(parents=True)
    tags, steps = audit_archive(weak, strong, work/"archive")
    if args.source:
        base, extra = probe(weak, args.source, work/"probe", args.jobs)
    elif args.observed:
        from joint_state_probe import check_observed
        base, extra = check_observed(weak, args.observed.resolve())
    else:
        return
    convert(weak, base, extra, tags, steps, work/"observed")


if __name__ == "__main__":
    main()
