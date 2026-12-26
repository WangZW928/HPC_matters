#!/usr/bin/env python3
"""Recover the original -imm 1 static IBM velocity on each saved flux field.

Use --pair with a uniform ibm_replay.py case run with --channel-stage-trace.
Supply an additional --instrumented pair generated with --ibm-interpolation-trace
to replay the original stencil and flux formation. Both inputs are read-only.
"""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from ibm_replay import (ADVANCES, DT, H, NATIVE_SIZE, TO_NATIVE, amrex_fields, check,
                        digest, write_json)
from taylor_green import read_native

ACTIVE = (slice(1, -1),)*3
LIMIT = 2e-13


def peak(a):
    return float(np.max(np.abs(a), initial=0.))


def close(diff, label):
    result = peak(diff)
    check(np.isfinite(diff).all() and result <= LIMIT, f"{label}: Linf {result}")
    return result


class Fields:
    """Native arrays have physical indices K,J,I and vector components I,J,K."""

    def __init__(self, pair):
        self.root = pair / "native"
        m = json.loads((pair / "inputs.json").read_text())
        check(m["seed"] == "uniform" and m["native_size"] == list(NATIVE_SIZE)
              and m["spacing"] == H and m["dt"] == DT and m["native_advances"] == ADVANCES
              and m["legacy_xyz_from_amrex"] == TO_NATIVE.tolist(), "wrong IBM replay case")
        for name, expected in m["input_sha256"].items():
            check(digest(pair / name) == expected, "changed input " + name)
        check("-imm 1" in (self.root / "control.dat").read_text().splitlines(),
              "requires -imm 1")
        self.tags = self.cell("nvfield", 1, 1)
        check(np.isin(self.tags, (0, 1, 3)).all() and
              [int((self.tags == n).sum()) for n in (0, 1, 3)] == [5792, 144, 208],
              "unexpected cylinder tags")
        self.regular, self.forced, self.solid = [self.tags == n for n in (0, 1, 3)]

    def raw(self, name, step=0, ncomp=3):
        path = self.root / f"{name}{step:06d}_0.dat"
        return read_native(path, NATIVE_SIZE, ncomp).astype(float)

    def cell(self, name, step=0, ncomp=3):
        return self.raw(name, step, ncomp)[ACTIVE]


def centered_flux(q):
    components = []
    for n in range(3):
        axis = 2-n
        lower = list(ACTIVE)
        lower[axis] = slice(None, -2)
        lo = q[tuple(lower)][..., n].copy()
        hi = q[ACTIVE][..., n]
        if n == 0:
            lo[..., 0] = hi[..., -1]  # periodic I face at mx-2
        components.append((lo+hi) * (.5/H**2))
    return np.stack(components, axis=-1)


def recover(fields, flux, previous):
    result = centered_flux(flux)
    result[fields.forced] = previous[fields.forced]
    result[fields.solid] = 0.
    return result


def stages(pair, fields):
    """Original unmodified traces are the reference for all four advances."""
    rows = []
    initial = fields.cell("stage-velocity-old")
    for ti in range(ADVANCES):
        old = fields.cell("stage-velocity-old", ti)
        q = fields.raw("stage-flux-corrected", ti)
        saved = (fields.cell("stage-velocity-old", ti+1) if ti == 0
                 else fields.cell("ufield", ti))
        raw = centered_flux(q)
        forced = fields.forced
        delta = raw[forced]-saved[forced]
        row = {
            "ti": ti,
            "old_local_linf": close(old-fields.cell("stage-velocity-local-old", ti), "local old"),
            "forced_drift_linf": close(saved[forced]-initial[forced], "forced drift"),
            "solid_linf": close(saved[fields.solid], "solid"),
            "regular_recovery_linf": close((raw-saved)[fields.regular], "regular recovery"),
            "full_recovery_linf": close(recover(fields, q, old)-saved, "full recovery"),
            "centered_forced_linf": peak(delta),
            "centered_forced_vector_rms": float(np.sqrt(np.mean(np.sum(delta*delta, axis=-1)))),
            "centered_forced_changed": int((np.max(abs(delta), axis=-1) > LIMIT).sum()),
        }
        if ti:
            close(fields.cell("nvfield", ti, 1)-fields.tags, "moving tags")
            close((fields.raw("vfield", ti)-q)[ACTIVE], "flux output")
        if ti+1 < ADVANCES:
            close(fields.cell("stage-velocity-old", ti+1)-saved, "next old")
        if (pair / "amrex/frames").exists():
            u, _, tags = amrex_fields(pair / "amrex", ti+1)
            close(tags[::-1].swapaxes(0, 2)-fields.tags, "AMReX tags")
            row["separate_amrex_run_forced_linf"] = peak(
                (u[::-1].swapaxes(0, 2) @ TO_NATIVE.T - saved)[forced])
        rows.append(row)
    return rows


def reference_files(reference, instrumented):
    names = ("stage-velocity-old", "stage-velocity-local-old", "stage-flux-corrected",
             "stage-predictor-clipped", "stage-predictor-repaired", "stage-pressure",
             "stage-phi", "ufield", "vfield", "pfield", "nvfield")
    count = 0
    for ti in range(ADVANCES):
        for prefix in names:
            name = f"{prefix}{ti:06d}_0.dat"
            check((reference.root/name).read_bytes() == (instrumented.root/name).read_bytes(),
                  f"instrumentation changed {name}")
            count += 1
    return count


def initial_replay(fields):
    rows = [s.split()[1:] for s in (fields.root/"original.log").read_text().splitlines()
            if s.startswith("REPLAY_IBM_POINT ")]
    check(len(rows) == 144 and all(len(r) == 29 for r in rows), "incomplete IBM trace")
    stencils = np.array(rows, dtype=float)
    check(np.isfinite(stencils).all() and not stencils[:, :2].any(), "wrong IBM point trace")
    tags = fields.raw("stage-ibm-tags", 0, 1)
    close(tags[ACTIVE]-fields.tags, "initial tag map")
    before = fields.raw("stage-ibm-before")
    donors = fields.raw("stage-ibm-donors")
    expected = before.copy()
    touched = np.zeros_like(tags, dtype=bool)
    stats = {"invalid_donors": 0, "zero_weight_invalid": 0, "weight_linf": 0.,
             "sample_linf": 0., "wall_distance_linf": 0., "ray_linf": 0.}
    for row in stencils:
        cell = row[2:5]
        check(np.array_equal(cell, cell.astype(int)) and np.all((cell >= 1) & (cell <= NATIVE_SIZE)),
              "invalid forced point")
        p = tuple(cell[::-1].astype(int))
        check(tags[p] == 1 and not touched[p], "missing or duplicate forced point")
        touched[p] = True
        sb, sc = row[6:8]
        wall = row[8:11]
        check(0 < sb < sc, "invalid image distances")
        center = np.array([-.5, -2., -2.])+(cell-.5)*H
        stats["wall_distance_linf"] = max(stats["wall_distance_linf"],
                                           close(np.linalg.norm(center-wall)-sb, "sb"))
        tri = row[11:23].reshape(3, 4)
        ids, weights = tri[:, :3], tri[:, 3]
        check(np.array_equal(ids, ids.astype(int)) and np.all((ids >= 0) & (ids <= np.array(NATIVE_SIZE)+1)),
              "invalid donor address")
        idx = tuple(ids.astype(int).T[::-1])
        stats["weight_linf"] = max(stats["weight_linf"], close(weights.sum()-1., "partition"))
        stats["ray_linf"] = max(stats["ray_linf"],
                                peak(H*(weights @ ids-cell)-(center-wall)*(sc/sb-1.)))
        wall_u = row[23:26]
        close(wall_u, "wall velocity")
        sample = weights @ donors[idx]
        stats["sample_linf"] = max(stats["sample_linf"], close(sample-row[26:29], "sample"))
        bad = tags[idx] > .1
        if bad.any():
            stats["invalid_donors"] += 1
            stats["zero_weight_invalid"] += int(peak(weights[bad]) <= LIMIT)
            expected[p] = 0.
        else:
            expected[p] = wall_u + sb/sc*(sample-wall_u)
    check(np.array_equal(touched[ACTIVE], fields.forced), "point coverage")
    stats["interpolated_linf"] = close((expected-fields.raw("stage-ibm-interpolated"))[ACTIVE],
                                       "initial no-slip interpolation")
    q = fields.raw("stage-ibm-flux-before")
    stats["seed_velocity_linf"] = peak((before-fields.raw("ufield"))[ACTIVE])
    stats["seed_flux_linf"] = peak((q-fields.raw("vfield"))[ACTIVE])
    stats["solid_speed_before_recovery"] = peak(expected[ACTIVE][fields.solid])
    stats["forced_solid_flux_linf"] = 0.
    stats["forced_regular_flux_linf"] = 0.
    for n in range(3):
        right = list(ACTIVE)
        right[2-n] = slice(2, None)
        right = tuple(right)
        a, b = tags[ACTIVE], tags[right]
        mask = (a == 1) | (b == 1)
        value = .5*H**2*(expected[ACTIVE][..., n]+expected[right][..., n])
        q[ACTIVE][..., n][mask] = value[mask]
        for tag, name in ((0, "forced_regular_flux_linf"), (3, "forced_solid_flux_linf")):
            stats[name] = max(stats[name], peak(value[mask & ((a == tag) | (b == tag))]))
    stats["flux_linf"] = close((q-fields.raw("stage-ibm-flux"))[ACTIVE], "initial flux")
    u = recover(fields, q, expected[ACTIVE])
    stats["recovered_linf"] = close(u-fields.cell("stage-ibm-recovered"), "initial recovery")
    stats["first_old_linf"] = close(u-fields.cell("stage-velocity-old"), "first old")
    for ti in range(ADVANCES):
        old = fields.cell("stage-velocity-old", ti)
        q = fields.raw("stage-flux-corrected", ti)
        close(recover(fields, q, old)-fields.cell("stage-velocity-corrected", ti), "post step")
    return stats


def run_probe(args, reference, extra):
    def write(stream, field):
        # Native K,J,I -> AMReX z,y,x, including both physical end faces.
        np.ascontiguousarray(field.swapaxes(0, 2)[::-1], dtype=np.float64).tofile(stream)

    def velocity(stream, values):
        for component in np.moveaxis(values @ TO_NATIVE, -1, 0):
            write(stream, component)

    def flux(stream, q):
        write(stream, q[:-1, 1:-1, 1:-1, 2])
        write(stream, q[1:-1, :-1, 1:-1, 1])
        periodic = q[1:-1, 1:-1, :-1, 0].copy()
        periodic[:, :, 0] = periodic[:, :, -1]
        write(stream, -periodic)

    with tempfile.TemporaryDirectory(dir=args.report.parent) as work:
        fixture = (Path(work)/"fields.bin").resolve()
        with fixture.open("wb") as stream:
            write(stream, reference.tags)
            velocity(stream, extra.cell("stage-ibm-before"))
            flux(stream, extra.raw("stage-ibm-flux-before"))
            velocity(stream, reference.cell("stage-velocity-old"))
            flux(stream, extra.raw("stage-ibm-flux"))
            for ti in range(ADVANCES):
                flux(stream, reference.raw("stage-flux-corrected", ti))
                velocity(stream, extra.cell("stage-velocity-corrected", ti))

            def amrex_cell(ijk):
                i, j, k = ijk
                return [k-1, j-1, NATIVE_SIZE[0]-i]

            initial = extra.raw("stage-ibm-interpolated")
            for line in (extra.root/"original.log").read_text().splitlines():
                if not line.startswith("REPLAY_IBM_POINT "):
                    continue
                row = np.array(line.split()[1:], dtype=np.float64)
                record = amrex_cell(row[2:5])+list(row[6:8])+list(row[8:11] @ TO_NATIVE)
                for donor in row[11:23].reshape(3, 4):
                    record.extend(amrex_cell(donor[:3])+[donor[3]])
                record.append(initial[tuple(row[2:5].astype(int)[::-1])][2])
                np.asarray(record, dtype=np.float64).tofile(stream)
        launch = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
        mesh = (args.pair/"amrex/cylinder.ucd").resolve()
        cmd = launch+[str(args.exe.resolve()), str(fixture), str(mesh)]
        proc = subprocess.run(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=180)
        log = args.report.with_suffix(".log")
        log.write_text(proc.stdout)
        check(proc.returncode == 0, f"AMReX interpolation probe exited {proc.returncode}, see {log}")

    def result(key, count, columns):
        rows = [list(map(float, line.split()[1:])) for line in proc.stdout.splitlines()
                if line.startswith(key+" ")]
        check(len(rows) == count and all(len(r) == len(columns) for r in rows)
              and np.isfinite(rows).all(), "wrong AMReX report for "+key)
        return [dict(zip(columns, row)) for row in rows]
    return {"ranks": args.ranks,
            "initial": result("IBM_INITIAL", 1, ["triangles", "rejected", "velocity_linf", "flux_linf"])[0],
            "stencils": result("IBM_STENCILS", 1, ["donor_index_mismatches", "distance_or_point_linf",
                                                  "weight_linf", "default_changed", "default_linf"])[0],
            "recovery": result("IBM_RECOVERY", ADVANCES, ["ti", "velocity_linf"])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair", type=Path, required=True)
    p.add_argument("--instrumented", type=Path)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--exe", type=Path, help="avwis_ibm_regular_interpolation")
    p.add_argument("--ranks", type=int, default=1)
    args = p.parse_args()
    if args.ranks < 1 or (args.exe and not args.instrumented):
        p.error("use a positive rank count and provide --instrumented with --exe")
    for pair in (args.pair, args.instrumented):
        if pair and pair.resolve() in args.report.resolve().parents:
            p.error("trace directories are read-only")
    if args.report.suffix != ".json":
        p.error("use a .json report destination")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    result = {"velocity_linf_limit": LIMIT, "status": "INCOMPLETE"}
    try:
        reference = Fields(args.pair)
        result["steps"] = stages(args.pair, reference)
        if args.instrumented:
            extra = Fields(args.instrumented)
            result["initial"] = initial_replay(extra)
            result["byte_identical_files"] = reference_files(reference, extra)
        result["status"] = "PASS_NATIVE_FIELD_REPLAY"
        if args.exe:
            result["status"] = "AMREX_REPLAY_FAILED"
            result["amrex"] = run_probe(args, reference, extra)
            result["status"] = "MATCHED_NATIVE_INTERPOLATION"
    finally:
        write_json(args.report, result)
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
