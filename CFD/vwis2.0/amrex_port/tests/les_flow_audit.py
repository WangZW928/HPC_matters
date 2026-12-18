#!/usr/bin/env python3
"""Exercise the production LES controls, accepted old fields, and restarts."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import tempfile


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(work, name, executable, launch, base, controls, prefix="", rejection=None, preserve=False):
    directory = work / name
    directory.mkdir()
    report = directory / "run.json"
    if preserve:
        report.write_text('{"previous_report":true}\n')
    options = {**base, **controls}
    command = [*launch, str(executable), *(f"{prefix}{key}={value}" for key, value in options.items())]
    (directory / "command.json").write_text(json.dumps(command) + "\n")
    log = directory / "run.log"
    with log.open("w") as output:
        result = subprocess.run(command, cwd=directory, stdout=output, stderr=subprocess.STDOUT, timeout=90)
    require(not list(directory.glob("*.staging-*")), f"{name}: staging files remain")
    if rejection:
        require(result.returncode != 0 and rejection in log.read_text(),
                f"{name}: expected {rejection!r}; see {log}")
        require(report.read_text() == '{"previous_report":true}\n' if preserve else not report.exists(),
                f"{name}: failed step published a report")
        require(not (directory / "fields.csv").exists(), f"{name}: failed step published fields")
        return None
    require(result.returncode == 0 and report.is_file(), f"{name}: see {log}")
    data = json.loads(report.read_text())
    ranks = int(launch[-1]) if launch else 1
    require(data.get("ranks", data.get("nprocs")) == ranks, f"{name}: MPI rank count differs from the launch")
    return data


def compare(expected, observed, label, tolerance=1e-9, floor=1e-4):
    require(len(expected) == len(observed) and len(expected) > 0, f"{label}: wrong number of values")
    error = math.dist(expected, observed)
    scale = max(math.hypot(*expected), floor)
    require(math.isfinite(error) and error <= tolerance * scale,
            f"{label}: L2 difference {error:.5e}, scale {scale:.5e}")


def accepted_rows(report, first, last, model, method, compact=False, statistics=True):
    require(report["initial_step"] == first and report["stop_after"] == last
            and report["time_scheme"] == method, "wrong run extent or time scheme")
    configuration = report.get("les")
    require(configuration["model"] == model if model != "none" else configuration is None,
            "wrong LES provenance")
    rows = report["series"]
    if compact:
        initial, *rows = rows
        require(initial["step"] == first and "les" not in initial, "initial row contains advance diagnostics")
    require([row["step"] for row in rows] == list(range(first + 1, last + 1)), "accepted steps missing")
    dt = report["dt"]
    for row in rows:
        step = row["step"]
        bdf2 = method == "vwis_bdf2" and step > 1
        pressure_time = dt * (step if bdf2 else step - .5)
        require(row["advance_status"] == "Converged"
                and row["time_coefficient"] == (1.5 if bdf2 else 1)
                and math.isclose(row["pressure_time"], pressure_time, rel_tol=0, abs_tol=1e-16),
                f"step {step}: wrong accepted pressure layer")
        if model == "none" or not statistics:
            require("les" not in row, f"step {step}: unexpected LES statistics")
            continue
        les = row["les"]
        require(math.isclose(les["time"], (step - 1) * dt, rel_tol=0, abs_tol=1e-16),
                f"step {step}: LES evaluation clock is not the incoming velocity endpoint")
        require(0 <= les["cs2_min"] <= les["cs2_max"]
                and 0 <= les["eddy_viscosity_min"] <= les["eddy_viscosity_max"]
                and math.isfinite(les["modeled_dissipation"]) and les["modeled_dissipation"] >= 0,
                f"step {step}: invalid LES extrema or dissipation")
        work = les["discrete_work"], les["interior_work"], les["boundary_work"]
        scale = max(1e-14, *map(abs, work))
        require(abs(work[0] - sum(work[1:])) <= 2e-11 * scale
                and abs(les["work_residual"]) <= 2e-11 * scale
                and math.isfinite(les["outlet_work"]), f"step {step}: inconsistent SGS work")
    if model != "none" and statistics:
        require(max(row["les"]["eddy_viscosity_max"] for row in rows) > 1e-7,
                f"{method}: nontrivial flow did not activate SGS")
    return rows


def csv_fields(path):
    with path.open() as stream:
        rows = list(csv.reader(stream))
    require(len(rows) == 217 and len(rows[0]) == 12, f"{path}: incomplete fields")
    return rows[0], [list(map(float, row)) for row in rows[1:]]


def compare_flow_fields(a, b):
    names, old = csv_fields(a)
    actual_names, new = csv_fields(b)
    require(names == actual_names, "restart changed the production field schema")
    for name, expected, observed in zip(names, zip(*old), zip(*new)):
        compare(expected, observed, name, tolerance=1e-8 if name in ("P_half", "P_aligned") else 1e-10)


def flow_audit(work, executable, launch):
    base = dict(steps=3, dt=.01, viscosity=0, field_file="fields.csv", report_file="run.json")
    check = work / "flow-les-chk"
    old_check = work / "flow-no-les-chk"

    def flow(name, rejection=None, preserve=False, **options):
        return run(work, name, executable, launch, base, options, "avwis.", rejection, preserve)

    off = flow("flow-off", stop_after=1, checkpoint_file=old_check)
    require((old_check / "Header").read_text().splitlines()[0] == "avwis-general-checkpoint-v1",
            "disabled model changed the checkpoint format")
    accepted_rows(off, 0, 1, "none", "coupled_cn")
    resumed_off = flow("flow-off-restart", restart_file=old_check, les_model="none")
    accepted_rows(resumed_off, 1, 3, "none", "coupled_cn")
    dynamic = dict(les_model="dynamic", les_filter="ik", les_average="i", nonlinear_solver="anderson")
    direct = flow("flow-dynamic", **dynamic, verify_rollback=1)
    direct_rows = accepted_rows(direct, 0, 3, "dynamic", "coupled_cn")
    require(direct["rollback_verified"] and direct["les"]["filter"] == "ik"
            and direct["les"]["average"] == "i", "dynamic controls or rollback missing")
    _, field_off = csv_fields(work / "flow-off-restart" / "fields.csv")
    _, field_les = csv_fields(work / "flow-dynamic" / "fields.csv")
    require(max(math.dist(a[6:9], b[6:9]) for a, b in zip(field_off, field_les)) > 1e-6,
            "pure SGS did not change the production velocity")
    split = flow("flow-dynamic-split", **dynamic, max_grid_size=6, stop_after=1, checkpoint_file=check)
    accepted_rows(split, 0, 1, "dynamic", "coupled_cn")
    require((check / "Header").read_text().splitlines()[0] == "avwis-general-checkpoint-v3",
            "LES checkpoint has no versioned configuration")
    bad = work / "unpublished-chk"
    flow("flow-failed-step", **dynamic, restart_file=check, max_iterations=0,
         checkpoint_file=bad, rejection="status=IterationLimit", preserve=True)
    require(not bad.exists(), "rejected advance published a checkpoint")
    resumed = flow("flow-dynamic-restart", **dynamic, restart_file=check,
                   pressure_preconditioner="geometric_mg", les_statistics=0)
    accepted_rows(resumed, 1, 3, "dynamic", "coupled_cn", statistics=False)
    require(resumed["pressure_preconditioner"] == "geometric_mg" and
            split["box_count"] < direct["box_count"] and direct_rows[-1]["les"]["modeled_dissipation"] > 0,
            "alternate preconditioner, changed box layout, or model dissipation not exercised")
    compare_flow_fields(work / "flow-dynamic" / "fields.csv", work / "flow-dynamic-restart" / "fields.csv")

    flow("flow-enable-at-restart", **dynamic, restart_file=old_check, rejection="contract mismatch")
    flow("flow-disable-at-restart", restart_file=check, rejection="contract mismatch")
    flow("flow-change-model", restart_file=check, les_model="smagorinsky", rejection="contract mismatch")
    for key, value in dict(les_filter="full", les_average="local",
                           les_max_cs2=.3, les_epsilon=1e-6).items():
        flow(f"flow-change-{key}", **{**dynamic, key: value}, restart_file=check,
             rejection="contract mismatch")
    for key, value in dict(les_model="lagrangian", les_filter="j", les_average="ij").items():
        flow(f"flow-invalid-{key}", **{**dynamic, key: value}, rejection=key)
    for key, value in dict(les_cs2=-1, les_max_cs2=-1, les_epsilon=0).items():
        flow(f"flow-invalid-{key}", **{**dynamic, key: value}, rejection="LES requires finite")
    for key in ("local_conservation", "energy_constraint", "audit_energy_budget"):
        flow(f"flow-incompatible-{key}", **dynamic, **{key: 1}, rejection="LES requires")
    flow("flow-constant-with-filter", les_model="smagorinsky", les_filter="ik", rejection="LES filter and averaging")
    flow("flow-nonfinite", **{**dynamic, "les_cs2": "nan"}, rejection="LES requires finite")
    native = flow("flow-native-rollback", time_scheme="vwis_bdf2", les_model="smagorinsky",
                  verify_rollback=1)
    accepted_rows(native, 0, 3, "smagorinsky", "vwis_bdf2")
    require(native["rollback_verified"], "BDF2 lost the rollback and previous flux history check")
    flow("flow-disabled-coefficient", les_cs2=.02, rejection="les_cs2")
    flow("flow-constant-with-clamp", les_model="smagorinsky", les_max_cs2=.3, rejection="les_max_cs2")
    flow("flow-constant-with-epsilon", les_model="smagorinsky", les_epsilon=1e-6, rejection="les_epsilon")
    flow("flow-dynamic-with-constant", **dynamic, les_cs2=.02, rejection="les_cs2")


def make_channel_seed(path, shape):
    nx, ny, nz = shape

    def potential(i, j, k, d):
        if j in (0, ny) or k in (0, nz):
            return 0
        x, y, z = 2 * math.pi * (i % nx) / nx, math.pi * j / ny, math.pi * k / nz
        return .002 * math.sin(x + [.2, .9, 1.7][d] + z) * math.sin(y)**2 * math.sin(z)**2

    # Uniform throughflow plus the discrete curl of an edge-integrated vector
    # potential. The perturbation has zero normal flux on all physical sides.
    face = []
    for d in range(3):
        field = []
        a, b = (d + 1) % 3, (d + 2) % 3
        dims = [n + (axis == d) for axis, n in enumerate(shape)]
        for k in range(dims[2]):
            for j in range(dims[1]):
                for i in range(dims[0]):
                    p, pa, pb = [i, j, k], [i, j, k], [i, j, k]
                    pa[a] += 1
                    pb[b] += 1
                    field.append((1 / (nx * ny) if d == 2 else 0)
                                 + (potential(*pa, b) - potential(*p, b))
                                 - (potential(*pb, a) - potential(*p, a)))
        face.append(field)
    path.write_text("\n".join(format(v, ".17g") for field in face for v in field) + "\n")
    velocity = []
    for d in range(3):
        ni, nj = nx + (d == 0), ny + (d == 1)
        stride = [1, ni, ni * nj][d]
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    at = (k * nj + j) * ni + i
                    velocity.append(.5 * (face[d][at] + face[d][at + stride]) * math.prod(shape) / shape[d])
    return velocity


def check_channel_fields(row, shape, incoming, model, controls):
    les = row["les"]
    nx, ny, nz = shape
    size = math.prod(shape)
    for key, count in dict(cs2=size, eddy_viscosity=size, strain_magnitude=size, stress=6 * size,
                           traction_i=3 * (nx + 1) * ny * nz, traction_j=3 * nx * (ny + 1) * nz,
                           traction_k=3 * nx * ny * (nz + 1)).items():
        require(len(les[key]) == count and all(map(math.isfinite, les[key])),
                f"wrong shape or invalid {key}")
    if model == "dynamic":
        for key in ("lm", "mm"):
            require(len(les[key]) == size and all(map(math.isfinite, les[key])), f"bad dynamic {key}")
        require(max(les["cs2"]) <= controls["max_cs2"], "dynamic Cs2 exceeded its clamp")
    else:
        require(all(c == controls["cs2"] for c in les["cs2"]) and "lm" not in les and "mm" not in les,
                "constant model used the wrong coefficient or produced dynamic contractions")

    # Check the old reconstructed endpoint independently on this Cartesian
    # fixture, including the one-sided gradient on each physical boundary.
    strain = []
    cell_work = []
    symmetric = [[] for _ in range(6)]
    traction = [les[f"traction_{axis}"] for axis in "ijk"]
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                p = (i, j, k)
                cell = (k * ny + j) * nx + i
                force = [0, 0, 0]
                for d, faces in enumerate(traction):
                    ni, nj, nk = (n + (axis == d) for axis, n in enumerate(shape))
                    cell_face = (k * nj + j) * ni + i
                    stride = [1, ni, ni * nj][d]
                    for c in range(3):
                        low = c * ni * nj * nk + cell_face
                        force[c] += faces[low + stride] - faces[low]
                cell_work.append(sum(force[c] * incoming[c * size + cell] for c in range(3)))
                grad = []
                for c in range(3):
                    slopes = []
                    for d, n in enumerate(shape):
                        lo, hi = list(p), list(p)
                        lo[d] = (p[d] - 1) % n if d == 0 else max(0, p[d] - 1)
                        hi[d] = (p[d] + 1) % n if d == 0 else min(n - 1, p[d] + 1)
                        at_lo = ((c * nz + lo[2]) * ny + lo[1]) * nx + lo[0]
                        at_hi = ((c * nz + hi[2]) * ny + hi[1]) * nx + hi[0]
                        scale = n / (2 if d == 0 else hi[d] - lo[d])
                        slopes.append(scale * (incoming[at_hi] - incoming[at_lo]))
                    grad.append(slopes)
                matrix = [.5 * (grad[c][d] + grad[d][c]) for c in range(3) for d in range(c, 3)]
                for out, value in zip(symmetric, matrix):
                    out.append(value)
                strain.append(math.sqrt(2 * sum(weight * value**2 for weight, value in
                                                zip((1, 2, 2, 1, 2, 1), matrix))))
    compare(strain, les["strain_magnitude"], "incoming velocity strain", tolerance=2e-11)
    compare([math.fsum(cell_work)], [les["discrete_work"]], "work from exported face traction", tolerance=2e-11)
    eddy = [cs * size**(-2/3) * s for cs, s in zip(les["cs2"], strain)]
    compare(eddy, les["eddy_viscosity"], "eddy viscosity", tolerance=2e-11)
    compare([2 * nu * s for component in symmetric for nu, s in zip(eddy, component)],
            les["stress"], "modeled stress", tolerance=2e-11)
    dissipation = math.fsum(nu * s**2 / size for nu, s in zip(eddy, strain))
    compare([dissipation], [les["modeled_dissipation"]], "modeled dissipation", tolerance=2e-11)


def compare_channel_restart(original_rows, resumed_rows):
    require(len(original_rows) == len(resumed_rows), "wrong number of channel restart rows")
    for original, row in zip(original_rows, resumed_rows):
        for key in ("velocity", "pressure", "flux_i", "flux_j", "flux_k"):
            compare(original[key], row[key], f"channel restart {key}",
                    tolerance=1e-6 if key == "pressure" else 1e-9)
        for key, value in original["les"].items():
            if isinstance(value, list):
                compare(value, row["les"][key], f"channel restart {key}")


def channel_audit(work, executable, launch):
    seed = work / "seed.dat"
    shape = (4, 6, 8)
    incoming = make_channel_seed(seed, shape)
    base = dict(analytic_fixture=1, dt=.0002, viscosity=.01, steps=3, report="run.json", box_size=4)

    def channel(name, rejection=None, fresh=True, **options):
        return run(work, name, executable, launch,
                   {**base, **({"initial_faces": seed} if fresh else {})}, options, rejection=rejection)

    cn = dict(time_scheme="vwis_cn", nonlinear_solver="picard")
    off = channel("channel-off", **cn)
    accepted_rows(off, 0, 3, "none", "vwis_cn")
    smag = channel("channel-smagorinsky", **cn, les_model="smagorinsky")
    rows = accepted_rows(smag, 0, 3, "smagorinsky", "vwis_cn")
    require(math.dist(rows[0]["old_momentum_rate_flux_i"],
                      off["series"][0]["old_momentum_rate_flux_i"]) > 1e-6,
            "SGS did not contribute to the old CN momentum rate")
    prior = incoming
    for row in rows:
        check_channel_fields(row, shape, prior, "smagorinsky", smag["les"])
        prior = row["velocity"]
    cn_check = work / "channel-cn-les-chk"
    split = channel("channel-cn-split", **cn, les_model="smagorinsky", box_size=3,
                    stop_after=1, checkpoint_file=cn_check)
    accepted_rows(split, 0, 1, "smagorinsky", "vwis_cn")
    resumed = channel("channel-cn-restart", **cn, les_model="smagorinsky", fresh=False, restart_file=cn_check)
    compare_channel_restart(rows[1:], accepted_rows(resumed, 1, 3, "smagorinsky", "vwis_cn"))
    channel("channel-cn-reject-coefficient", **cn, les_model="smagorinsky", les_cs2=.02,
            fresh=False, restart_file=cn_check, rejection="contract mismatch")

    mode = dict(time_scheme="vwis_bdf2", les_model="dynamic", vwis_zero_padded_outlet_corners=1)
    full = channel("channel-dynamic", **mode)
    rows = accepted_rows(full, 0, 3, "dynamic", "vwis_bdf2")
    prior = incoming
    for row in rows:
        check_channel_fields(row, shape, prior, "dynamic", full["les"])
        prior = row["velocity"]
    require(rows[0]["les"]["cs2_min"] == 0 and rows[0]["les"]["cs2_max"] == full["les"]["max_cs2"],
            "the dynamic fixture did not exercise both clamps")
    padded = channel("channel-padded", **{**mode, "vwis_zero_padded_outlet_corners": 0},
                     steps=1, vwis_zero_padded_restart=1)
    padded_old = accepted_rows(padded, 0, 1, "dynamic", "vwis_bdf2")[0]
    check_channel_fields(padded_old, shape, incoming, "dynamic", padded["les"])
    require(math.dist(rows[0]["les"]["cs2"], padded_old["les"]["cs2"]) > 1e-6,
            "zero-padded native restart did not reach the old dynamic filter")

    compact = channel("channel-compact", **mode, compact_report=1)
    for original, row in zip(rows, accepted_rows(compact, 0, 3, "dynamic", "vwis_bdf2", compact=True)):
        stats = {k: v for k, v in original["les"].items() if isinstance(v, (float, int))}
        require(stats.keys() == row["les"].keys(), "compact LES statistics have different keys")
        compare(list(stats.values()), [row["les"][key] for key in stats], "compact LES statistics",
                tolerance=2e-12)

    check = work / "channel-les-chk"
    split = channel("channel-split", **mode, box_size=3, stop_after=1, checkpoint_file=check)
    accepted_rows(split, 0, 1, "dynamic", "vwis_bdf2")
    resumed = channel("channel-restart", **mode, fresh=False, restart_file=check,
                      pressure_preconditioner="geometric_mg")
    compare_channel_restart(rows[1:], accepted_rows(resumed, 1, 3, "dynamic", "vwis_bdf2"))
    channel("channel-audit-reject", **cn, les_model="smagorinsky", compact_report=1,
            audit_discrete_work=1, rejection="LES is incompatible with audit_discrete_work")


def parse_audit_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--flow", type=Path, required=True)
    parser.add_argument("--channel", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--mpi-exec")
    parser.add_argument("--ranks", type=int, default=1)
    args = parser.parse_args()
    if args.ranks < 1 or (args.ranks > 1 and not args.mpi_exec):
        parser.error("multiple ranks require --mpi-exec")
    launch = [args.mpi_exec, "-n", str(args.ranks)] if args.mpi_exec else []
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=args.work.resolve(), prefix="run-"))
    return args, work, launch


def main():
    args, work, launch = parse_audit_args(__doc__)
    flow_audit(work, args.flow.resolve(), launch)
    channel_audit(work, args.channel.resolve(), launch)
    print(f"LES flow audit passed in {work}")


if __name__ == "__main__":
    main()
