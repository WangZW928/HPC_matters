#!/usr/bin/env python3
"""Measure native CN and BDF2 time refinement from the same evolved MAC state."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from vwis_turbulent_channel_audit import check_mac_restart_source, mac_source_identity

METHODS = ("vwis_cn", "vwis_bdf2")
FIELDS = ("Ucat", "F", "P")
ORDER_RANGE = (1.9, 2.1)
NEAR_WALL_Y_PLUS = 50
WALL_DAMPING_A_PLUS = 26
WALL_DAMPING_FIELDS = ("wall_damping", "wall_damping_a_plus")
# The host-serialized AMReX 26.04 VisMF checkpoint holds one native IEEE
# little-endian binary64 FAB per field on a single box. Both CPU and CUDA
# use this serialization. Reject other layouts and encodings.
FAB_DESCRIPTOR = "((8, (64 11 52 0 1 12 0 1023)),(8, (8 7 6 5 4 3 2 1)))"
NODAL = {"Ucat": (0, 0, 0), "P": (0, 0, 0), "Fx": (1, 0, 0), "Fy": (0, 1, 0), "Fz": (0, 0, 1)}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")


def read_fab(directory, name, mesh):
    require(len(mesh) == 3 and all(type(n) is int and n > 0 for n in mesh),
            f"{directory}/{name}: invalid three-dimensional cell shape")
    components = 3 if name == "Ucat" else 1
    nodal = NODAL[name]
    shape = tuple(n + extra for n, extra in zip(mesh, nodal))
    hi = ",".join(str(n - 1) for n in shape)
    index = ",".join(map(str, nodal))
    box = f"((0,0,0) ({hi}) ({index}))"
    data_name = f"{name}_D_00000"
    header, data = directory / f"{name}_H", directory / data_name
    require(header.is_file() and data.is_file() and not (header.is_symlink() or data.is_symlink()),
            f"{directory}/{name}: missing regular VisMF files")
    expected = ["1", "1", str(components), "0", "(1 0", box, ")", "1", f"FabOnDisk: {data_name} 0"]
    with header.open("rb") as stream:
        actual = [stream.readline(256).decode("ascii").strip() for _ in expected]
    require(actual == expected, f"{header}: expected the single-box VisMF layout and zero ghost cells")
    count = components * math.prod(shape)
    fab_header = f"FAB {FAB_DESCRIPTOR}{box} {components}\n".encode("ascii")
    with data.open("rb") as stream:
        require(os.fstat(stream.fileno()).st_size == len(fab_header) + 8*count and
                stream.read(len(fab_header)) == fab_header,
                f"{data}: unexpected binary64 FAB descriptor or payload length")
        array = np.fromfile(stream, dtype="<f8", count=count)
    require(array.size == count and np.isfinite(array).all(), f"{data}: incomplete or nonfinite field")
    return array.reshape((components, *reversed(shape)))


def wall_damping_metadata(mode):
    require(mode in ("none", "van_driest"), "unknown wall damping mode")
    return {"wall_damping": mode, "wall_damping_a_plus": WALL_DAMPING_A_PLUS} if mode == "van_driest" else {}


def check_report_wall_damping(report, wall_damping):
    damping = wall_damping_metadata(wall_damping)
    schema = "avwis-vwis-turbulent-channel-v2" if damping else "avwis-vwis-turbulent-channel-v1"
    les = report.get("les")
    require(report.get("schema") == schema and
            {key: report[key] for key in WALL_DAMPING_FIELDS if key in report} == damping and
            isinstance(les, dict) and not any(key in les for key in WALL_DAMPING_FIELDS),
            "unexpected native report schema or wall damping configuration")


def check_channel_contract(directory, header, method, wall_damping, report):
    channel = directory.parent / "Channel"
    lines = channel.read_text().splitlines()
    require(len(lines) == 1 and header[6] == f'"mac-tanh-channel" "{lines[0]}"',
            f"{channel}: native contract differs from State/Header")
    tokens = lines[0].split()
    damping = wall_damping_metadata(wall_damping)
    version = "v2" if damping else "v1"
    suffix = [wall_damping, str(WALL_DAMPING_A_PLUS)] if damping else []
    require(len(tokens) == 26 + len(suffix) and tokens[0] == f"avwis-vwis-turbulent-channel-checkpoint-{version}"
            and tokens[26:] == suffix and tokens[19] == method,
            f"{channel}: unexpected native checkpoint scheme or wall damping contract")
    require(header[2].split() == [*tokens[20:26], "vwis-reconstruction-area-v1"],
            f"{channel}: native LES or reconstruction contract differs from State/Header")
    nx, ny, nz = tokens[2:5]
    physical = header[9].split()
    require(header[7].split() == [nx, "1", ny, "0", nz, "1"] and
            len(physical) == 3 and float(physical[0]) == float(tokens[18]) and float(physical[2]) == -1,
            f"{channel}: native mesh or solver contract differs from State/Header")
    if report is not None:
        check_report_wall_damping(report, wall_damping)
        les = report["les"]
        origin = report["initial_checkpoint"]
        geometry_keys = ("lx", "lz", "stretch", "retau")
        origin_diagnostics = ("mac_max_divergence", "mac_bulk_velocity", "mac_kinetic_energy",
                              "plane_moment_max_scaled_error", "wall_shear_max_scaled_error")
        require(tokens[1] == report["run_id"] and [int(n) for n in tokens[2:5]] == report["shape"]
                and [float(x) for x in tokens[5:9]] == [report[k] for k in geometry_keys]
                and float(tokens[10]) == origin["dt"] and tokens[11] == origin["run_id"]
                and int(tokens[12]) == origin["step"]
                and [float(x) for x in tokens[13:18]] == [origin[k] for k in origin_diagnostics]
                and float(tokens[18]) == report["dt"] and float(physical[1]) == report["viscosity"]
                and tokens[20:23] == [les[k] for k in ("model", "filter", "average")]
                and [float(x) for x in tokens[23:26]] == [les[k] for k in ("cs2", "max_cs2", "epsilon")],
                f"{channel}: native contract differs from its accepted run report")


def check_checkpoint(directory, row, method, *, wall_damping="none", report=None):
    path = directory / "Header"
    lines = path.read_text().splitlines()
    require(len(lines) == (13 if method == "vwis_bdf2" else 12) and
            lines[0] == "avwis-general-checkpoint-v4" and lines[1].split()[:1] == [method] and
            lines[3] == "implicit mixing_length" and lines[5] == '"26.04" 3 8 53',
            f"{path}: unexpected native checkpoint contract")
    check_channel_contract(directory, lines, method, wall_damping, report)
    step, t, p = lines[10].split()
    require(int(step) == row["step"] and float(t) == row["time"] and float(p) == row["pressure_time"],
            f"{path}: checkpoint clock differs from its accepted report row")
    return sha256(path)


def weighted_cell_square(values, widths):
    require(values.ndim == 4 and values.shape[2] == len(widths), "cell field does not match the wall-normal mesh")
    mean_square = np.mean(np.square(values), axis=(0, 1, 3))
    return np.sum(mean_square*widths)


def physical_rms(values, widths):
    return float(np.sqrt(weighted_cell_square(values, widths)/sum(widths)))


def align_pressure(lower, upper, widths, t, lo, hi):
    if upper is None:
        require(lo == hi == t, "expected one BDF2 endpoint pressure")
        value = lower.copy()
    else:
        require(lo < t < hi and lower.shape == upper.shape, "CN half-step pressures do not bracket the target")
        weight = (t-lo)/(hi-lo)
        value = lower + weight*(upper-lower)
    means = np.mean(value, axis=(0, 1, 3))
    return value - np.sum(means*widths)/sum(widths)


def endpoint_fields(directory, shape, lx, lz, widths, div_tolerance):
    u = read_fab(directory, "Ucat", shape)
    fx, fy, fz = (read_fab(directory, tag, shape)[0] for tag in ("Fx", "Fy", "Fz"))
    require(np.array_equal(fx[..., 0], fx[..., -1]) and np.array_equal(fz[0], fz[-1]) and
            not np.any(fy[:, (0, -1), :]), "periodic duplicate or stationary wall flux mismatch")
    dx, dz = lx/shape[0], lz/shape[2]
    dy = widths[np.newaxis, :, np.newaxis]
    net = np.diff(fx, axis=2) + np.diff(fy, axis=1) + np.diff(fz, axis=0)
    divergence = float(np.max(np.abs(net/(dx*dy*dz))))
    require(divergence <= div_tolerance, "serialized face flux fails physical continuity")
    reconstructed = (
        .5*(fx[..., 1:] + fx[..., :-1])/(dy*dz),
        .5*(fy[:, 1:, :] + fy[:, :-1, :])/(dx*dz),
        .5*(fz[1:] + fz[:-1])/(dx*dy),
    )
    require(all(np.allclose(actual, expected, rtol=5e-12, atol=5e-12)
                for actual, expected in zip(u, reconstructed)),
            "serialized Ucat does not match the orthogonal MAC reconstruction of native face flux")
    unique_flux = np.concatenate((fx[..., :-1].ravel(), fy.ravel(), fz[:-1].ravel()))
    return {"Ucat": u, "F": unique_flux}, divergence


def order_from_differences(jumps, coarsest_rms, steps, name):
    floor = 512*np.finfo(np.float64).eps*coarsest_rms
    require(math.isfinite(floor) and all(math.isfinite(x) for x in jumps), f"{name}: nonfinite refinement signal")
    triples = []
    for n, (a, b) in enumerate(zip(jumps, jumps[1:])):
        ratio = a/b if min(a, b) > floor else None
        if ratio is not None and (ratio <= 0 or not math.isfinite(ratio)):
            ratio = None
        order = math.log2(ratio) if ratio is not None else None
        triples.append({"steps": list(steps[n:n+3]), "ratio": ratio, "observed_order": order,
                        "second_order": order is not None and ORDER_RANGE[0] <= order <= ORDER_RANGE[1]})
    return {"successive_differences_rms": jumps, "signal_floor_rms": floor, "triples": triples}


def refinement_orders(samples, steps, widths, *, additional_norms=None):
    result = {}
    for name in FIELDS:
        if name == "F":
            def rms(a):
                return float(np.sqrt(np.mean(np.square(a))))
        else:
            def rms(a):
                return physical_rms(a, widths)
        norms = {name: rms, **(additional_norms or {}).get(name, {})}
        jumps = {key: [] for key in norms}
        for left, right in zip(samples, samples[1:]):
            delta = left[name]-right[name]
            for key, norm in norms.items():
                jumps[key].append(norm(delta))
        for key, norm in norms.items():
            result[key] = order_from_differences(jumps[key], norm(samples[0][name]), steps, key)
    return result


def channel_refinement_orders(samples, steps, widths, runs):
    require(len(samples) == len(steps) == len(runs) >= 3, "incomplete near-wall refinement levels")
    geometry = runs[0]
    nx, ny, nz = geometry["shape"]
    require(all(type(n) is int and n > 0 for n in (nx, ny, nz)) and ny >= 2,
            "invalid near-wall cell shape")
    faces = np.asarray(geometry["y_faces"], dtype=float)
    centers = np.asarray(geometry["y_centers"], dtype=float)
    retau, nu = geometry["retau"], geometry["viscosity"]
    require(faces.shape == (ny+1,) and centers.shape == (ny,)
            and np.isfinite(faces).all() and np.isfinite(centers).all()
            and all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in (retau, nu)),
            "invalid near-wall mesh or flow parameters")
    dy = np.diff(faces)
    half_height = (faces[-1]-faces[0])/2
    tolerance = 8*np.finfo(np.float64).eps
    require(np.isfinite(dy).all() and np.all(dy > 0) and math.isclose(half_height, 1, rel_tol=tolerance)
            and np.array_equal(widths, dy) and np.all(faces[:-1] < centers) and np.all(centers < faces[1:])
            and np.array_equal(centers, .5*(faces[:-1]+faces[1:])),
            "invalid near-wall wall-normal geometry or cell midpoints")
    require(math.isclose(retau*nu, 1, rel_tol=tolerance), "near-wall Re_tau and viscosity disagree with unit channel forcing")
    y_plus = retau*(np.minimum(centers-faces[0], faces[-1]-centers)/half_height)
    selected = y_plus <= NEAR_WALL_Y_PLUS
    indices = np.flatnonzero(selected)
    edges = np.flatnonzero(np.diff(np.r_[False, selected, False]))
    slabs = [slice(lo, hi) for lo, hi in zip(edges[::2], edges[1::2])]
    selected_width = float(np.sum(dy[selected]))
    factors = (2*nu/dy[0], -2*nu/dy[-1])
    require(all(math.isfinite(x) and x != 0 for x in factors), "invalid near-wall shear factors")

    def wall_planes(velocity):
        return velocity[0, :, 0, :], velocity[0, :, -1, :]

    def wall_shear_rms(velocity):
        # The two walls have the same x-z face area. Each face in both
        # planes therefore contributes equally to the streamwise shear RMS.
        squares = [np.mean(np.square(scale*plane)) for scale, plane in zip(factors, wall_planes(velocity))]
        return float(np.sqrt(sum(squares)/2))

    def near_cell_rms(values):
        # Slice whole layers selected by the actual center distances. This
        # retains each layer's full physical volume, including at the cutoff.
        square = sum(weighted_cell_square(values[:, :, slab, :], dy[slab]) for slab in slabs)
        return float(np.sqrt(square/selected_width))

    wall_means = []
    geometry_keys = ("shape", "y_faces", "y_centers", "retau", "viscosity")
    for step, fields, row in zip(steps, samples, runs):
        require(all(row[key] == geometry[key] for key in geometry_keys), "near-wall mesh changed between levels")
        velocity, pressure = fields["Ucat"], fields["P"]
        require(velocity.shape == (3, nz, ny, nx) and pressure.shape == (1, nz, ny, nx),
                "near-wall fields do not match the channel mesh")
        means = [float(scale*np.mean(plane)) for scale, plane in zip(factors, wall_planes(velocity))]
        for side, mean in zip(("lower", "upper"), means):
            expected = row[f"wall_shear_{side}"]
            require(type(expected) in (int, float) and math.isfinite(expected) and math.isfinite(mean)
                    and math.isclose(mean, expected, rel_tol=5e-12, abs_tol=5e-12),
                    f"{step} steps: reconstructed {side} wall shear mean disagrees with endpoint report")
        wall_means.append({"steps": step, "lower": means[0], "upper": means[1]})

    additional_norms = {"Ucat": {"wall_shear": wall_shear_rms}}
    if slabs:
        additional_norms["Ucat"]["near_wall_Ucat"] = near_cell_rms
        # Pressure has already been aligned and gauged on the full mesh.
        additional_norms["P"] = {"near_wall_P": near_cell_rms}
    orders = refinement_orders(samples, steps, widths, additional_norms=additional_norms)
    near_fields = {"wall_shear": {"status": "available", **orders.pop("wall_shear")}}
    for name in ("Ucat", "P"):
        near_fields[name] = ({"status": "available", **orders.pop("near_wall_"+name)} if slabs else
                             {"status": "unavailable", "reason": f"no cell center with y+ at most {NEAR_WALL_Y_PLUS}"})
    return orders, {
        "y_plus_limit": NEAR_WALL_Y_PLUS,
        "selected_cell_indices": indices.tolist(),
        "selected_wall_normal_width": selected_width,
        "wall_shear_means": wall_means,
        "fields": near_fields,
        "all_orders_second_order": all(field["status"] == "available"
                                       and all(t["second_order"] for t in field["triples"])
                                       for field in near_fields.values()),
    }


def launch(args, directory, controls):
    directory.mkdir()
    command = [str(args.exe), *controls, "report=run.json", "progress_interval=0"]
    env = os.environ.copy()
    if args.backend == "cuda":
        command.append("amrex.the_arena_init_size=2013265920")
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
    write_json(directory/"command.json", command)
    with (directory/"run.log").open("w") as log:
        run = subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                             timeout=args.timeout, env=env)
    require(run.returncode == 0, f"VWiS failed. See {directory/'run.log'}")
    return json.loads((directory/"run.json").read_text())


def close_time(actual, expected, dt, step):
    return math.isclose(actual, expected, rel_tol=0, abs_tol=64*np.finfo(np.float64).eps*dt*max(1, step)**2)


def check_run(report, args, method, first, last, steps, dt):
    check_report_wall_damping(report, getattr(args, "wall_damping", "none"))
    expect_status = "COMPLETED" if last == steps else "CHECKPOINTED"
    require(report["status"] == expect_status and report["initial_step"] == first
            and report["stop_after"] == last and report["steps"] == steps and report["time_scheme"] == method and report["nonlinear_solver"] == "newton_gmres"
            and report["box_count"] == 1 and report["backend"] == args.backend,
            "unexpected run extent, time method, box layout, or backend")
    require(report["dt"] == dt and report["streamwise_acceleration"] == 1
            and report["pressure_preconditioner"] == args.preconditioner
            and report["initialization"] == ("native_checkpoint" if first else "mac_checkpoint"),
            "driver did not use the requested time step, pressure solve or initialization")
    config = report["les"]
    require(config["model"] == args.les_model and config["time_treatment"] == "implicit"
            and config["wall_treatment"] == "mixing_length" and config["filter"] == args.les_filter
            and config["average"] == ("ik" if args.les_model == "dynamic" else "local"),
            "unexpected LES configuration")
    series = report["series"]
    require([row["step"] for row in series] == list(range(first, last+1)), "missing native endpoint rows")
    if first == 0:
        initial = series[0]
        require(initial["time"] == initial["pressure_time"] == initial["pressure_linf"] == 0
                and initial["fluctuation_kinetic_energy"] > 0, "fixture is not a fresh turbulent velocity endpoint")
    for row, old in zip(series[1:], series):
        step = row["step"]
        bdf2_step = method == "vwis_bdf2" and step > 1
        require(row["advance_status"] == "Converged" and row["time_coefficient"] == (1.5 if bdf2_step else 1.)
                and close_time(row["time"], step*dt, dt, step)
                and close_time(row["pressure_time"], (step if bdf2_step else step-.5)*dt, dt, step)
                and row["les"]["time"] == old["time"] and row["les"]["eddy_viscosity_max"] > 0,
                f"step {step} has the wrong native update, clocks or LES statistics")
    return series[-1]


def run_level(args, work, seed, method, n):
    dt = args.final_time/n
    cn = method == "vwis_cn"
    steps = n + cn
    tag = f"{method}-{n:04d}"
    directory = work/tag
    wall_damping = getattr(args, "wall_damping", "none")
    damping = wall_damping_metadata(wall_damping)
    report = launch(args, directory, [
        f"initial_checkpoint={seed}", f"dt={dt:.17g}", f"steps={steps}", f"stop_after={n}",
        f"box_size={args.box_size}", f"sample_interval={steps}", f"time_scheme={method}",
        "checkpoint_file=endpoint.chk", f"pressure_preconditioner={args.preconditioner}",
        f"les_model={args.les_model}", "les_time=implicit", "les_wall=mixing_length",
        f"les_filter={args.les_filter}", *(["les_average=ik"] if args.les_model == "dynamic" else []),
        *([f"wall_damping={wall_damping}"] if damping else []),
    ])
    row = check_run(report, args, method, 0, n, steps, dt)
    state = directory/"endpoint.chk"/"State"
    checkpoint_sha = check_checkpoint(state, row, method, wall_damping=wall_damping, report=report)
    shape = tuple(report["shape"])
    widths = np.diff(report["y_faces"])
    require(len(widths) == shape[1] and np.isfinite(widths).all() and np.all(widths > 0)
            and math.isclose(sum(widths), 2), "invalid physical wall-normal widths")
    fields, divergence = endpoint_fields(state, shape, report["lx"], report["lz"], widths,
                                         report["solver_options"]["divergence_tolerance"])
    pressure = read_fab(state, "P", shape)
    lo = row["pressure_time"]
    hi = lo
    following_sha = None
    if cn:
        next_dir = work/(tag+"-next")
        # The saved checkpoint selects damping on restart. Do not reapply
        # the command-line choice, so the continuation proves inheritance.
        continued = launch(args, next_dir, [
            f"restart_file={directory/'endpoint.chk'}", f"steps={steps}", f"box_size={args.box_size}",
            f"sample_interval={steps}", "checkpoint_file=following.chk",
            f"pressure_preconditioner={args.preconditioner}",
        ])
        next_row = check_run(continued, args, method, n, steps, steps, dt)
        check_mac_restart_source(report["initial_checkpoint"], continued["initial_checkpoint"])
        require(continued["run_id"] == report["run_id"] and continued["series"][0]["time"] == row["time"]
                and continued["series"][0]["pressure_time"] == lo and continued["y_faces"] == report["y_faces"]
                and continued["les"] == report["les"],
                "CN continuation did not start from the saved physical endpoint")
        next_state = next_dir/"following.chk"/"State"
        following_sha = check_checkpoint(next_state, next_row, method, wall_damping=wall_damping, report=continued)
        require((state.parent/"Channel").read_bytes() == (next_state.parent/"Channel").read_bytes(),
                "CN continuation changed the saved native channel contract")
        hi = next_row["pressure_time"]
        require(close_time(lo, args.final_time-dt/2, dt, n) and close_time(hi, args.final_time+dt/2, dt, n+1),
                "CN pressure endpoints do not straddle the target by half a time step")
        fields["P"] = align_pressure(pressure, read_fab(next_state, "P", shape), widths, args.final_time, lo, hi)
    else:
        require(close_time(lo, args.final_time, dt, n), "BDF2 pressure is not on the final velocity layer")
        fields["P"] = align_pressure(pressure, None, widths, lo, lo, lo)
    metadata = {"steps": n, "dt": dt, "shape": list(shape), "lx": report["lx"], "lz": report["lz"],
                "stretch": report["stretch"], "retau": report["retau"], "viscosity": report["viscosity"],
                "streamwise_acceleration": report["streamwise_acceleration"], "y_faces": report["y_faces"],
                "y_centers": report["y_centers"], "mac_source": report["initial_checkpoint"], "les": report["les"],
                "pressure_bracket": [lo, hi], "velocity_time": row["time"], "max_serialized_divergence": divergence,
                "wall_shear_lower": row["wall_shear_lower"], "wall_shear_upper": row["wall_shear_upper"],
                "report_sha256": sha256(directory/"run.json"), "checkpoint_header_sha256": checkpoint_sha, **damping}
    if following_sha is not None:
        metadata["following_checkpoint_header_sha256"] = following_sha
    return fields, widths, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True, help="avwis_vwis_turbulent_channel executable for the selected backend")
    parser.add_argument("--initial-checkpoint", type=Path, required=True, help="evolved projected MAC checkpoint")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--final-time", type=float, default=.01)
    parser.add_argument("--steps", type=int, nargs="+", default=(8, 16, 32, 64))
    parser.add_argument("--box-size", type=int, default=128)
    parser.add_argument("--les-model", choices=("smagorinsky", "dynamic"), default="smagorinsky")
    parser.add_argument("--les-filter", choices=("full", "ik"), default="full")
    parser.add_argument("--wall-damping", choices=("none", "van_driest"), default="none",
                        help=f"apply optional Van Driest wall damping with fixed A+={WALL_DAMPING_A_PLUS}")
    parser.add_argument("--preconditioner", choices=("geometric_mg", "diagonal", "normal_ldlt"), default="geometric_mg")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--timeout", type=int, default=1800, help="time limit for one executable launch in seconds")
    parser.add_argument("--require-second-order", action="store_true",
                        help="fail unless every full-domain Ucat, F and P order is in [1.9,2.1]")
    parser.add_argument("--require-near-wall-second-order", action="store_true",
                        help="fail if near-wall velocity, aligned pressure or wall shear is unavailable or outside [1.9,2.1]")
    args = parser.parse_args()
    if not (0 < args.final_time < math.inf and args.timeout > 0 and args.box_size > 0 and
            len(args.steps) >= 3 and min(args.steps) >= 2 and
            all(b == 2*a for a, b in zip(args.steps, args.steps[1:]))):
        parser.error("use positive controls and at least three successive doubled step counts")
    if args.les_model == "smagorinsky" and args.les_filter != "full":
        parser.error("--les-filter ik requires --les-model dynamic")
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="turbulent-time-", dir=args.work.resolve()))
    args.exe = args.exe.resolve()
    print(f"Native turbulent time-refinement evidence in {work}", flush=True)
    summary = {"status": "FAIL", "final_time": args.final_time, "steps": list(args.steps), "order_range": ORDER_RANGE,
               "backend": args.backend, "require_second_order": args.require_second_order,
               "require_near_wall_second_order": args.require_near_wall_second_order,
               "rms": {"Ucat": "physical cell volume", "F": "unique integrated faces", "P": "physical volume, zero mean"},
               "methods": {}, **wall_damping_metadata(args.wall_damping)}
    try:
        seed = work/"initial.mac.chk"
        shutil.copyfile(args.initial_checkpoint, seed)
        source_sha = sha256(seed)
        summary["initial_checkpoint_sha256"] = source_sha
        summary["executable_sha256"] = sha256(args.exe)
        contract_keys = ("shape", "lx", "lz", "stretch", "retau", "viscosity", "streamwise_acceleration",
                         "y_faces", "y_centers", "les")
        if args.wall_damping != "none":
            contract_keys += WALL_DAMPING_FIELDS
        common = None
        for method in METHODS:
            record = summary["methods"][method] = {"runs": []}
            samples = []
            for n in args.steps:
                require(sha256(seed) == source_sha, "saved MAC input changed before refinement launch")
                fields, widths, metadata = run_level(args, work, seed, method, n)
                require(sha256(seed) == source_sha, "saved MAC input changed during refinement run")
                contract = {key: metadata[key] for key in contract_keys}
                contract["mac_source"] = mac_source_identity(metadata["mac_source"])
                if common is None:
                    common = contract
                require(common == contract, "mesh, LES controls or MAC source changed between refinement runs")
                samples.append(fields)
                record["runs"].append(metadata)
            record["fields"], record["near_wall"] = channel_refinement_orders(samples, args.steps, widths, record["runs"])
        require(sha256(seed) == summary["initial_checkpoint_sha256"] and
                sha256(args.exe) == summary["executable_sha256"], "solver executable or saved MAC input changed")
        second_order = all(t["second_order"] for method in summary["methods"].values()
                           for field in method["fields"].values() for t in field["triples"])
        near_second_order = all(method["near_wall"]["all_orders_second_order"] for method in summary["methods"].values())
        summary["all_orders_second_order"] = second_order
        summary["all_near_wall_orders_second_order"] = near_second_order
        require(second_order or not args.require_second_order, "at least one observed order is outside [1.9,2.1] or unresolved")
        require(near_second_order or not args.require_near_wall_second_order,
                "at least one near-wall order is unavailable, unresolved or outside [1.9,2.1]")
        summary["status"] = "PASS"
    except (RuntimeError, OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
        summary["error"] = str(error)
    write_json(work/"audit.json", summary)
    print(f"{summary['status']} {work/'audit.json'}")
    return int(summary["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
