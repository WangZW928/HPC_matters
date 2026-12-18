#!/usr/bin/env python3
"""Run unforced inlet-driven channel flow on NASA's three-dimensional bump grid."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np

from audit import PHYSICAL, PRESSURE_LIMIT, SNES_ABSOLUTE_LIMIT, launch, require, require_cn_report
from taylor_green import read_native, write_native

DT = 2e-4
VISCOSITY = 0.01
ADVANCES = 21
PRESSURE_ABSOLUTE_LIMIT = 2e-10
PRESSURE_DROP_ERROR_LIMIT = 0.001
PRESSURE_FIELD_ERROR_LIMIT = 0.005


def read_grid(path):
    table = np.fromstring(path.read_text(), sep=" ")
    require(table.size > 4 and table[0] == 1, "expected the single-block NASA Plot3D grid")
    ni, nj, nk = map(int, table[1:4])
    require((ni, nj, nk) == (5, 45, 21), "expected NASA's 45-by-21 bump with five span nodes")
    require(np.isfinite(table).all() and table.size == 4 + 3 * ni * nj * nk,
            "invalid NASA Plot3D coordinate data")
    nodes = table[4:].reshape(3, nk, nj, ni)
    # Original VWiS accepts streamwise inlet only on K. Rotate Cartesian
    # components and reverse the original descending span index to keep J > 0.
    return nodes[[1, 2, 0]].transpose(2, 1, 3, 0)[:, :, ::-1].copy()


def channel_subset(ordered):
    # Skip the boundary-layer clustering in this explicit fixed-point test.
    # Two short straight buffers keep both solvers' inlet/outlet area stencil
    # on identical cross sections while retaining the original bump coordinates.
    span = ordered[:, [0, 11, 13, 14, 15, 16, 17, 18, 19, 20]].copy()
    inlet, outlet = span[:1].copy(), span[-1:].copy()
    inlet[..., 2] -= 1
    outlet[..., 2] += 1
    return np.concatenate((inlet, span, outlet), axis=0)


def face_areas(nodes):
    result = []
    for d in range(3):
        axes = (2 - d, 2 - (d + 2) % 3, 2 - (d + 1) % 3, 3)
        points = nodes.transpose(axes)
        p00 = points[:, :-1, :-1]
        p10 = points[:, :-1, 1:]
        p11 = points[:, 1:, 1:]
        p01 = points[:, 1:, :-1]
        area = 0.5 * np.cross(p11 - p00, p01 - p10)
        result.append(area.transpose(np.argsort(axes)))
    return result


def adjacent(field, d, high):
    idx = [slice(None)] * 3
    idx[2 - d] = slice(1, None) if high else slice(None, -1)
    return field[tuple(idx)]


def initial_fields(nodes, areas):
    # Discrete curl of a streamfunction on the span-directed edges. The
    # constant values of psi on both walls give exactly zero wall-normal flux.
    # At inlet and outlet it is the height coordinate, giving uniform inflow
    # and an initially feasible outflow. Near the bump it develops a profile.
    edge = (nodes[:, :, 1:] + nodes[:, :, :-1]) * 0.5
    y = edge[..., 1]
    h = y[:, -1:, :] - y[:, :1, :]
    require(np.all(h > 0), "channel height must be positive")
    s = (y - y[:, :1, :]) / h
    z = edge[..., 2]
    blend = 0.8 * np.exp(-((z - 0.75) / 2)**2)
    blend[[0, -1]] = 0
    psi = h[0:1] * (s + blend * (s * s * (3 - 2 * s) - s))
    width = nodes[:, :, 1:, 0] - nodes[:, :, :-1, 0]
    require(np.all(width == width[0, 0]), "span widths must be constant")
    psi *= width
    flux = [np.zeros(areas[0].shape[:-1]), -np.diff(psi, axis=0), np.diff(psi, axis=1)]
    require(np.max(np.abs(flux[2][0] - areas[2][0, ..., 2])) < 1e-15,
            "initial streamfunction and fixed unit inlet disagree")
    velocities = np.stack([0.5 * (adjacent(f, d, False) + adjacent(f, d, True))
                           for d, f in enumerate(flux)], axis=-1)
    metric = np.stack([0.5 * (adjacent(f, d, False) + adjacent(f, d, True))
                       for d, f in enumerate(areas)], axis=-2)
    return flux, np.linalg.solve(metric, velocities[..., None])[..., 0]


def write_amrex_inputs(run, nodes, flux):
    counts = nodes.shape[:-1][::-1]
    with (run / "grid.dat").open("w") as dst:
        dst.write("1\n{} {} {}\n".format(*counts))
        for d in range(3):
            np.savetxt(dst, nodes[..., d].reshape(-1, counts[0]), fmt="%.17g")
    with (run / "initial_faces.dat").open("w") as dst:
        for values in flux:
            np.savetxt(dst, values.reshape(-1, values.shape[-1]), fmt="%.17g")


def prepare_full_grid(grid, work):
    nodes = read_grid(grid)
    flux, _ = initial_fields(nodes, face_areas(nodes))
    work.mkdir(parents=True, exist_ok=False)
    write_amrex_inputs(work, nodes, flux)


def write_native_seed(run, flux, velocity, advances, dt, viscosity, *,
                      pressure_absolute_target, pressure_relative_target,
                      physical_inlet_restart=False, imposed_flow=None):
    """Write the legacy restart arrays and channel controls in native order."""
    padded = tuple(n + 2 for n in velocity.shape[:3])
    native_velocity = np.zeros((*padded, 3))
    native_velocity[PHYSICAL] = velocity
    if physical_inlet_restart:
        # The old momentum RHS reads the saved primitive ghost before the
        # native inlet routine reapplies its reflection.
        native_velocity[0, 1:-1, 1:-1] = np.array([0., 0., 2.]) - velocity[0]
    native_flux = np.zeros_like(native_velocity)
    for d, f in enumerate(flux):
        indices = [slice(1, -1)] * 3
        indices[2 - d] = slice(0, -1)
        native_flux[(*indices, d)] = f
    for field, values in (("ufield", native_velocity), ("vfield", native_flux),
                          ("pfield", np.zeros(padded)), ("nvfield", np.zeros(padded))):
        write_native(run / f"{field}000000_0.dat", values)
    (run / "bcs.dat").write_text("7 7 1 1 5 4\n")
    (run / "control.dat").write_text(
        f"""-i_periodic 1
-inlet 0
-rstart 0
-totalsteps {advances-1}
-ren {1/viscosity:.17g}
-dt {dt:.17g}
-imp_tol 1e-11
-replay_snes_step_tolerance 1e-13
-amg_coarsentype 10
-replay_amg_fixed_cycle true
-replay_zero_pressure_guess true
-replay_pressure_retries 14
-poisson_it 300
-poisson_tol {pressure_relative_target}
-replay_pressure_absolute_tolerance {pressure_absolute_target}
-second_order 1
-imm 0
-les 0
-hdf5 0
-write_hdf5 0
-read_hdf5 0
-tio 1
""" + (f"-flux {imposed_flow:.17g}\n" if imposed_flow is not None else ""))


def seed(run, grid, dt, advances, *, pressure_absolute_target=PRESSURE_ABSOLUTE_LIMIT,
         pressure_relative_target=PRESSURE_LIMIT):
    nodes = channel_subset(read_grid(grid))
    shape = tuple(n - 1 for n in nodes.shape[:-1][::-1])
    areas = face_areas(nodes)
    flux, velocity = initial_fields(nodes, areas)
    write_amrex_inputs(run, nodes, flux)
    write_native_seed(run, flux, velocity, advances, dt, VISCOSITY,
                      pressure_absolute_target=pressure_absolute_target,
                      pressure_relative_target=pressure_relative_target)
    return nodes, shape, areas, velocity



def native_observations(path):
    content = path.read_text()
    times = re.findall(r"^Time: (\d+)\s+(\S+)", content, re.MULTILINE)
    snes = re.findall(r"^REPLAY_SNES (.*)$", content, re.MULTILINE)
    hypre = re.findall(r"^REPLAY_HYPRE (.*)$", content, re.MULTILINE)
    divergences = re.findall(r"^Maxdiv (\d+) \d+ (\S+)", content, re.MULTILINE)
    require(len(times) == len(snes) == len(hypre) == len(divergences) == ADVANCES,
            "native solver or projection diagnostics are incomplete")

    def values(line):
        row = {k: float(v) for k, v in (p.split("=") for p in line.split())}
        require(all(np.isfinite(list(row.values()))), "nonfinite native solver status")
        return row

    rows = []
    for n, ((step, time), momentum, pressure, (div_step, div)) in enumerate(
            zip(times, snes, hypre, divergences)):
        require(int(step) == int(div_step) == n and abs(float(time) - n * DT) <= 5e-7,
                "native time loop or projection diagnostics are misaligned")
        s, p = values(momentum), values(pressure)
        require(np.isfinite(float(div)) and float(div) >= 0, "nonfinite or negative native divergence")
        rows.append({"advance": n + 1, "snes": s, "hypre": p, "maxdiv": float(div)})
    return rows


def read_native_state(directory, shape, step):
    def field(prefix, components=1):
        return read_native(directory / f"{prefix}{step-1:06d}_0.dat", shape, components)

    u = field("ufield", 3)
    p = field("pfield")[PHYSICAL]
    raw = field("vfield", 3)
    require(np.max(np.abs(field("nvfield"))) == 0, "native IBM marker is nonzero")
    flux = [raw[1:-1, 1:-1, :-1, 0], raw[1:-1, :-1, 1:-1, 1], raw[:-1, 1:-1, 1:-1, 2]]
    trace = 0.5 * np.stack([u[1:-1, 0, 1:-1] + u[1:-1, 1, 1:-1],
                            u[1:-1, -1, 1:-1] + u[1:-1, -2, 1:-1]])
    return u[PHYSICAL], p, flux, float(np.linalg.norm(trace, axis=-1).max())


def read_amrex_state(row, shape, face_shapes):
    u = np.asarray(row["velocity"]).reshape(3, *shape[::-1]).transpose(1, 2, 3, 0)
    p = np.asarray(row["pressure"]).reshape(shape[::-1])
    flux = [np.asarray(row[f"flux_{axis}"]).reshape(dims)
            for axis, dims in zip("ijk", face_shapes)]
    return u, p, flux, row["wall_trace_linf"]


def signed_net_flux(flux):
    return sum(np.diff(values, axis=2-d) for d, values in enumerate(flux))


def metrics(state, volume, stream_area, center, station, initial_velocity):
    u, p, flux, wall_trace = state
    require(all(np.isfinite(a).all() for a in (u, p, *flux)), "nonfinite channel field")
    sections = flux[2].sum(axis=(1, 2))
    upstream = np.average(p[0], weights=stream_area[0])
    downstream = np.average(p[-1], weights=stream_area[-1])
    return {
        "inlet_volume_flux": float(sections[0]),
        "outlet_volume_flux": float(sections[-1]),
        "throughflow_spread": float(np.ptp(sections)),
        "wall_flux_linf": float(np.max(np.abs(flux[1][:, [0, -1]]))),
        "wall_velocity_trace_linf": wall_trace,
        "divergence_linf": float(np.max(np.abs(signed_net_flux(flux) / volume))),
        "pressure_mean": float(np.average(p, weights=volume)),
        "inlet_minus_outlet_pressure": float(upstream - downstream),
        "velocity_change_linf": float(np.max(np.abs(u - initial_velocity))),
        "station_profile": {
            "stream_coordinate": center[station, :, :, 2].mean(axis=-1).tolist(),
            "wall_coordinate": center[station, :, :, 1].mean(axis=-1).tolist(),
            "axial_velocity": u[station, :, :, 2].mean(axis=-1).tolist(),
        },
    }


def comparison(a, b, volume, station):
    u, p, f, _ = a
    native_u, native_p, native_f, _ = b

    def norm(field):
        weight = volume if field.ndim == 3 else volume[..., None]
        return float(np.sqrt(np.sum(weight * field**2)))

    def gauge(field):
        return field - np.average(field, weights=volume)

    return {
        "velocity_relative_l2": norm(u - native_u) / norm(native_u),
        "axial_velocity_relative_l2": norm(u[..., 2] - native_u[..., 2]) / norm(native_u[..., 2]),
        "axial_profile_linf": float(np.max(np.abs(
            u[station, :, :, 2].mean(axis=-1) - native_u[station, :, :, 2].mean(axis=-1)))),
        "flux_relative_l2": float(np.sqrt(sum(np.sum((x-y)**2) for x, y in zip(f, native_f)) /
                                          sum(np.sum(x*x) for x in native_f))),
        "pressure_relative_l2_after_gauge": norm(gauge(p - native_p)) / norm(gauge(native_p)),
    }


def verify_physical(engine, step, data):
    if (max(abs(data["inlet_volume_flux"] - 5), abs(data["outlet_volume_flux"] - 5),
            data["throughflow_spread"]) > 1e-8 or data["divergence_linf"] > 1e-9 or
            data["wall_flux_linf"] > 1e-12 or data["wall_velocity_trace_linf"] > 1e-12):
        return [f"{engine} step {step} violated flow balance or wall conditions"]
    if data["velocity_change_linf"] < 1e-3 or data["inlet_minus_outlet_pressure"] <= 0.1:
        return [f"{engine} step {step} lacks a physical transient or positive pressure drop"]
    return []


def verify_native_solver(observed):
    problems = []
    step = observed["advance"]
    s, p = observed["snes"], observed["hypre"]
    if not (s["code"] == 0 and s["reason"] > 0 and 0 < s["iterations"] < 50 and
            0 <= s["residual"] <= SNES_ABSOLUTE_LIMIT):
        problems.append(f"native step {step} PETSc SNES failed")
    if not (p["code"] == p["previous_error"] == p["preconditioner_error"] == 0 and
            p["failed_preconditioner_calls"] == 0 and p["converged"] == 1 and
            0 < p["iterations"] < 300 and p["rhs_norm"] > 0 and
            0 <= p["true_residual"] <= max(PRESSURE_ABSOLUTE_LIMIT, PRESSURE_LIMIT*p["rhs_norm"])):
        problems.append(f"native step {step} HYPRE solve failed")
    if not 0 <= observed["maxdiv"] <= 1e-9:
        problems.append(f"native step {step} reported excessive projection divergence")
    return problems


def verify_comparison(step, native, difference):
    # The pressure schemes have distinct boundary and time-level conventions.
    # These are finite-resolution agreement limits for this fixed physical case.
    dp = native["inlet_minus_outlet_pressure"]
    if dp <= 0.1:
        return [f"step {step} has insufficient native pressure drop for a relative comparison"]
    if (difference["velocity_relative_l2"] > .02 or difference["axial_profile_linf"] > .08 or
            difference["flux_relative_l2"] > .001 or
            difference["pressure_relative_l2_after_gauge"] > PRESSURE_FIELD_ERROR_LIMIT or
            difference["pressure_drop_relative_error"] > PRESSURE_DROP_ERROR_LIMIT):
        return [f"step {step} physical comparison exceeded its agreement limits"]
    return []


def provenance(executable, corrected, *, allow_bdf2=False, allow_projected_rhs=False):
    patch = (executable.parent / "compat.patch").read_text()
    require(allow_bdf2 or "bdf2-diagnostic/UData.h" not in patch,
            f"{executable}: BDF2 requires native_time.py")
    require(allow_projected_rhs or "neumann-rhs-diagnostic/PoissonSolver.C" not in patch,
            f"{executable}: the projected Neumann RHS diagnostic requires native_time.py")
    signature = ("-    Vec JAj = d_grid->getlKAj();\n"
                 "+    Vec JAj = d_grid->getlJAj();\n")
    require((signature in patch) == corrected,
            f"{executable}: wrong projection variant in build compatibility diff")
    return json.loads((executable.parent / "original_sha256.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", required=True, type=Path)
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--legacy-projection-fix", type=Path)
    parser.add_argument("--amrex", type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--prepare-full-grid", action="store_true",
                        help="write AMReX inputs on the full, unbuffered NASA mesh")
    opts = parser.parse_args()
    if opts.prepare_full_grid:
        prepare_full_grid(opts.grid, opts.work)
        return
    if not (opts.legacy and opts.legacy_projection_fix and opts.amrex):
        parser.error("the paired audit requires --legacy, --legacy-projection-fix, and --amrex")
    legacy, fixed, amrex = (p.resolve() for p in (opts.legacy, opts.legacy_projection_fix, opts.amrex))
    provenance_hashes = provenance(legacy, corrected=False)
    require(provenance(fixed, corrected=True) == provenance_hashes,
            "native variants have different original source hashes")
    opts.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="bump-channel-", dir=opts.work.resolve()))
    print(f"Channel replay artifacts: {work}", flush=True)
    baseline = work / "original"
    diagnostic = work / "projection-corrected"
    baseline.mkdir()
    diagnostic.mkdir()
    nodes, shape, areas, initial_velocity = seed(baseline, opts.grid, DT, ADVANCES)
    for path in baseline.iterdir():
        shutil.copy2(path, diagnostic / path.name)
    raw = work / "amrex.json"
    with (work / "amrex.log").open("w") as log:
        subprocess.run([str(amrex), f"grid={baseline / 'grid.dat'}",
                        f"initial_faces={baseline / 'initial_faces.dat'}", f"report={raw}",
                        f"dt={DT}", f"viscosity={VISCOSITY}", f"steps={ADVANCES}", "vwis_stencil=1"],
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
    for path, exe in ((baseline, legacy), (diagnostic, fixed)):
        launch(exe, path)

    uncorrected = native_observations(baseline / "original.log")
    corrected = native_observations(diagnostic / "original.log")
    ported = json.loads(raw.read_text())
    require_cn_report(ported)
    require(ported["shape"] == list(shape) and ported["dt"] == DT and
            ported["viscosity"] == VISCOSITY and ported["discretization"] == "vwis" and
            len(ported["series"]) == ADVANCES,
            "AMReX replay metadata differs from the native run")
    volume = np.asarray(ported["volume"]).reshape(shape[::-1])
    require(np.min(volume) > 0, "channel needs positive control volumes")
    face_shapes = [a.shape[:3] for a in areas]
    # Cosine of the angle between averaged wall-normal and streamwise
    # area vectors. A nonzero value detects actual nonorthogonality.
    face_mean = [0.5*(adjacent(a, d, False)+adjacent(a, d, True)) for d, a in enumerate(areas)]
    normal, stream = face_mean[1:]
    cosine = np.abs(np.sum(normal*stream, axis=-1)) / (
        np.linalg.norm(normal, axis=-1)*np.linalg.norm(stream, axis=-1))
    require(float(cosine.max()) > .1, "channel geometry lacks the intended grid skew")
    centers = sum(nodes[k:k+shape[2], j:j+shape[1], i:i+shape[0]]
                  for k in (0, 1) for j in (0, 1) for i in (0, 1)) / 8
    station = np.argmin(np.abs(centers[..., 2].mean(axis=(1, 2)) - .75))
    section_area = np.linalg.norm(areas[2][[0, -1]], axis=-1)
    problems = [problem for row in corrected for problem in verify_native_solver(row)]
    if uncorrected[0]["maxdiv"] <= 1e-9:
        problems.append("unchanged native run did not reproduce the projection defect")
    history = []
    first_amrex = None
    for step, row in enumerate(ported["series"], start=1):
        require(row["step"] == step and abs(row["velocity_time"] - step*DT) < 1e-14 and
                abs(row["pressure_time"] - (step-.5)*DT) < 1e-14,
                "AMReX step or pressure time is misaligned")
        require(0 < row["iterations"] <= 40 and 0 <= row["momentum_defect"] <= 1e-8 and
                0 <= row["divergence"] <= 1e-9 and 0 <= row["boundary_flux_error"] <= 1e-9 and
                0 <= row["wall_trace_linf"] <= 1e-12, "AMReX advance diagnostics failed")
        a = read_amrex_state(row, shape, face_shapes)
        ma = metrics(a, volume, section_area, centers, station, initial_velocity)
        problems.extend(verify_physical("AMReX", step, ma))
        # The native restart writer first publishes the result of advance 2.
        if step == 1:
            first_amrex = ma
            continue
        b = read_native_state(diagnostic, shape, step)
        mb = metrics(b, volume, section_area, centers, station, initial_velocity)
        problems.extend(verify_physical("native with projection correction", step, mb))
        diff = comparison(a, b, volume, station)
        native_drop = mb["inlet_minus_outlet_pressure"]
        if native_drop > 0.1:
            diff["pressure_drop_relative_error"] = abs(ma["inlet_minus_outlet_pressure"] - native_drop) / native_drop
        problems.extend(verify_comparison(step, mb, diff))
        history.append({"advance": step, "velocity_time": row["velocity_time"],
                        "amrex_pressure_time": row["pressure_time"],
                        "amrex": ma, "native_projection_corrected": mb, "difference": diff})
    # Include the first and final actual unchanged output in addition to the
    # original solver observations. It shares every physical input above.
    uncorrected_outputs = [
        {"advance": n, **metrics(read_native_state(baseline, shape, n), volume,
                                 section_area, centers, station, initial_velocity)}
        for n in (2, ADVANCES)]
    summary = {
        "status": "FAIL" if problems else "PASS",
        "errors": problems,
        "shape": shape,
        "dt": DT,
        "viscosity": VISCOSITY,
        "advances": ADVANCES,
        "grid_sha256": hashlib.sha256(opts.grid.read_bytes()).hexdigest(),
        "paired_grid_sha256": hashlib.sha256((baseline / "grid.dat").read_bytes()).hexdigest(),
        "initial_faces_sha256": hashlib.sha256((baseline / "initial_faces.dat").read_bytes()).hexdigest(),
        "max_area_vector_angle_cosine": float(cosine.max()),
        "forcing": "none",
        "amrex_discretization": ported["discretization"],
        "pressure_drop_relative_error_limit": PRESSURE_DROP_ERROR_LIMIT,
        "pressure_field_relative_error_limit": PRESSURE_FIELD_ERROR_LIMIT,
        "native_source_sha256": provenance_hashes,
        "native_pressure_absolute_limit": PRESSURE_ABSOLUTE_LIMIT,
        "native_pressure_relative_limit": PRESSURE_LIMIT,
        "original_expected_failure": uncorrected[0]["maxdiv"] > 1e-9,
        "native_original_solver": uncorrected,
        "native_original_snapshots": uncorrected_outputs,
        "native_projection_corrected_solver": corrected,
        "amrex_first_advance": first_amrex,
        "paired_series": history,
    }
    (work / "audit.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    require(not problems, f"physical channel audit failed; see {work / 'audit.json'}")


if __name__ == "__main__":
    main()
