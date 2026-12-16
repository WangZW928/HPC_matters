#!/usr/bin/env python3
"""Exercise fail-closed full-channel audits using a real compact report fixture."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from audit import require
from bump_channel_full_audit import independent_pressure_work, kinematic_increment, vwis_pressure_coefficients
from bump_channel_full_compare import (
    layer_error, restrict_cells, restrict_face, same_numerics, same_temporal_execution, temporal_pair_metrics,
)
from bump_channel_full_state import (
    KINEMATIC_ROUNDOFF, LIMITS, NASA_SPATIAL_REFINEMENT_SHAPES, Geometry, checksum,
    read_full_grid, read_report, read_snapshot, recover_velocity, write_json,
)


SCRIPT = Path(__file__).with_name("bump_channel_full.py")


def corrupt_momentum(report):
    row = report["series"][2]
    row["momentum_defect"] = 10 * LIMITS["momentum_defect"]
    work = row.get("work")
    if work is not None:
        # Keep a sampled work ledger consistent with the injected solver defect.
        work["face_equation_defect_limit"] = row["momentum_defect"] + KINEMATIC_ROUNDOFF * work["face_roundoff_scale"]


def corrupt_pressure_status(report):
    report["series"][1]["pressure_status"] = "iteration_limit"


def corrupt_pressure_clock(report):
    report["series"][1]["pressure_time"] += report["dt"] / 4


def corrupt_snapshot_pressure_clock(report):
    report["snapshots"][1]["pressure_time"] += report["dt"] / 4


def corrupt_rank_count(report):
    report["nprocs"] = 0


def corrupt_unsampled_boundary(report):
    # Use the mandatory startup/final snapshots and keep work samples on
    # the same schedule so the boundary defect is the only invalid value.
    last = len(report["series"]) - 1
    kept = {0, 1, last - 1, last}
    report["snapshot_interval"] = last
    report["snapshots"] = [row for row in report["snapshots"] if row["step"] in kept]
    for row in report["series"]:
        if row["step"] not in kept:
            row.pop("work", None)
    report["series"][2]["boundary_flux_error"] = 5e-10


def corrupt_section(report):
    row = report["series"][2]
    row["section_flux"][1] += 0.25
    row["max_section_flux_error"] = max(abs(q - row["section_flux"][0]) for q in row["section_flux"])


def corrupt_wall_ghost(report):
    report["snapshots"][1]["wall_ghost_velocity"][0][0] += 1e-3


def corrupt_interior_velocity(report):
    snapshot = report["snapshots"][1]
    u = np.asarray(snapshot["velocity"]).reshape(3, *report["shape"][::-1])
    speed_squared = np.sum(u**2, axis=0)
    low, high = u.min(axis=(1, 2, 3)), u.max(axis=(1, 2, 3))
    # An interior sign reversal leaves each cell's kinetic energy and the
    # global component extrema intact, while violating u = R(F).
    for component, lower, upper in zip(u, low, high):
        interior = component[1:-1, 1:-1, 1:-1]
        candidates = ((np.abs(interior) > 1e-10) & (interior > lower) & (interior < upper) &
                      (-interior > lower) & (-interior < upper))
        if candidates.any():
            index = np.unravel_index(np.argmax(np.where(candidates, np.abs(interior), 0)), interior.shape)
            interior[index] *= -1
            break
    else:
        raise RuntimeError("fixture needs a signed interior velocity away from component extrema")
    require(np.array_equal(np.sum(u**2, axis=0), speed_squared) and
            np.array_equal(u.min(axis=(1, 2, 3)), low) and
            np.array_equal(u.max(axis=(1, 2, 3)), high),
            "velocity corruption must preserve per-cell kinetic energy and field extrema")
    snapshot["velocity"] = u.ravel().tolist()


def corrupt_setup_reuse(report):
    row = next(row for row in report["series"] if row["pressure_preconditioner_builds"])
    row["pressure_preconditioner_builds"] = 0


def corrupt_volume(report):
    report["volume"][0] *= 1.1


def lose_final_snapshot(report):
    report["snapshots"].pop()


def run_audit(inputs, report, dt, output):
    return subprocess.run([sys.executable, str(SCRIPT), "audit", "--inputs", str(inputs),
                           "--report", str(report), "--expected-dt", str(dt),
                           "--minimum-steps", "2", "--output", str(output)],
                          capture_output=True, text=True)


def check_negatives(inputs, report, work):
    original = json.loads(report.read_text())
    dt = original["dt"]
    positive = run_audit(inputs, report, dt, work / "positive.json")
    require(positive.returncode == 0, positive.stderr)
    # Address mutations by saved step even if a plain compact input used
    # a different array order. The initial positive check uses the real file.
    original["snapshots"].sort(key=lambda snapshot: snapshot["step"])
    fixture = json.dumps(original)
    cases = [
        (corrupt_momentum, "momentum_defect=", True),
        (corrupt_pressure_status, "missing pressure or momentum convergence", False),
        (corrupt_pressure_clock, "invalid velocity or pressure clock", False),
        (corrupt_snapshot_pressure_clock, "and scalar clocks disagree", False),
        (corrupt_rank_count, "invalid backend or MPI rank count", False),
        (corrupt_section, "section_flux=", True),
        (corrupt_wall_ghost, "snapshot violates local continuity or inlet/wall/periodic conditions", True),
        (corrupt_interior_velocity, "velocity disagrees with face recovery R(F)", False),
        (corrupt_setup_reuse, "reused pressure data before setup", False),
        (corrupt_volume, "solver cell volumes disagree", True),
        (lose_final_snapshot, "incomplete, duplicate, or out-of-range full snapshots", False),
    ]
    has_unsampled_case = len(original["series"]) >= 5
    if has_unsampled_case:
        cases.append((corrupt_unsampled_boundary, "step 2: boundary_flux=5e-10 exceeds 1e-12", True))
    for mutate, expected_message, expect_summary in cases:
        data = json.loads(fixture)
        mutate(data)
        modified = work / f"{mutate.__name__}-report.json"
        outcome = work / f"{mutate.__name__}-audit.json"
        write_json(modified, data)
        result = run_audit(inputs, modified, dt, outcome)
        require(result.returncode != 0, f"{mutate.__name__} bypassed audit")
        if expect_summary:
            summary = json.loads(outcome.read_text())
            require(summary["status"] == "FAIL", f"{mutate.__name__} did not report FAIL")
            errors = "\n".join(summary["errors"])
        else:
            require(not outcome.exists(), f"{mutate.__name__} published an invalid audit")
            errors = result.stderr
        require(expected_message in errors, f"{mutate.__name__} failed for the wrong reason\n{errors}")
    extra = check_run_manifests(inputs, original, work)
    if original["discretization"] == "vwis":
        extra += check_discrete_work(inputs, original, report, work)
    return len(cases) + extra, has_unsampled_case


def check_run_manifests(inputs, fixture, work):
    options = fixture["solver_options"]
    discrete_work = int(fixture.get("audit_discrete_work", False))
    metadata = json.loads((inputs / "inputs.json").read_text())
    controls = {
        "dt": str(fixture["dt"]), "steps": str(len(fixture["series"]) - 1),
        "snapshot_interval": str(fixture["snapshot_interval"]),
        "vwis_stencil": str(int(fixture["discretization"] == "vwis")),
        "audit_discrete_work": str(discrete_work),
        "relative_tolerance": str(options["relative_tolerance"]),
        "pressure_preconditioner": options["pressure_preconditioner"],
    }
    manifest = {"input_provenance": metadata, "controls": controls, "mpi_ranks": fixture["nprocs"]}
    wrong_preconditioner = "diagonal" if controls["pressure_preconditioner"] != "diagonal" else "normal_ldlt"
    tolerance = options["relative_tolerance"]
    wrong_tolerance = tolerance / 2 if tolerance else 1e-10
    cases = {
        "matching": manifest,
        "mismatched-tolerance": {**manifest, "controls": {**controls, "relative_tolerance": str(wrong_tolerance)}},
        "mismatched-preconditioner": {**manifest, "controls": {**controls,
                                                            "pressure_preconditioner": wrong_preconditioner}},
        "mismatched-ranks": {**manifest, "mpi_ranks": fixture["nprocs"] + 1},
        "mismatched-work": {**manifest, "controls": {**controls, "audit_discrete_work": str(1 - discrete_work)}},
    }
    for label, sidecar in cases.items():
        modified = work / f"{label}-manifest-report.json"
        outcome = work / f"{label}-manifest-audit.json"
        write_json(modified, fixture)
        write_json(modified.with_suffix(".json.run.json"), sidecar)
        result = run_audit(inputs, modified, fixture["dt"], outcome)
        if label == "matching":
            require(result.returncode == 0, result.stderr)
        else:
            require(result.returncode != 0 and not outcome.exists() and
                    "run manifest and report disagree" in result.stderr,
                    f"{label} did not reject inconsistent metadata\n{result.stderr}")
    return len(cases) - 1



def check_discrete_work(inputs, fixture, original_report, work_dir):
    dt = fixture["dt"]
    n = len(fixture["series"]) - 1
    interval = fixture["snapshot_interval"]
    samples = sorted({1, n - 1, n, *range(interval, n + 1, interval)})
    metadata, geometry, _, _ = read_report(inputs, original_report)
    volume = geometry.volume
    coefficients = vwis_pressure_coefficients(geometry)
    snapshots = {snap["step"]: snap for snap in fixture["snapshots"]}
    by_step = {
        step: np.asarray(snap["velocity"]).reshape(3, *volume.shape).transpose(1, 2, 3, 0)
        for step, snap in snapshots.items()
    }
    fixture["audit_discrete_work"] = True
    for step in samples:
        kinetic, pressure_power = 7.0, -0.03  # Sparse pairs lack consecutive endpoint data.
        if step - 1 in by_step:
            old_u, new_u = by_step[step - 1], by_step[step]
            delta_squared_speed = np.sum(new_u**2 - old_u**2, axis=-1)
            kinetic = float(np.sum(volume * delta_squared_speed) / (2 * dt))
            p = np.asarray(snapshots[step]["pressure"]).reshape(volume.shape)
            pressure_power, _ = independent_pressure_work(old_u, new_u, p, geometry, coefficients, metadata["outlet"])
        row = fixture["series"][step]
        row["work"] = {
            "kinetic_power": kinetic, "convective_power": kinetic + 0.01 - pressure_power - 1e-12,
            "viscous_power": -0.01, "pressure_power": pressure_power, "outlet_repair_power": 0.0,
            "power_residual": 1e-12, "face_equation_defect_linf": row["momentum_defect"],
            "face_equation_defect_limit": row["momentum_defect"] + 0.5 * KINEMATIC_ROUNDOFF,
            "power_residual_limit": 1.6e-12, "face_roundoff_scale": 0.5, "face_defect_power": 1e-12,
            "face_defect_power_absolute_sum": 1.5e-12, "power_roundoff_limit": 1e-13,
            "power_roundoff_scale": 1e-13 / (KINEMATIC_ROUNDOFF * (1 + volume.size)),
        }
    positive = work_dir / "work-positive.json"
    output = work_dir / "work-positive-audit.json"
    write_json(positive, fixture)
    result = run_audit(inputs, positive, dt, output)
    require(result.returncode == 0, result.stderr)
    observed = json.loads(output.read_text())["discrete_work"]["samples"]
    require([row["step"] for row in observed] == samples and
            all(("kinetic_increment_from_snapshots" in row) == ("pressure_power_from_snapshots" in row) ==
                (row["step"] - 1 in by_step) for row in observed),
            "work snapshot comparison must cover exactly the consecutive saved endpoints")
    serialized = json.dumps(fixture)
    cases = {
        "missing": (None, "discrete work schedule disagrees"),
        "missing-defect": ({"face_equation_defect_linf": None}, "incomplete discrete work sample"),
        "missing-roundoff": ({"power_roundoff_limit": None}, "incomplete discrete work sample"),
        "snapshot-order": ({}, "discrete work snapshots must be sorted by step"),
        "nonfinite": ({"viscous_power": "NaN"}, "nonfinite or missing discrete work"),
        "face": ({"face_equation_defect_linf": 1e-5}, "discrete work face defect exceeds"),
        "face-limit": ({"face_roundoff_scale": 1.0}, "discrete work face roundoff is inconsistent"),
        "power-limit": ({"power_residual_limit": 1e-13}, "discrete work residual exceeds"),
        "closure": ({"convective_power": -0.09}, "discrete work terms do not close"),
        "projection": ({"face_defect_power": 3e-12}, "projected defect and power roundoff are inconsistent"),
        "kinetic": ({"kinetic_power": observed[0]["kinetic_power"] + 0.1,
                     "pressure_power": observed[0]["pressure_power"] + 0.1},
                    "discrete kinetic work disagrees with snapshots"),
        "pressure": ({"pressure_power": observed[0]["pressure_power"] + 0.1,
                      "convective_power": observed[0]["convective_power"] - 0.1},
                     "discrete pressure work disagrees with snapshots"),
    }
    for label, (changes, expected) in cases.items():
        invalid = json.loads(serialized)
        if changes is None:
            del invalid["series"][1]["work"]
        elif label == "snapshot-order":
            first, second = invalid["snapshots"][:2]
            invalid["snapshots"][:2] = [second, first]
        else:
            values = invalid["series"][1]["work"]
            for key, value in changes.items():
                if value is None:
                    del values[key]
                else:
                    values[key] = value
        path = work_dir / f"work-{label}.json"
        audit = work_dir / f"work-{label}-audit.json"
        write_json(path, invalid)
        result = run_audit(inputs, path, dt, audit)
        require(result.returncode != 0 and not audit.exists() and expected in result.stderr,
                f"work corruption {label} was not rejected as expected. {result.stderr}")
    return len(cases)


def check_layer_partition():
    # Four cells per K layer. Squared volume-weighted errors are 48 at K=2
    # and 20 at the outlet K=4, in different Cartesian components.
    volume = np.broadcast_to(np.arange(1, 6)[:, None, None], (5, 2, 2))
    reference = np.ones((*volume.shape, 3))
    candidate = reference.copy()
    candidate[2, ..., 0] += 2
    candidate[4, ..., 2] += 1
    metric = layer_error(reference, candidate, volume)
    require(np.allclose(metric["squared_error_share_by_coarse_k"], [0, 0, 12/17, 0, 5/17]) and
            np.isclose(metric["outlet_layer_squared_error_share"], 5/17) and
            np.isclose(metric["distance"]["l2"], np.sqrt(68)) and
            [row["coarse_k"] for row in metric["worst_layers"][:2]] == [2, 4],
            "incorrect weighted layer shares")
    identical = layer_error(reference, reference, volume)
    require(identical["distance"]["l2"] == 0 and identical["outlet_layer_squared_error_share"] == 0,
            "zero error should yield zero layer shares")


def check_four_to_one_restriction():
    # One derived cell covers 64 fine cells. A field proportional to fine
    # volume makes the weighted average differ from the arithmetic mean.
    fine_volume = np.arange(1, 65).reshape(4, 4, 4)
    reference = np.array([[[fine_volume.sum()]]])
    average = restrict_cells(fine_volume, fine_volume, reference, ratio=4)
    require(np.isclose(average[0, 0, 0], np.sum(fine_volume**2) / fine_volume.sum()),
            "incorrect ratio-four cell average")
    flux = np.broadcast_to(np.arange(5)[:, None, None], (5, 4, 4))
    require(np.array_equal(restrict_face(flux, direction=2, ratio=4).ravel(), [0, 64]),
            "ratio-four face restriction must sum each set of 16 subfaces")


def check_kinematic_identity():
    # Rectangular cells with unequal span widths. Both periodic I seam faces
    # contribute half the velocity change in their respective cells. J-wall
    # flux changes drive the physical-boundary part of this algebraic test.
    k, j, i = np.indices((3, 3, 3))
    x = np.asarray([0.0, 0.5, 2.0])[i]
    grid = Geometry.from_nodes(np.stack([x, j, k], axis=-1))
    old_flux = [np.zeros(area.shape[:3]) for area in grid.areas]
    old_flux[0][...] = 1
    new_flux = [flux.copy() for flux in old_flux]
    new_flux[0][..., [0, -1]] += 2
    new_flux[1][:, [0, -1]] += 4 * grid.areas[1][:, [0, -1], :, 1]
    old_u = recover_velocity(old_flux, grid.areas)
    new_u = recover_velocity(new_flux, grid.areas)
    actual = kinematic_increment((old_u, None, old_flux, 0), (new_u, None, new_flux, 0), grid)
    momentum, energy = actual["linear_momentum"], actual["kinetic_energy"]
    require(np.allclose(momentum["actual"], [8, 16, 0]) and
            np.allclose(momentum["interior_faces"], [8, 0, 0]) and
            np.allclose(momentum["physical_boundary_faces"], [0, 16, 0]) and
            np.isclose(energy["actual"], 28) and np.isclose(energy["interior_faces"], 12) and
            np.isclose(energy["physical_boundary_faces"], 16),
            "kinematic increment or physical/periodic face partition is incorrect")



def check_temporal_levels():
    reference = {"pressure_scheme": "vwis_incremental", "discretization": "vwis", "backend": "cpu",
                 "nprocs": 1, "box_count": 3,
                 "solver_options": {"relative_tolerance": 1e-12, "pressure_preconditioner": "normal_ldlt"}}
    alternate = {**reference, "solver_options": {**reference["solver_options"],
                                                 "pressure_preconditioner": "boomer_amg"}}
    require(not same_numerics(reference, alternate) and
            same_numerics(reference, alternate, allow_preconditioner_change=True),
            "only explicit preconditioner comparisons may change the pressure preconditioner")
    require(same_temporal_execution(reference, {**reference, "backend": None}) and
            not any(same_temporal_execution(reference, {**reference, **change})
                    for change in ({"backend": "cuda"}, {"nprocs": 2}, {"box_count": 4})),
            "temporal levels must match known backends, MPI ranks and box counts")

    volume = np.ones((2, 1, 1))
    velocity = np.zeros((*volume.shape, 3))
    changed = velocity.copy()
    changed[-1, ..., 2] = 2
    pair = temporal_pair_metrics(reference, reference, (velocity, np.zeros_like(volume), None),
                                 (changed, np.array([3, 5]).reshape(volume.shape), None), volume, {})
    layers = pair["layer_diagnostics"]
    require(layers["velocity"]["outlet_layer_squared_error_share"] == 1 and
            layers["pressure_after_gauge"]["outlet_layer_squared_error_share"] == 0.5,
            "temporal K-layer weights or pressure gauge are incorrect")


def check_stretched_face_recovery():
    # Cell (k, j, i) = (85, 18, 15) in the 177x81 startup replay
    # exposes cancellation when the area rows differ in scale.
    matrix = [
        [1.1542198160687992e-06, 0.0, 0.0],
        [-2.050052949604244e-06, 0.0018325647700312524, -0.000294836246525],
        [1.7107087964093523e-08, -9.353124871824825e-11, 2.460321624999989e-06],
    ]
    integrated = [5.18108943981018e-13, 1.2088250155627023e-08, 4.998091678865175e-07]

    def cell_faces(matrix):
        areas, flux = [], []
        for direction, (row, value) in enumerate(zip(matrix, integrated)):
            shape = [1, 1, 1]
            shape[2 - direction] = 2
            areas.append(np.broadcast_to(row, (*shape, 3)))
            flux.append(np.full(shape, value))
        return flux, areas

    def det(rows):
        (a, b, c), (d, e, f), (g, h, i) = rows
        return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)

    # Exact rational determinants give an independent reference for the
    # double-precision area and flux inputs.
    exact_matrix = [[Fraction(value) for value in row] for row in matrix]
    exact_flux = [Fraction(value) for value in integrated]
    denominator = det(exact_matrix)
    expected = []
    for column in range(3):
        numerator = [row.copy() for row in exact_matrix]
        for row, value in zip(numerator, exact_flux):
            row[column] = value
        expected.append(float(det(numerator) / denominator))

    flux, areas = cell_faces(matrix)
    snapshot = {"step": 1, "velocity_time": 1.0, "pressure_time": 0.5, "pressure": [0.0],
                "velocity": expected, **{f"flux_{axis}": f.ravel().tolist() for axis, f in zip("ijk", flux)}}
    read_snapshot(snapshot, {**snapshot, "wall_trace_linf": 0.0},
                  SimpleNamespace(volume=np.ones((1, 1, 1)), areas=areas))
    recovered = recover_velocity(flux, areas)
    require(np.max(np.abs(recovered - expected)) < 1e-15,
            "balanced velocity recovery disagrees with exact rational equations")
    legacy = np.linalg.solve(np.asarray(matrix)[None, None, None], np.asarray(integrated)[None, None, None, :, None])
    require(np.array_equal(recover_velocity(flux, areas, balance_rows=False), legacy[..., 0]),
            "seed velocity recovery changed")

    for bad_row, message in (([0.0, 0.0, 0.0], "invalid or zero norm"),
                             ([float("inf"), 0.0, 0.0], "invalid or zero norm"),
                             (matrix[0], "singular averaged face-area system")):
        flux, areas = cell_faces([matrix[0], bad_row, matrix[2]])
        try:
            recover_velocity(flux, areas)
        except RuntimeError as error:
            require(message in str(error), f"unexpected face-recovery rejection: {error}")
        else:
            raise RuntimeError(f"accepted an invalid area matrix; expected {message}")


def check_full_177x81_dimensions(work):
    span, stream, wall = 17, 177, 81
    k, j, i = np.ogrid[:wall, :stream, :span]
    coords = np.stack(np.broadcast_arrays(j, -i, k))
    grid = work / "plot3d-177x81.dat"
    with grid.open("w") as output:
        output.write(f"1\n{span} {stream} {wall}\n")
        np.savetxt(output, coords.reshape(-1, span), fmt="%d")
    nodes = read_full_grid(grid)
    require(nodes.shape == (stream, wall, span, 3) and np.array_equal(nodes[12, 5, 1], [-15, 5, 12]),
            "177x81 grid did not preserve the span reversal and streamwise-to-K mapping")
    require(NASA_SPATIAL_REFINEMENT_SHAPES == ((5, 45, 21), (9, 89, 41)),
            "spatial refinement must retain the original full NASA mesh pair")

    def reject(reader, expected):
        try:
            reader()
        except RuntimeError as error:
            require(expected in str(error), f"unexpected dimensional rejection: {error}")
        else:
            raise RuntimeError(f"accepted invalid NASA dimensions; expected {expected}")

    invalid = work / "invalid-177x81.dat"
    # A payload with the correct coordinate count cannot justify permuting
    # the source axes in the header.
    _, _, payload = grid.read_text().split("\n", 2)
    invalid.write_text(f"1\n{span} {wall} {stream}\n" + payload)
    reject(lambda: read_full_grid(invalid), "unexpected Plot3D dimensions")
    invalid.write_text(f"1\n{span} {stream} {wall}\n0 1 2\n")
    reject(lambda: read_full_grid(invalid), "invalid Plot3D payload length")

    # Source metadata and solver ordering are independently checked even
    # if the prepared file hashes themselves are present and consistent.
    prepared = work / "prepared"
    prepared.mkdir()
    (prepared / "grid.dat").write_text("grid seed\n")
    (prepared / "initial_faces.dat").write_text("face seed\n")
    metadata = {
        "nasa_grid": str(grid), "nasa_grid_sha256": checksum(grid), "nasa_nodes": [span, stream, wall],
        "solver_nodes_ijk": [span, stream, wall], "solver_cells_ijk": [span - 1, stream - 1, wall - 1],
        "outlet": "type4", "grid_sha256": checksum(prepared / "grid.dat"),
        "initial_faces_sha256": checksum(prepared / "initial_faces.dat"),
    }
    manifest = prepared / "inputs.json"
    manifest.write_text(json.dumps(metadata))
    reject(lambda: read_report(prepared, work / "unused.json"), "NASA mesh scope and solver dimensions disagree")
    metadata["nasa_nodes"] = [9, 89, 41]
    manifest.write_text(json.dumps(metadata))
    reject(lambda: read_report(prepared, work / "unused.json"), "unsupported NASA dimensions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    opts = parser.parse_args()
    check_layer_partition()
    check_four_to_one_restriction()
    check_kinematic_identity()
    check_stretched_face_recovery()
    check_temporal_levels()
    with tempfile.TemporaryDirectory(prefix="avwis-negative-audit-") as directory:
        work = Path(directory)
        check_full_177x81_dimensions(work)
        count, has_unsampled_case = check_negatives(opts.inputs, opts.report, work)
    print(f"PASS: analytic kinematic/partition/restriction checks, valid fixture, and {count} rejected corruptions")
    if not has_unsampled_case:
        print("The unsampled-step boundary regression requires a fixture with at least four advances.")


if __name__ == "__main__":
    main()
