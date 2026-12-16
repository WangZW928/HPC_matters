"""Full NASA grid preparation, solver execution, and report data contracts."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from audit import require
from bump_channel import adjacent, face_areas, initial_fields, read_amrex_state, signed_net_flux, write_amrex_inputs

DT = 1e-5
VISCOSITY = 1e-6
INFLOW = 5.0
KINEMATIC_ROUNDOFF = 64 * np.finfo(np.float64).eps
NASA_SHAPES = ((5, 45, 21), (9, 89, 41))
FULL_NASA = "full-nasa"
PRESSURE_PRECONDITIONERS = ("diagonal", "normal_ldlt", "boomer_amg", "geometric_mg")
DERIVED_COARSE = "derived-coarse-sensitivity"
LIMITS = {
    "section_flux": 1e-8, "inlet_face_flux": 1e-12, "divergence": 1e-9,
    "wall_flux": 1e-12, "wall_trace": 1e-12, "boundary_flux": 1e-12,
    "momentum_defect": 1e-8, "fixed_point_error": 1e-8,
}


def checksum(path):
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest()


def write_json(path, data):
    with tempfile.TemporaryDirectory(prefix=".channel-json-", dir=path.parent) as directory:
        pending = Path(directory) / "pending.json"
        with pending.open("x") as file:
            json.dump(data, file, indent=2, allow_nan=False)
            file.write("\n")
        path.hardlink_to(pending)


def read_plot3d(path):
    tokens = path.read_text().split()
    require(len(tokens) >= 4 and tokens[0] == "1", "expected a single-block Plot3D grid")
    ni, nj, nk = map(int, tokens[1:4])
    require((ni, nj, nk) in NASA_SHAPES, f"unexpected Plot3D dimensions {(ni, nj, nk)}")
    require(len(tokens) == 4 + 3 * ni * nj * nk, "invalid Plot3D payload length")
    table = np.asarray(tokens[4:], dtype=float)
    require(np.isfinite(table).all(), "nonfinite Plot3D coordinates")
    return table.reshape(3, nk, nj, ni)


def read_full_grid(path):
    nodes = read_plot3d(path)
    # Rotate coordinates so the inlet is on K. Reverse the descending span
    # index so the positive orientation is preserved. Both are bijections.
    return nodes[[1, 2, 0]].transpose(2, 1, 3, 0)[:, :, ::-1].copy()


def recover_velocity(flux, areas):
    averaged_flux = np.stack([0.5 * (adjacent(f, d, False) + adjacent(f, d, True))
                              for d, f in enumerate(flux)], axis=-1)
    averaged_area = np.stack([0.5 * (adjacent(a, d, False) + adjacent(a, d, True))
                              for d, a in enumerate(areas)], axis=-2)
    return np.linalg.solve(averaged_area, averaged_flux[..., None])[..., 0]


def staged_flux(directory, areas):
    flat = np.fromstring((directory / "initial_faces.dat").read_text(), sep=" ")
    shapes = [area.shape[:3] for area in areas]
    counts = [math.prod(shape) for shape in shapes]
    require(flat.size == sum(counts) and np.isfinite(flat).all(),
            "invalid staged face data")
    return [values.reshape(shape) for values, shape in zip(np.split(flat, np.cumsum(counts)[:-1]), shapes)]


def full_initial_fields(nodes, areas, outlet):
    flux, velocity = initial_fields(nodes, areas)
    if outlet == "type4":
        # Hold the streamfunction constant across the last computational cell.
        # Then both K faces have identical flux and its J flux vanishes, giving
        # the native extrapolated/backflow-balanced outlet a feasible seed.
        flux[2][-1] = flux[2][-2]
        flux[1][-1] = 0
        velocity = recover_velocity(flux, areas)
    require(np.max(np.abs(signed_net_flux(flux))) < 1e-13,
            "initial cell net flux is nonzero")
    return flux, velocity


def prepare(grid, work, outlet, derived_coarse=False):
    grid = grid.resolve()
    nodes = read_full_grid(grid)
    nasa_shape = (nodes.shape[2], nodes.shape[0], nodes.shape[1])
    if derived_coarse:
        require(nasa_shape == NASA_SHAPES[0], "--derived-coarse requires the full 45x21 NASA source")
        nodes = nodes[::2, ::2, ::2].copy()
    areas = face_areas(nodes)
    flux, _ = full_initial_fields(nodes, areas, outlet)
    require(np.max(np.abs(flux[2].sum(axis=(1, 2)) - INFLOW)) < 1e-13,
            "initial section flux differs from the prescribed inflow")
    work.mkdir(parents=True, exist_ok=False)
    write_amrex_inputs(work, nodes, flux)
    write_json(work / "inputs.json", {
        "nasa_grid": str(grid), "nasa_grid_sha256": checksum(grid),
        "nasa_nodes": list(nasa_shape), "mesh_scope": DERIVED_COARSE if derived_coarse else FULL_NASA,
        "source_node_stride": [2, 2, 2] if derived_coarse else [1, 1, 1],
        "solver_nodes_ijk": list(nodes.shape[:3][::-1]),
        "solver_cells_ijk": [n - 1 for n in nodes.shape[:3][::-1]],
        "outlet": outlet,
        "initialization": (
            "NASA node geometry and discrete streamfunction curl, with the streamfunction held constant "
            "across the last K cell to match the type4 outlet" if outlet == "type4" else
            "NASA node geometry and discrete streamfunction curl"
        ),
        "grid_sha256": checksum(work / "grid.dat"),
        "initial_faces_sha256": checksum(work / "initial_faces.dat"),
        "inlet_axial_velocity": 1.0, "inlet_volume_flux": INFLOW, "forcing": "none",
    })


def load_inputs(directory):
    inputs = json.loads((directory / "inputs.json").read_text())
    for filename, key in (("grid.dat", "grid_sha256"), ("initial_faces.dat", "initial_faces_sha256")):
        require(checksum(directory / filename) == inputs[key], f"{directory / filename} changed after preparation")
    return inputs


def run(args):
    require(math.isfinite(args.dt) and args.dt > 0 and args.steps >= 2 and args.snapshot_interval > 0 and args.mpi_ranks > 0,
            "dt and snapshot interval must be positive, with two or more steps")
    inputs = args.inputs.resolve()
    metadata = load_inputs(inputs)
    require(metadata["outlet"] != "type4" or args.stencil == "vwis", "type4 requires VWiS stencils")
    require(not args.audit_discrete_work or args.stencil == "vwis", "discrete work requires VWiS stencils")
    executable = args.amrex.resolve()
    report = args.report.resolve()
    require(not report.exists(), f"{report} already exists")
    log_path = report.with_suffix(report.suffix + ".log")
    run_path = report.with_suffix(report.suffix + ".run.json")
    controls = {
        "grid": inputs / "grid.dat", "initial_faces": inputs / "initial_faces.dat",
        "dt": args.dt, "viscosity": VISCOSITY, "steps": args.steps,
        "vwis_stencil": int(args.stencil == "vwis"), "vwis_incremental": int(metadata["outlet"] == "type4"),
        "vwis_zero_padded_restart": 0, "compact_report": 1,
        "snapshot_interval": args.snapshot_interval,
    }
    if args.audit_discrete_work:
        controls["audit_discrete_work"] = 1
    solver_options = {
        "box_size", "relative_tolerance", "absolute_tolerance", "max_iterations",
        "pressure_relative_tolerance", "pressure_absolute_tolerance", "pressure_max_iterations",
        "pressure_preconditioner",
    }
    for item in args.solver_arg:
        key, separator, value = item.partition("=")
        require(separator and key in solver_options and value and key not in controls,
                f"invalid or duplicate --solver-arg {item!r}")
        if key == "pressure_preconditioner":
            require(value in PRESSURE_PRECONDITIONERS, f"unknown pressure preconditioner {value!r}")
        controls[key] = value
    launcher = [args.mpi_launcher, "-n", str(args.mpi_ranks)] if args.mpi_ranks > 1 else []
    report.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("x") as log, tempfile.TemporaryDirectory(prefix=".channel-", dir=report.parent) as temp:
        pending = Path(temp) / "report.json"
        command = [*launcher, str(executable), *(f"{key}={value}" for key, value in controls.items()),
                   f"report={pending}"]
        write_json(run_path, {
            "executable": str(executable), "executable_sha256": checksum(executable),
            "mpi_launcher": launcher, "mpi_ranks": args.mpi_ranks,
            "inputs": str(inputs), "input_provenance": metadata,
            "controls": {key: str(value) for key, value in controls.items()},
        })
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        if args.audit_discrete_work or "pressure_preconditioner" in controls:
            completed = json.loads(pending.read_text())
            require(not args.audit_discrete_work or completed.get("audit_discrete_work") is True,
                    "solver report did not enable requested discrete work")
            if "pressure_preconditioner" in controls:
                selected = completed["solver_options"]["pressure_preconditioner"]
                require(selected == controls["pressure_preconditioner"] and
                        completed["pressure_preconditioner"] == selected,
                        "solver report disagrees with the requested pressure preconditioner")
        report.hardlink_to(pending)


@dataclass
class Geometry:
    nodes: np.ndarray
    centers: np.ndarray
    areas: list
    face_centers: list
    volume: np.ndarray

    @classmethod
    def from_nodes(cls, nodes):
        areas = face_areas(nodes)
        shape = tuple(n - 1 for n in nodes.shape[:3])
        centers = sum(nodes[k:k+shape[0], j:j+shape[1], i:i+shape[2]]
                      for k in (0, 1) for j in (0, 1) for i in (0, 1)) / 8
        face_centers = []
        volume = np.zeros(shape)
        for d in range(3):
            axes = (2 - d, 2 - (d + 2) % 3, 2 - (d + 1) % 3, 3)
            block = nodes.transpose(axes)
            corners = (block[:, :-1, :-1], block[:, :-1, 1:],
                       block[:, 1:, 1:], block[:, 1:, :-1])
            face_centers.append((sum(corners) / 4).transpose(np.argsort(axes)))
            for high, sign in ((False, -1), (True, 1)):
                # Sum tetrahedra from each cell center to its oriented face
                # triangles. The common face diagonal matches the grid contract.
                a, b, c, e = (adjacent(x.transpose(np.argsort(axes)), d, high) - centers
                              for x in corners)
                volume += sign * np.einsum("...i,...i->...", a, np.cross(b, c) + np.cross(c, e)) / 6
        require(np.isfinite(volume).all() and np.min(volume) > 0,
                "invalid independently reconstructed NASA cell volumes")
        return cls(nodes, centers, areas, face_centers, volume)

    def fingerprint(self):
        counts = struct.pack("<3Q", *self.nodes.shape[:3][::-1])
        coordinates = np.where(self.nodes == 0, 0.0, self.nodes).transpose(3, 0, 1, 2)
        payload = counts + coordinates.astype("<f8").tobytes()
        hash_value = 14695981039346656037
        for byte in payload:
            hash_value = ((hash_value ^ byte) * 1099511628211) & ((1 << 64) - 1)
        return f"vwis-node-fnv1a64-{hash_value:016x}"

    def diagnostics(self, reported_volume):
        normals = [0.5 * (adjacent(a, d, False) + adjacent(a, d, True))
                   for d, a in enumerate(self.areas)]
        y, z = normals[1:]
        cosine = np.abs(dot(y, z)) / (np.linalg.norm(y, axis=-1) * np.linalg.norm(z, axis=-1))
        require(float(cosine.max()) > 0.1, "full bump grid should be nonorthogonal")
        volume_error = reported_volume - self.volume
        return {
            "volume_total": float(self.volume.sum()), "volume_min": float(self.volume.min()),
            "max_wall_stream_area_cosine": float(cosine.max()),
            "reported_volume_linf_difference": linf(volume_error),
            "reported_volume_max_relative_difference": linf(volume_error / self.volume),
        }


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def linf(a):
    return float(np.max(np.abs(a)))


def read_report(inputs, path):
    metadata = load_inputs(inputs)
    source = Path(metadata["nasa_grid"])
    require(checksum(source) == metadata["nasa_grid_sha256"], "NASA grid changed after preparation")
    nodes = read_full_grid(source)
    nasa_shape = (nodes.shape[2], nodes.shape[0], nodes.shape[1])
    mode = metadata["outlet"]
    scope = metadata.get("mesh_scope", FULL_NASA)
    require(tuple(metadata["nasa_nodes"]) == nasa_shape and mode in ("fixed-pressure", "type4") and
            scope in (FULL_NASA, DERIVED_COARSE),
            f"{inputs}: unsupported NASA dimensions, outlet, or mesh scope")
    if scope == DERIVED_COARSE:
        require(nasa_shape == NASA_SHAPES[0] and metadata.get("source_node_stride") == [2, 2, 2],
                f"{inputs}: derived mesh must use stride two in every direction from full 45x21")
        nodes = nodes[::2, ::2, ::2]
    else:
        require(metadata.get("source_node_stride", [1, 1, 1]) == [1, 1, 1],
                f"{inputs}: a full NASA mesh must use all source nodes")
    require(metadata["solver_nodes_ijk"] == list(nodes.shape[:3][::-1]) and
            metadata["solver_cells_ijk"] == [n - 1 for n in nodes.shape[:3][::-1]],
            f"{inputs}: NASA mesh scope and solver dimensions disagree")
    geometry = Geometry.from_nodes(nodes)
    report = json.loads(path.read_text())
    require(report["report_format"] == "compact-v1", f"{path}: expected compact-v1 report")
    require(report["vwis_incremental"] == (mode == "type4") and report["pressure_scheme"] == ("vwis_incremental" if mode == "type4" else "full_pressure") and
            report["discretization"] in (("vwis",) if mode == "type4" else ("vwis", "default")) and
            not report["vwis_zero_padded_restart"],
            f"{path}: pressure scheme, startup, or discretization differs from the prepared inputs")
    require(report["shape"] == metadata["solver_cells_ijk"] and
            report["metric_fingerprint"] == geometry.fingerprint(),
            f"{path}: report is not on the complete prepared NASA mesh")
    require(report["viscosity"] == VISCOSITY and math.isfinite(report["dt"]) and report["dt"] > 0,
            f"{path}: invalid physical controls")
    require(isinstance(report["nprocs"], int) and report["nprocs"] > 0 and
            report.get("backend") in (None, "cpu", "cuda", "hip", "sycl"),
            f"{path}: invalid backend or MPI rank count")
    work_enabled = report.get("audit_discrete_work", False)
    require(isinstance(work_enabled, bool) and (not work_enabled or report["discretization"] == "vwis"),
            f"{path}: discrete work requires a boolean control and VWiS stencils")
    options = report["solver_options"]
    option_names = ("relative_tolerance", "absolute_tolerance", "divergence_tolerance",
                    "pressure_relative_tolerance", "pressure_absolute_tolerance")
    require(all(math.isfinite(options[name]) and options[name] > 0 for name in option_names) and
            all(isinstance(options[name], int) and options[name] > 0
                for name in ("max_iterations", "pressure_max_iterations")),
            f"{path}: missing or invalid solver tolerances or iteration limits")
    preconditioner = options["pressure_preconditioner"]
    require(preconditioner in PRESSURE_PRECONDITIONERS and
            report.get("pressure_preconditioner", preconditioner) == preconditioner,
            f"{path}: inconsistent pressure preconditioner metadata")
    run_path = path.with_suffix(path.suffix + ".run.json")
    provenance = None
    if run_path.is_file():
        provenance = json.loads(run_path.read_text())
        controls = provenance["controls"]
        numeric_options = (options.keys() & controls.keys()) - {"pressure_preconditioner"}
        require(provenance["input_provenance"] == metadata and float(controls["dt"]) == report["dt"] and
                len(report["series"]) == int(controls["steps"]) + 1 and
                report["discretization"] == ("vwis" if controls["vwis_stencil"] == "1" else "default") and
                report["snapshot_interval"] == int(controls["snapshot_interval"]) and
                report["nprocs"] == provenance["mpi_ranks"] and
                controls.get("pressure_preconditioner", preconditioner) == preconditioner and
                controls.get("audit_discrete_work", "0") == str(int(work_enabled)) and
                all(options[key] == float(controls[key]) for key in numeric_options),
                f"{path}: run manifest and report disagree")
    return metadata, geometry, report, provenance


def read_snapshot(snapshot, scalar, geometry):
    shape = geometry.volume.shape[::-1]
    expected_times = (scalar["velocity_time"], scalar["pressure_time"])
    require((snapshot["velocity_time"], snapshot["pressure_time"]) == expected_times,
            f"snapshot {snapshot['step']} and scalar clocks disagree")
    values = {**snapshot, "wall_trace_linf": scalar["wall_trace_linf"]}
    u, p, flux, wall_trace = read_amrex_state(values, shape, [a.shape[:3] for a in geometry.areas])
    require(all(np.isfinite(a).all() for a in (u, p, *flux)), f"nonfinite snapshot {snapshot['step']}")
    recovered = recover_velocity(flux, geometry.areas)
    velocity_scale = np.maximum(1.0, np.max(np.abs(recovered), axis=-1, keepdims=True))
    discrepancy = u - recovered
    require(np.all(np.abs(discrepancy) <= KINEMATIC_ROUNDOFF * velocity_scale),
            f"snapshot {snapshot['step']}: velocity disagrees with face recovery R(F), "
            f"maximum absolute discrepancy {linf(discrepancy):.5g}")
    return u, p, flux, wall_trace


def kinetic_energy(u, volume):
    return float(0.5 * np.sum(dot(u, u) * volume))
