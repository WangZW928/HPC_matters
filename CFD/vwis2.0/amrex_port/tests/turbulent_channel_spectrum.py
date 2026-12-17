#!/usr/bin/env python3
"""Sample near-wall MAC velocity spectra and compare a trajectory with Lee–Moser DNS."""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import sys

import numpy as np

from turbulent_channel_dns import (
    DNS_FILES, DNS_RETAU, atomic_write, check_output_paths, close, field,
    finite_scalar, read_dns, read_segments, require, strict_json,
)


CHECKPOINT_HEADER = struct.Struct("<8sI3i7dQiiIQiiiQQ")
CHECKPOINT_FIELDS = (
    "magic", "endian", "nx", "ny", "nz", "lx", "lz", "stretch", "retau", "cs", "dt",
    "perturbation", "seed", "spinup", "sample_interval", "flags", "run_id", "step",
    "sample_step", "sample_index", "velocity_count", "budget_count",
)
CONFIG_KEYS = (
    "nx", "ny", "nz", "lx", "lz", "stretch", "retau", "cs", "dt", "perturbation",
    "seed", "spinup", "sample_interval",
)
SAMPLE_SCHEMA = "avwis-mac-channel-spectrum-sample-v1"
COMPARISON_SCHEMA = "avwis-mac-channel-spectrum-comparison-v1"
DNS_SPECTRA_FILE = "LM_Channel_0180_1d_energy_spectra.h5"
DNS_SPECTRA_SHA256 = "820e583f573b56d2ad631ad20d116c6f984c82f9f13f4b3025c9962302e3277d"
TARGET_Y_PLUS = 15.0
FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211
UINT64_MASK = (1 << 64)-1
REAL_BYTES = 8
CHUNK_BYTES = 1 << 20


def fnv1a(data, value=FNV_OFFSET):
    for byte in data:
        value = ((value ^ byte)*FNV_PRIME) & UINT64_MASK
    return value


def checkpoint_payload_counts(nx, ny, nz, integrate_budget):
    velocity = 3*(nx+2)*(ny+2)*(nz+2)
    budget = 3*nx*(ny+1)*nz if integrate_budget else 0
    return velocity, budget


def checkpoint_header(raw, file_size):
    """Decode the scalar sequence in AVWiSChannelCheckpoint.cpp."""
    require(len(raw) == CHECKPOINT_HEADER.size, "truncated MAC checkpoint header")
    header = dict(zip(CHECKPOINT_FIELDS, CHECKPOINT_HEADER.unpack(raw)))
    require(header["magic"] == b"AVWCHAN1" and header["endian"] == 0x01020304,
            "expected a little-endian AVWCHAN1 binary64 checkpoint")
    nx, ny, nz = (header[key] for key in ("nx", "ny", "nz"))
    require(min(nx, ny, nz) >= 4 and max(nx, ny, nz) <= (1 << 31)-3
            and nx*ny*nz <= (1 << 31)-1, "invalid MAC checkpoint dimensions")
    for name in ("lx", "lz", "retau", "dt"):
        require(math.isfinite(header[name]) and header[name] > 0, f"invalid MAC checkpoint {name}")
    for name in ("stretch", "cs", "perturbation"):
        require(math.isfinite(header[name]) and header[name] >= 0, f"invalid MAC checkpoint {name}")

    flags = header["flags"]
    stride, spinup, step = (header[name] for name in ("sample_interval", "spinup", "step"))
    require(flags <= 3 and header["run_id"] != 0 and min(stride, spinup, step) >= 0
            and math.isfinite(step*header["dt"]), "invalid MAC checkpoint clock or flags")
    integrate_budget = bool(flags & 2)
    require(not integrate_budget or stride > 0, "invalid MAC checkpoint budget cadence")
    sample_index = (step-spinup)//stride if stride and step >= spinup else -1
    sample_step = spinup+sample_index*stride if sample_index >= 0 else -1
    require(header["sample_index"] == sample_index and header["sample_step"] == sample_step,
            "MAC checkpoint sample clock disagrees with its step")

    velocity_count, budget_count = checkpoint_payload_counts(nx, ny, nz, integrate_budget)
    require((header["velocity_count"], header["budget_count"]) == (velocity_count, budget_count),
            "MAC checkpoint payload count differs from its mesh")
    require(file_size == CHECKPOINT_HEADER.size+REAL_BYTES*(velocity_count+budget_count+1),
            "MAC checkpoint byte count differs from its binary64 payload")
    return header


def wall_mesh(ny, stretch):
    """Build the symmetric physical MAC y mesh on [0, 2]."""
    faces = np.empty(ny+1)
    edge = math.tanh(stretch)
    for j in range(ny//2+1):
        eta = 2.0*j/ny-1.0
        location = 1.0+(math.tanh(stretch*eta)/edge if edge > 0 else eta)
        faces[j] = location
        faces[ny-j] = 2.0-location
    require((np.diff(faces) > 0).all(), "invalid physical MAC y mesh")
    return faces, 0.5*(faces[1:]+faces[:-1])


def layer_indices(centers, retau):
    # Choose the nearer lower-half center and its physical reflection.
    j = int(np.argmin(np.abs(retau*centers[:len(centers)//2]-TARGET_Y_PLUS)))
    return j, len(centers)-1-j


def verify_payload(source, raw_header, payload_bytes):
    sha = hashlib.sha256(raw_header)
    checksum = fnv1a(raw_header)
    remaining = payload_bytes
    while remaining:
        count = min(remaining, CHUNK_BYTES)
        data = source.read(count)
        require(len(data) == count, "truncated MAC checkpoint payload")
        require(np.isfinite(np.frombuffer(data, dtype="<f8")).all(), "nonfinite MAC checkpoint payload")
        sha.update(data)
        checksum = fnv1a(data, checksum)
        remaining -= count

    trailer = source.read(REAL_BYTES)
    require(len(trailer) == REAL_BYTES and not source.read(1), "invalid MAC checkpoint checksum trailer")
    require(checksum == int.from_bytes(trailer, "little"), "MAC checkpoint FNV-1a checksum mismatch")
    sha.update(trailer)
    return sha.hexdigest(), f"{checksum:016x}"


def read_u_layer(source, nx, ny, nz, j):
    """Read only the selected physical y layer of component-major x-face u."""
    row_size = (nx+2)*REAL_BYTES
    faces = np.empty((nz, nx+2))
    for k in range(nz):
        offset = CHECKPOINT_HEADER.size+((k+1)*(ny+2)+j+1)*row_size
        source.seek(offset)
        data = source.read(row_size)
        require(len(data) == row_size, "truncated MAC x-face row")
        faces[k] = np.frombuffer(data, dtype="<f8")
    require(np.isfinite(faces).all(), "nonfinite MAC x-face row")
    require(np.array_equal(faces[:, 0], faces[:, -2]) and np.array_equal(faces[:, -1], faces[:, 1]),
            "MAC x-face periodic copies disagree")
    return 0.5*(faces[:, 1:-1]+faces[:, 2:])


def one_sided_variance(fluctuation, axis):
    """Variance per positive/zero real Fourier mode, averaged over transverse lines."""
    n = fluctuation.shape[axis]
    transform = np.fft.rfft(fluctuation, axis=axis, norm="forward")
    modes = np.mean(np.abs(transform)**2, axis=1-axis)
    # DC and, for even n, the Nyquist mode have no distinct conjugate partner.
    paired_end = -1 if n % 2 == 0 else None
    modes[1:paired_end] *= 2.0
    return modes


def parseval_defect(modes, variance, direction):
    total = float(modes.sum())
    require(math.isclose(total, variance, rel_tol=5e-13, abs_tol=5e-14),
            f"{direction} spectrum fails the plane Parseval identity")
    return abs(total-variance)


def plane_spectra(u):
    mean = float(u.mean())
    second_moment = float(np.mean(u*u))
    fluctuation = u-mean
    variance = float(np.mean(fluctuation*fluctuation))
    require(all(map(math.isfinite, (mean, second_moment, variance))),
            "nonfinite reconstructed MAC plane moments")
    spectra = {direction: one_sided_variance(fluctuation, axis)
               for direction, axis in (("x", 1), ("z", 0))}
    defects = {direction: parseval_defect(modes, variance, direction)
               for direction, modes in spectra.items()}
    return {"u": mean, "uu": second_moment, "variance": variance, "parseval_abs_error": defects}, spectra


def sample_checkpoint(path):
    require(path.is_file(), f"MAC checkpoint is not a regular file: {path}")
    layers = []
    spectra = []
    # Hold the opened inode across the sequential checksum pass and the
    # small indexed plane reads. An atomic publication of a later checkpoint
    # to the same name cannot change the sampled inode.
    with path.open("rb") as source:
        before = os.fstat(source.fileno())
        raw_header = source.read(CHECKPOINT_HEADER.size)
        header = checkpoint_header(raw_header, before.st_size)
        config = {key: header[key] for key in CONFIG_KEYS}
        config.update(half_height=1.0, acceleration=1.0, density=1.0, nu=1.0/header["retau"],
                      laminar=bool(header["flags"] & 1), integrate_budget=bool(header["flags"] & 2))
        nx, ny, nz = (config[key] for key in ("nx", "ny", "nz"))
        _, centers = wall_mesh(ny, config["stretch"])
        sha, checksum = verify_payload(
            source, raw_header, REAL_BYTES*(header["velocity_count"]+header["budget_count"])
        )
        for wall, j in zip(("lower", "upper"), layer_indices(centers, config["retau"])):
            u = read_u_layer(source, nx, ny, nz, j)
            moments, energy = plane_spectra(u)
            y = float(centers[j])
            distance = y if wall == "lower" else 2.0-y
            layers.append({"wall": wall, "j": j, "y": y, "wall_distance": distance,
                           "y_plus": distance*config["retau"], **moments})
            spectra.append(energy)
        after = os.fstat(source.fileno())
        require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                "MAC checkpoint changed during sampling")

    return {
        "schema": SAMPLE_SCHEMA,
        "configuration": config,
        "run_id": str(header["run_id"]),
        "step": header["step"],
        "time": header["step"]*config["dt"],
        "sample_step": header["sample_step"],
        "sample_index": header["sample_index"],
        "target_y_plus": TARGET_Y_PLUS,
        "checkpoint": {"path": str(path), "bytes": before.st_size, "sha256": sha, "fnv1a64": checksum},
        "layers": layers,
        "mode_variance": {direction: (0.5*(spectra[0][direction]+spectra[1][direction])).tolist()
                          for direction in ("x", "z")},
    }



def spectrum_setup(setup):
    require(close([setup["lx"], setup["lz"], setup["retau"]],
                  [8*math.pi, 3*math.pi, DNS_RETAU], atol=1e-13, rtol=2e-12),
            "spectrum comparison requires the 8*pi by 3*pi box at imposed Re_tau=182.088")
    require(all(setup[key] == 1.0 for key in ("half_height", "acceleration", "density")),
            "spectrum comparison requires the MAC channel physical scales")
    require(close(setup["nu"], 1.0/setup["retau"], atol=1e-15, rtol=2e-12),
            "inconsistent MAC friction Reynolds number")

    faces, centers = wall_mesh(setup["ny"], setup["stretch"])
    require(close(faces, setup["y_face"]) and close(centers, setup["y_center"]),
            "MAC trajectory y geometry differs from the checkpoint mesh")
    layers = []
    for wall, j in zip(("lower", "upper"), layer_indices(centers, setup["retau"])):
        y = setup["y_center"][j]
        distance = y if wall == "lower" else 2.0-y
        layers.append({"wall": wall, "j": j, "y": y, "wall_distance": distance,
                       "y_plus": distance*setup["retau"]})
    config = {key: setup[key] for key in (*CONFIG_KEYS, "half_height", "acceleration", "density",
                                          "nu", "laminar", "integrate_budget")}
    return config, layers


def checkpoint_receipt(receipt, config):
    require(isinstance(receipt, dict), "invalid snapshot checkpoint receipt")
    sha = receipt["sha256"]
    checksum = receipt["fnv1a64"]
    require(isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha)
            and isinstance(checksum, str) and re.fullmatch(r"[0-9a-f]{16}", checksum),
            "invalid snapshot checkpoint SHA or FNV checksum")
    velocity, budget = checkpoint_payload_counts(config["nx"], config["ny"], config["nz"],
                                                 config["integrate_budget"])
    require(type(receipt["bytes"]) is int
            and receipt["bytes"] == CHECKPOINT_HEADER.size+REAL_BYTES*(velocity+budget+1),
            "snapshot checkpoint byte count differs from its mesh")
    return sha


def snapshot_spectra(document, config, run_id, layers, accepted_index, accepted_row):
    require(document["schema"] == SAMPLE_SCHEMA, "unsupported spectrum sample schema")
    require(document["configuration"] == config and document["run_id"] == run_id
            and type(document["configuration"]["laminar"]) is bool
            and type(document["configuration"]["integrate_budget"]) is bool,
            "spectrum snapshot configuration or run ID differs from the trajectory")
    require(document["target_y_plus"] == TARGET_Y_PLUS,
            "spectrum snapshot used a different wall-unit target")
    step, center = accepted_row[:2]
    require(all(type(document[key]) is int for key in ("step", "sample_step", "sample_index"))
            and document["step"] == document["sample_step"] == step
            and document["sample_index"] == accepted_index
            and finite_scalar(document["time"]) and document["time"] == step*config["dt"],
            "spectrum snapshot clock differs from its trajectory sample")

    have = document["layers"]
    require(isinstance(have, list) and len(have) == 2,
            "spectrum snapshot needs both physical wall layers")
    variances = []
    for layer, expected in zip(have, layers):
        require(layer["wall"] == expected["wall"] and type(layer["j"]) is int
                and layer["j"] == expected["j"]
                and all(finite_scalar(layer[key]) and close(layer[key], expected[key])
                        for key in ("y", "wall_distance", "y_plus")),
                "spectrum snapshot geometry differs from the selected trajectory layers")
        require(all(finite_scalar(layer[key]) for key in ("u", "uu", "variance"))
                and layer["variance"] >= 0 and layer["uu"] >= 0,
                "spectrum snapshot has nonphysical layer moments")
        j = expected["j"]
        require(close([layer["u"], layer["uu"]], center[[0, 3], j], atol=3e-12, rtol=3e-12),
                f"spectrum snapshot {layer['wall']} u/uu disagree with the trajectory sample")
        require(close(layer["u"]**2+layer["variance"], layer["uu"], atol=3e-12, rtol=3e-12),
                f"spectrum snapshot {layer['wall']} variance disagrees with its moments")
        variances.append(layer["variance"])

    modes = {}
    for direction in ("x", "z"):
        values = field(document["mode_variance"], direction, config[f"n{direction}"]//2+1)
        require((values >= 0).all(), "spectrum snapshot contains negative modal variance")
        parseval_defect(values, 0.5*sum(variances), direction)
        modes[direction] = values
    return modes, np.asarray(variances)


def average_snapshots(paths, setup, accepted, config, layers):
    first_step, last_step = accepted[0][0], accepted[-1][0]
    require(len(paths) >= 2, "at least two spectrum snapshots are required")
    at_step = {row[0]: (index, row) for index, row in enumerate(accepted)}
    total = {direction: np.zeros(config[f"n{direction}"]//2+1) for direction in ("x", "z")}
    variance_sum = np.zeros(2)
    provenance = []
    seen = set()
    steps = []
    stride = None
    for index, path in enumerate(paths):
        raw = path.read_bytes()
        document = strict_json(raw.decode("utf-8"))
        step = document["step"]
        require(type(step) is int and step in at_step,
                f"{path}: snapshot step is missing from the trajectory")
        if steps:
            gap = step-steps[-1]
            require(gap > 0, f"{path}: duplicate or out-of-order spectrum snapshot step")
            require(stride is None or gap == stride,
                    f"{path}: spectrum snapshots must be equally spaced")
            stride = gap
        else:
            require(step == first_step,
                    f"{path}: snapshots must start at the trajectory sampling anchor")
        steps.append(step)
        sha = checkpoint_receipt(document["checkpoint"], config)
        require(sha not in seen, f"{path}: repeated spectrum checkpoint SHA")
        seen.add(sha)
        modes, variances = snapshot_spectra(document, config, setup["run_id"], layers, *at_step[step])
        # Equal step widths cancel after dividing by the total duration.
        weight = 0.5 if index in (0, len(paths)-1) else 1.0
        for direction, array in modes.items():
            total[direction] += weight*array
        variance_sum += weight*variances
        provenance.append({"snapshot": str(path), "snapshot_sha256": hashlib.sha256(raw).hexdigest(),
                           "checkpoint_sha256": sha, "step": step, "time": document["time"]})

    require(steps[-1] == last_step, "snapshots must reach the final trajectory sample")
    for mode in total.values():
        mode /= len(paths)-1
    variance_sum /= len(paths)-1
    for direction, array in total.items():
        parseval_defect(array, float(variance_sum.mean()), direction)
    timing = {
        "start_step": first_step, "end_step": last_step,
        "start_time": first_step*config["dt"], "end_time": last_step*config["dt"],
        "stride_steps": stride, "stride_time": stride*config["dt"],
        "duration": (last_step-first_step)*config["dt"], "snapshot_count": len(paths),
        "averaging": "Equal-step endpoint trapezoid of the two-wall mean spectral variance",
        "centering": "The instantaneous xz mean is removed separately at each wall layer",
    }
    return total, variance_sum, timing, provenance


def interpolate_modes(y, spectra, positions):
    require(all(y[0] <= position <= y[-1] for position in positions),
            "selected layer lies outside the DNS spectrum wall-normal support")
    values = []
    for position in positions:
        hi = min(max(1, int(np.searchsorted(y, position))), len(y)-1)
        lo = hi-1
        weight = (position-y[lo])/(y[hi]-y[lo])
        values.append((1.0-weight)*spectra[:, lo]+weight*spectra[:, hi])
    return np.stack(values)


def dns_cross_check(profile_variance, x_integrals, z_integrals):
    def summarize(profile, x, z):
        return {
            "velocity_fluctuation_profile_plus": float(profile),
            "integrated_x_plus": float(x),
            "integrated_z_plus": float(z),
            "x_minus_profile_relative": float((x-profile)/profile) if profile else None,
            "z_minus_profile_relative": float((z-profile)/profile) if profile else None,
            "x_minus_z_relative_to_profile": float((x-z)/profile) if profile else None,
        }

    return {"layers": [summarize(*p) for p in zip(profile_variance, x_integrals, z_integrals)],
            "two_wall_mean": summarize(profile_variance.mean(), x_integrals.mean(), z_integrals.mean())}


def read_dns_spectra(directory, config, layers):
    try:
        import h5py
    except ImportError as error:
        raise ValueError("spectrum comparison needs h5py in the selected Python environment") from error

    path = directory/DNS_SPECTRA_FILE
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DNS_SPECTRA_SHA256,
            f"{path}: DNS spectra SHA256 mismatch")
    text_y, text = read_dns(directory)
    positions = [layer["wall_distance"]/config["half_height"] for layer in layers]
    directions = {}
    integrals = {}
    with h5py.File(io.BytesIO(raw), "r") as file:
        def scalar(key):
            dataset = np.asarray(file[key][:])
            require(dataset.shape == (1,) and np.isfinite(dataset).all(), f"invalid DNS scalar {key}")
            return dataset[0].item()

        domain = [scalar(key) for key in ("Lx", "Ly", "Lz")]
        require(close(domain, [config["lx"], 2.0*config["half_height"], config["lz"]],
                      atol=1e-13, rtol=2e-12), "DNS spectra periods differ from the MAC box")
        grid = [scalar(key) for key in ("nx", "ny", "nz")]
        require(grid == [1024, 192, 512], "unexpected Lee–Moser spectrum grid")
        friction, viscosity, retau = (scalar(key) for key in ("u_tau", "nu", "Re_tau"))
        require(friction > 0 and viscosity > 0
                and close(retau, friction*config["half_height"]/viscosity)
                and abs(retau-DNS_RETAU) <= 5e-4, "invalid DNS wall-unit metadata")

        y = np.asarray(file["Y_delta"][:])
        require(y.shape == text_y.shape and close(y, text_y, atol=3e-13, rtol=0),
                "DNS spectra and velocity fluctuation profile have different wall coordinates")
        for direction, dns_count, period in (("x", grid[0], domain[0]), ("z", grid[2], domain[2])):
            k = np.asarray(file[f"k{direction}"][:])
            density = np.asarray(file[f"Euu_k{direction}"][:])
            dk = 2.0*math.pi/period
            require(k.shape == (dns_count//2,) and close(k, dk*np.arange(len(k)), atol=2e-13, rtol=2e-12)
                    and density.shape == (len(k), len(y)) and np.isfinite(density).all()
                    and (density >= 0).all(), f"invalid DNS {direction} spectrum grid or density")
            at_layers = interpolate_modes(text_y, density, positions)*(dk/friction**2)
            quantities = at_layers.mean(axis=0)
            directions[direction] = (k, quantities)
            integrals[direction] = at_layers.sum(axis=1)

    text_variance = np.interp(positions, text_y, text["u_rms_plus"]**2)
    reference = {
        "spectra": str(path), "spectra_sha256": DNS_SPECTRA_SHA256,
        "profile_sha256": {name: sha for name, sha, _ in DNS_FILES},
        "grid": grid, "domain": domain, "re_tau": retau, "u_tau": friction, "nu": viscosity,
        "conversion": "Tabulated one-sided density times delta_k divided by DNS u_tau squared",
        "wall_normal_interpolation": "Linear in Y_delta at each actual MAC layer wall distance",
        "tabulated_nyquist": False,
        "variance_cross_check": dns_cross_check(text_variance, integrals["x"], integrals["z"]),
    }
    return directions, reference


def compare_direction(les, dns, k_dns, n, period, wall_scale):
    # DNS excludes its Nyquist. An odd LES length has no exact Nyquist bin.
    below_nyquist = (n-1)//2
    common_stop = min(below_nyquist, len(dns)-1)+1
    mode = np.arange(1, common_stop)
    k = k_dns[1:common_stop]
    wavelengths = period*wall_scale/mode
    common_les = les[1:common_stop]
    common_dns = dns[1:common_stop]
    les_total, dns_total = float(common_les.sum()), float(common_dns.sum())

    bands = {}
    for label, mask in (("lambda_plus_ge_200", wavelengths >= 200),
                        ("lambda_plus_80_to_200", (wavelengths >= 80) & (wavelengths < 200)),
                        ("lambda_plus_lt_80", wavelengths < 80)):
        bands[label] = {
            "mode_count": int(mask.sum()),
            "les_variance_plus": float(common_les[mask].sum()),
            "dns_variance_plus": float(common_dns[mask].sum()),
        }
    cutoff = n//2
    at_nyquist = None
    if n % 2 == 0:
        at_nyquist = {
            "mode": cutoff, "k": (2.0*math.pi/period)*cutoff,
            "les_variance_plus": float(les[cutoff]),
            "dns_variance_plus": float(dns[cutoff]) if cutoff < len(dns) else None,
        }
    return {
        "common_modes": {
            "mode": mode.tolist(), "k": k.tolist(), "lambda_plus": wavelengths.tolist(),
            "les_variance_plus": common_les.tolist(), "dns_variance_plus": common_dns.tolist(),
        },
        "common_total_variance_plus": {"les": les_total, "dns": dns_total},
        "normalized_l1_error": (
            float(np.abs(common_les-common_dns).sum())/dns_total if dns_total else None
        ),
        "bands": bands,
        "dc_variance_plus": {"les": float(les[0]), "dns": float(dns[0])},
        "les_nyquist_wavenumber": math.pi*n/period,
        "at_les_nyquist": at_nyquist,
        "les_sub_nyquist_above_dns_support_variance_plus": float(les[common_stop:below_nyquist+1].sum()),
        "dns_high_frequency_tail_variance_plus": float(dns[cutoff+1:].sum()),
        "all_tabulated_variance_plus": {"les": float(les.sum()), "dns": float(dns.sum())},
    }


def compare_trajectory(report, samples, snapshots, dns_directory):
    require(len(snapshots) >= 2, "at least two spectrum snapshots are required")
    setup, accepted, trajectory = read_segments([(report, samples)])
    config, layers = spectrum_setup(setup)
    les, variances, timing, provenance = average_snapshots(snapshots, setup, accepted, config, layers)
    dns, reference = read_dns_spectra(dns_directory, config, layers)
    drive_stress = config["acceleration"]*config["half_height"]
    wall_scale = math.sqrt(drive_stress)/config["nu"]
    spectra = {}
    for direction in ("x", "z"):
        k, reference_modes = dns[direction]
        spectra[direction] = compare_direction(
            les[direction]/drive_stress, reference_modes, k,
            config[f"n{direction}"], config[f"l{direction}"], wall_scale
        )
    return {
        "schema": COMPARISON_SCHEMA,
        "run_id": setup["run_id"],
        "configuration": config,
        "trajectory": trajectory[0],
        "target_y_plus": TARGET_Y_PLUS,
        "sampling": timing,
        "layers": [dict(layer, les_variance_plus=float(variance/drive_stress))
                   for layer, variance in zip(layers, variances)],
        "snapshots": provenance,
        "dns_reference": reference,
        "modal_quantity": "One-sided per-mode variance in each dataset's friction units",
        "wavelength_units": "MAC imposed-drive wall units",
        "common_support": "Positive modes shared by the two grids and strictly below the LES Nyquist",
        "spectra": spectra,
    }


def write_json(path, document):
    def publish(stream):
        json.dump(document, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    atomic_write(path, publish)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("sample", help="sample a completed MAC checkpoint")
    sample.add_argument("--checkpoint", type=Path, required=True)
    sample.add_argument("--output", type=Path, required=True)
    compare = commands.add_parser("compare", help="compare time-averaged spectra on the common DNS box")
    compare.add_argument("--report", type=Path, required=True)
    compare.add_argument("--samples", type=Path, required=True)
    compare.add_argument("--snapshot", type=Path, required=True, action="append")
    compare.add_argument("--dns-dir", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "sample":
            check_output_paths([args.checkpoint], [args.output])
            document = sample_checkpoint(args.checkpoint)
        else:
            inputs = [args.report, args.samples, *args.snapshot, args.dns_dir/DNS_SPECTRA_FILE]
            inputs.extend(args.dns_dir/name for name, _, _ in DNS_FILES)
            check_output_paths(inputs, [args.output])
            document = compare_trajectory(args.report, args.samples, args.snapshot, args.dns_dir)
        write_json(args.output, document)
    except (OSError, ValueError, TypeError, KeyError, IndexError,
            AttributeError, OverflowError) as error:
        print(f"Channel spectrum rejected input: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
