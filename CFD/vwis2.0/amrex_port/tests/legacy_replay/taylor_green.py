#!/usr/bin/env python3
"""Create and read native VWiS fields for an unforced periodic vortex."""

import argparse
import json
import math
from pathlib import Path
import struct

import numpy as np


PETSC_VEC = 1211214
SPEED = .25
VISCOSITY = .01
DT = .002
ADVANCES = 21


def coordinates(shape):
    nx, ny, nz = shape
    k, j, i = np.indices((nz + 2, ny + 2, nx + 2))
    return i, j, k


def fields_at(shape, time):
    i, j, k = coordinates(shape)
    nx, ny, nz = shape
    x = math.tau * (i - .5) / nx
    y = math.tau * (j - .5) / ny
    amp = SPEED * math.exp(-2 * VISCOSITY * math.tau**2 * time)
    u = np.zeros((*i.shape, 3))
    u[..., 0] = amp * np.sin(x) * np.cos(y)
    u[..., 1] = -amp * np.cos(x) * np.sin(y)
    pressure = amp**2 / 4 * (np.cos(2 * x) + np.cos(2 * y))
    flux = np.zeros_like(u)
    flux[..., 0] = (amp * np.sin(math.tau * i / nx) * np.cos(y)
                    * np.sinc(1 / ny) / (ny * nz))
    flux[..., 1] = (-amp * np.cos(x) * np.sin(math.tau * j / ny)
                    * np.sinc(1 / nx) / (nx * nz))
    return u, pressure, flux


def write_native(path, values):
    with path.open("wb") as output:
        output.write(struct.pack(">ii", PETSC_VEC, values.size))
        output.write(np.ascontiguousarray(values, dtype=">f8").tobytes())


def read_native(path, shape, components=1):
    nx, ny, nz = shape
    dims = (nz + 2, ny + 2, nx + 2)
    if components > 1:
        dims += (components,)
    count = math.prod(dims)
    with path.open("rb") as stream:
        if stream.read(8) != struct.pack(">ii", PETSC_VEC, count):
            raise ValueError(f"{path}: wrong PETSc vector class or length")
        payload = stream.read()
    if len(payload) != 8 * count:
        raise ValueError(f"{path}: wrong binary precision or incomplete field")
    field = np.frombuffer(payload, dtype=">f8").reshape(dims)
    if not np.isfinite(field).all():
        raise ValueError(f"{path}: nonfinite field")
    return field


def seed(path, shape, dt=DT, advances=ADVANCES):
    nx, ny, nz = shape
    if min(shape) < 4 or dt <= 0 or not math.isfinite(dt) or advances < 2:
        raise ValueError("Taylor-Green fixture needs four cells per direction and at least two advances")
    path.mkdir(parents=True, exist_ok=False)
    (path / "bcs.dat").write_text("7 7 7 7 7 7\n")
    (path / "control.dat").write_text(
        f"""-uniform
-IM {nx+1}
-JM {ny+1}
-KM {nz+1}
-Lx 1
-Ly 1
-Lz 1
-i_periodic 1
-j_periodic 1
-k_periodic 1
-rstart 0
-totalsteps {advances-1}
-ren {1/VISCOSITY:.17g}
-dt {dt:.17g}
-imp_tol 1e-11
-amg_coarsentype 10
-replay_amg_fixed_cycle true
-replay_pressure_retries 14
-poisson_it 300
-poisson_tol 1e-11
-second_order 1
-imm 0
-les 0
-hdf5 0
-write_hdf5 0
-read_hdf5 0
-tio 1
""")
    velocity, pressure, flux = fields_at(shape, 0)
    # Original Contra2Cart recovers cell velocity by averaging the two
    # integrated normal face values. Match its initial discrete state.
    velocity[..., 0] *= np.sinc(1 / ny) * math.cos(math.pi / nx)
    velocity[..., 1] *= np.sinc(1 / nx) * math.cos(math.pi / ny)
    for prefix, values in (("ufield", velocity), ("pfield", pressure), ("vfield", flux),
                           ("nvfield", np.zeros_like(pressure))):
        write_native(path / f"{prefix}000000_0.dat", values)
    (path / "fixture.json").write_text(json.dumps({
        "unit_cube": True, "grid": shape, "dt": dt, "advances": advances,
        "viscosity": VISCOSITY, "velocity_amplitude": SPEED,
        "initial_file_index": 0, "first_advanced_file_index": 1,
        "final_file_index": advances - 1, "final_velocity_time": advances * dt,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grid", type=int, nargs=3, default=(16, 16, 4))
    parser.add_argument("--dt", type=float, default=DT)
    parser.add_argument("--advances", type=int, default=ADVANCES)
    opts = parser.parse_args()
    seed(opts.output, opts.grid, opts.dt, opts.advances)
