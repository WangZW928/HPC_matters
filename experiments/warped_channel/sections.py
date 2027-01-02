"""Prepare or audit the 5 x 45 x 21 single-block bump, in SI units."""
import argparse
import itertools
import math
from pathlib import Path
import struct

import h5py
import numpy as np


def load(path, paired):
    values = np.fromstring(path.read_text(), sep=" ")
    if not np.array_equal(values[:4], [1, 5, 45, 21]) or not np.isfinite(values).all():
        raise ValueError("expected the single-block 5 x 45 x 21 grid")
    # Transform the descending span to x, the height to y and the stream to z.
    xyz = values[4:].reshape(3, 21, 45, 5)[[1, 2, 0]].transpose(2, 1, 3, 0)[:, :, ::-1]
    if paired:
        xyz = xyz[:, [0, 11, *range(13, 21)]]
        xyz = np.concatenate((xyz[:1]-[0, 0, 1], xyz, xyz[-1:]+[0, 0, 1]))
    return xyz


def prepare(path, xyz, paired, outlet):
    path.mkdir(parents=True)
    nz, ny, nx = xyz.shape[:3]
    grid = path/"nodes.dat"
    with grid.open("wb") as f:
        f.write(struct.pack("=4i", 1, nx, ny, nz))
        xyz.transpose(3, 0, 1, 2).tofile(f)
    bc = "pressure\navwis.bc.zhi.pressure = 0" if outlet == "pressure" else "balance"
    (path/"inputs").write_text(f"""avwis.n_cell = {nx-1} {ny-1} {nz-1}
avwis.max_grid_size = 64
avwis.grid_format = binary
avwis.grid_file = {grid.resolve()}
avwis.periodic = 1 0 0
avwis.bc.ylo = wall
avwis.bc.yhi = wall
avwis.bc.zlo = inlet
avwis.bc.zlo.velocity = 0 0 1
avwis.bc.zhi = {bc}
avwis.run.dt = {.0002 if paired else 1e-5}
avwis.run.nu = {.01 if paired else 1e-6}
avwis.run.steps = 21
avwis.run.integrator = midpoint
""")


def volumes(xyz):
    # Six tetrahedra incident on the body diagonal, independent of the
    # solver's face-pyramid implementation.
    shape = np.array(xyz.shape[:3])-1
    p = xyz[:-1, :-1, :-1]
    v = np.zeros(p.shape[:-1])
    for order in itertools.permutations(range(3)):
        offset = np.zeros(3, dtype=int)
        edges = []
        for d in order:
            offset[d] += 1
            edges.append(xyz[tuple(map(slice, offset, offset+shape))]-p)
        a, b, c = edges
        v += abs((np.cross(a, b)*c).sum(axis=3))/6
    if not np.all(v > 0):
        raise ValueError("degenerate grid")
    return v


def check_metadata(f, outlet, shape, dt, nu):
    tokens = bytes(f["metadata"][:]).decode("ascii").split()
    pressure = outlet == "pressure"
    gauge = "pressure-midpoint-" + ("outlet" if pressure else "mean-zero")
    if tokens[:5] != ["avwis-midpoint-v1", "snapshot", "kji", "SI", gauge]:
        raise ValueError(f"unexpected pressure convention in {f.filename}")
    values = {}
    for token in tokens[5:]:
        key, value = token.split("=", 1)
        values.setdefault(key, []).append(value)
    if values.pop("grid", None) != ["nodes-v1"]:
        raise ValueError("grid type")
    expected = dict(profiles=[1], initial=[0], bulk=[1], nu=[nu], dt=[dt], user_source=[0],
                    reference_length=[1], axis=[0, 1, 2], n=list(shape[::-1]), periodic=[1, 0, 0],
                    stretch=[0]*3, velocity=[0]*3, force=[0]*3, rate=[0]*3,
                    bc=[0, 0, 1, 1, 3, 5 if pressure else 4], parabolic=[0]*6, pressure=[0]*6,
                    u=[0]*14+[1]+[0]*3)
    for key, ref in expected.items():
        numbers = [float.fromhex(x) if "p" in x.lower() else float(x)
                   for x in values.get(key, [])]
        if numbers != ref:
            raise ValueError((f.filename, key, numbers, ref))


def snapshot(path, xyz, paired, step, outlet, dt=None):
    if dt is None:
        dt = .0002 if paired else 1e-5
    nz, ny, nx = shape = tuple(n-1 for n in xyz.shape[:3])
    sizes = dict.fromkeys(("pressure", "u", "v", "w", "qx"), shape)
    sizes.update(qy=(nz, ny+1, nx), qz=(nz+1, ny, nx), clock=(4,))
    with h5py.File(path) as f:
        check_metadata(f, outlet, shape, dt, .01 if paired else 1e-6)
        fields = {}
        for key, size in sizes.items():
            if f[key].shape != size or f[key].dtype != np.float64:
                raise ValueError((key, f[key].shape, f[key].dtype))
            fields[key] = f[key][:]
            if not np.isfinite(fields[key]).all():
                raise ValueError(key)
        if not np.array_equal(fields["clock"], [step, step*dt, dt, (step-.5)*dt]):
            raise ValueError("wrong time level")
        for d, name in enumerate(("x_nodes", "y_nodes", "z_nodes")):
            if f[name].dtype != np.float64 or not np.array_equal(f[name][:], xyz[..., d]):
                raise ValueError(name)
        metadata = bytes(f["metadata"][:])
    qx, qy, qz = (fields[name] for name in ("qx", "qy", "qz"))
    p = fields["pressure"]
    y = xyz[0, :, 0, 1]
    inlet = np.diff(y)[:, None]*np.diff(xyz[0, 0, :, 0])
    if not np.max(abs(qz[0]-inlet)) < 1e-14 or np.any(qy[:, (0, -1), :]):
        raise ValueError("inlet or walls")
    flux = max(abs(math.fsum(section.ravel())-5) for section in qz)
    faces = [np.roll(qx, -1, axis=2), -qx, qy[:, 1:], -qy[:, :-1], qz[1:], -qz[:-1]]
    net = np.array([math.fsum(values) for values in zip(*(a.ravel() for a in faces))])
    div = np.max(abs(net/volumes(xyz).ravel()))
    # Both sections have the same areas. This is a cell pressure difference,
    # not a reconstructed wall trace.
    drop = np.average(p[0]-p[-1], weights=inlet)
    print(path, "flow error", flux, "divergence", div, "pressure difference", drop, flush=True)
    if not (flux <= 5e-11 and div <= 5e-11):
        raise ValueError("continuity")
    return fields, metadata


def audit(path, xyz, paired, step, outlet, reference=None, exact=False):
    fields, metadata = snapshot(path, xyz, paired, step, outlet)
    if reference:
        ref, config = snapshot(reference, xyz, paired, step, outlet)
        if metadata != config:
            raise ValueError("reference configuration")
        for key, value in fields.items():
            diff = np.max(abs(value-ref[key]))
            print(key, "max difference", diff)
            limit = 0. if exact else 5e-10*max(1., np.max(abs(ref[key])))
            if not diff <= limit:
                raise ValueError(key)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("grid", type=Path)
    cli.add_argument("--paired", action="store_true")
    cli.add_argument("--step", type=int, default=21)
    cli.add_argument("--outlet", choices=("pressure", "balance"), default="pressure")
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=Path)
    action.add_argument("--audit", type=Path)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--exact", action="store_true", help="require identical restored values")
    args = cli.parse_args()
    if args.exact and not (args.audit and args.reference):
        cli.error("--exact requires --audit and --reference")
    nodes = load(args.grid, args.paired)
    if args.prepare:
        prepare(args.prepare, nodes, args.paired, args.outlet)
    else:
        audit(args.audit, nodes, args.paired, args.step, args.outlet, args.reference, args.exact)
