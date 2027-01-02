"""Resolve the two wall layers without changing the streamwise stations."""
import argparse
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np

from bump import compare, profile, reference
from compare_bump import shear
from sections import load, prepare, snapshot, volumes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from field_checks import check_sums, checksum


def graded(grid, count):
    xyz = load(grid, True)
    if count < 2:
        raise ValueError("at least two layers per wall")

    def layers(a, b, height):
        s = (np.arange(1, count)/count)[None, :, None, None]
        width = abs((b-a)[..., 1:2])
        if np.min(width) < height:
            raise ValueError("edge too short for wall spacing")
        return a+(b-a)*(s**4+(s-s**4)*height/width)

    # Preserve all old nodes and the two physical walls. The lower layer
    # is already thin at the crest. Limit the first spacing on the flats.
    x = np.concatenate((xyz[:, :1], layers(xyz[:, :1], xyz[:, 1:2], .0148),
                        xyz[:, 1:-1], layers(xyz[:, -1:], xyz[:, -2:-1], .08)[:, ::-1],
                        xyz[:, -1:]), axis=1)
    if not np.all(np.diff(x[..., 1], axis=1) > 0):
        raise ValueError("folded wall layer")
    v = volumes(x)
    grouped = np.concatenate((v[:, :count].sum(1, keepdims=True), v[:, count:-count],
                              v[:, -count:].sum(1, keepdims=True)), axis=1)
    change = abs(grouped/volumes(xyz)-1.)
    print("volume mismatch", change.max(), "ends", change[[0, -1]].max())
    if change.max() > 1e-12:
        raise ValueError("changed parent volumes")
    return x


def check_velocity(x, fields):
    # Rebuild the three mean area vectors from the diagonals of each
    # quadrilateral. Only the x flux omits its repeated periodic face.
    rows, fluxes = [], []
    for d, name in enumerate(("qx", "qy", "qz")):
        a, b = (d+1) % 3, (d+2) % 3
        plane = np.moveaxis(x, (2-a, 2-b), (0, 1))
        area = .5*np.cross(plane[1:, 1:]-plane[:-1, :-1], plane[:-1, 1:]-plane[1:, :-1])
        area = np.moveaxis(area, (0, 1), (2-a, 2-b))
        area = np.moveaxis(area, 2-d, 0)
        rows.append(np.moveaxis(area[:-1]+area[1:], 0, 2-d))
        q = np.moveaxis(fields[name], 2-d, 0)
        pair = q+np.roll(q, -1, axis=0) if d == 0 else q[:-1]+q[1:]
        fluxes.append(np.moveaxis(pair, 0, 2-d))
    velocity = np.linalg.solve(np.stack(rows, axis=-2), np.stack(fluxes, axis=-1)[..., None])
    for d, name in enumerate("uvw"):
        np.testing.assert_allclose(velocity[..., d, 0], fields[name], atol=2e-13, rtol=0.)


def checked_frame(file, x, step, dt, outlet="balance"):
    fields = snapshot(file, x, True, step, outlet, dt)[0]
    with h5py.File(file) as f:
        check_sums(f, [checksum(fields[k], step) for k in ("pressure", "qx", "qy", "qz")])
    check_velocity(x, fields)
    return fields


def paired(grid, path, count, app, old, stencil):
    # Reproduce the previous 21-step comparison separately. It uses a
    # prescribed outlet pressure and a different time step from sample().
    x = graded(grid, count)
    if app:
        prepare(path, x, True, "pressure")
        with (path/"run.log").open("w") as log:
            subprocess.run([str(app.resolve()), "--run", str(path/"inputs"),
                            "avwis.run.steps=21", "avwis.run.interval=21",
                            f"avwis.run.snapshot={path}/s"],
                           stdout=log, stderr=subprocess.STDOUT, timeout=1800, check=True)
    fields = checked_frame(path/"s.21.h5", x, 21, .0002, "pressure")
    folder = path/stencil
    if old:
        folder.mkdir()
        reference(old, folder, x, 21, stencil)
    prev = compare(folder/"old.json", x, fields, 21, stencil)
    return np.column_stack((profile(fields["pressure"], x), prev))


def sample(grid, path, count, steps, app=None):
    x = graded(grid, count)
    dt = .0512/steps
    if app:
        prepare(path, x, True, "balance")
        with (path/"log").open("w") as log:
            subprocess.run([str(app.resolve()), "--run", str(path/"inputs"),
                            f"avwis.run.steps={steps}", f"avwis.run.dt={dt}",
                            f"avwis.run.interval={steps-1}", f"avwis.run.snapshot={path}/s"],
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
    # Match velocity at .0512 and pressure at .051175. The latter is the
    # midpoint of the last two pressure times on the smaller step.
    previous = checked_frame(path/f"s.{steps-1}.h5", x, steps-1, dt)
    fields = checked_frame(path/f"s.{steps}.h5", x, steps, dt)
    pressure = fields["pressure"]
    if steps == 2048:
        pressure = .5*(previous["pressure"]+pressure)
    elif steps != 1024:
        raise ValueError("unmatched pressure time")
    trace = profile(pressure, x)
    print("layers", count, "steps", steps, "drop", trace[0],
          "end shear", shear(x, fields["w"]))
    return trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("count", type=int)
    parser.add_argument("steps", type=int, choices=(21, 1024, 2048))
    parser.add_argument("--app", type=Path, help="run before auditing a new output directory")
    parser.add_argument("--legacy", type=Path, help="run the legacy paired-grid solver")
    parser.add_argument("--stencil", choices=("default", "vwis"))
    args = parser.parse_args()
    if args.steps == 21:
        if not args.stencil:
            parser.error("21 steps require a legacy stencil")
        p = paired(args.grid, args.path.resolve(), args.count, args.app, args.legacy, args.stencil)
        np.savetxt(args.path/args.stencil/"sections.txt", p)
    else:
        if args.legacy or args.stencil:
            parser.error("legacy comparison requires 21 steps")
        p = sample(args.grid, args.path.resolve(), args.count, args.steps, args.app)
        np.savetxt(args.path/"sections.txt", p)
