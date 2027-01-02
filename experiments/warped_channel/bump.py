"""Same inlet, geometry and initial face fluxes, two independent steppers."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from sections import load, prepare, snapshot, volumes


def refine(xyz, axes=(0, 1)):
    # Bisect logical edges. On warped faces the triangulation can change.
    for axis in axes:
        nodes = np.moveaxis(xyz, axis, 0)
        refined = np.empty((2*len(nodes)-1, *nodes.shape[1:]))
        refined[::2] = nodes
        refined[1::2] = .5*(nodes[1:]+nodes[:-1])
        xyz = np.moveaxis(refined, 0, axis)
    return xyz


def reference(app, path, xyz, count, stencil):
    # Override the legacy replay's optional blended profile. Use the same
    # edge streamfunction as a uniform inlet over a varying cross section.
    edge = .5*(xyz[:, :, :-1]+xyz[:, :, 1:])
    eta = edge[..., 1]-edge[:, :1, :, 1]
    height = eta[:, -1:]
    psi = (eta/height)*height[:1]*np.diff(xyz[..., 0], axis=2)
    nx = xyz.shape[2]
    with (path/"grid.dat").open("w") as f:
        print(1, file=f)
        print(*xyz.shape[:3][::-1], file=f)
        for c in range(3):
            np.savetxt(f, xyz[..., c].reshape(-1, nx), fmt="%.17g")
    qx = np.zeros((len(xyz)-1, xyz.shape[1]-1, nx))
    with (path/"initial_faces.dat").open("w") as f:
        for flux in (qx, -np.diff(psi, axis=0), np.diff(psi, axis=1)):
            np.savetxt(f, flux.reshape(-1, flux.shape[-1]), fmt="%.17g")
    with (path/"legacy.log").open("w") as f:
        subprocess.run([str(app.resolve()), "grid=grid.dat", "initial_faces=initial_faces.dat",
                        "report=old.json", "dt=0.0002", "viscosity=.01", f"steps={count}",
                        f"vwis_stencil={int(stencil == 'vwis')}"], cwd=path, stdout=f, stderr=subprocess.STDOUT,
                       timeout=900, check=True)


def profile(p, xyz):
    # Projected area in the cross-section plane, averaged over the two faces.
    area = np.diff(xyz[..., 0], axis=2)[:, :-1]*np.diff(
        .5*(xyz[:, :, 1:, 1]+xyz[:, :, :-1, 1]), axis=1)
    w = (area[1:]+area[:-1])*.5
    if not np.all(w > 0):
        raise ValueError("section orientation")
    mean = (w*p).sum((1, 2))/w.sum((1, 2))
    return mean-mean[-1]


def legacy_balance(row, xyz, vol):
    nz, ny, nx = vol.shape
    x = np.asarray(row["flux_i"]).reshape(nz, ny, nx+1)
    y = np.asarray(row["flux_j"]).reshape(nz, ny+1, nx)
    z = np.asarray(row["flux_k"]).reshape(nz+1, ny, nx)
    inlet = np.diff(xyz[0, :, 0, 1])[:, None]*np.diff(xyz[0, 0, :, 0])
    net = np.diff(x, axis=2)+np.diff(y, axis=1)+np.diff(z, axis=0)
    if not (np.max(abs(x[:, :, -1]-x[:, :, 0])) <= 1e-14
            and np.max(abs(y[:, [0, -1]])) <= 1e-14 and 0 <= row["wall_trace_linf"] <= 1e-12
            and np.max(abs(z[0]-inlet)) <= 1e-14 and np.max(abs(z.sum((1, 2))-5)) <= 5e-11
            and np.max(abs(net/vol)) <= 1e-9):
        raise ValueError(("legacy face balance", row["step"]))


def compare(path, xyz, fields, step, stencil):
    data = json.loads(path.read_text())
    shape = fields["pressure"].shape
    if (data["shape"] != list(shape[::-1]) or data["viscosity"] != .01 or data["dt"] != .0002
            or data["discretization"] != stencil or len(data["series"]) != step
            or data["inlet_velocity"] != 1 or data["time_scheme"] != "coupled_cn"
            or data["pressure_scheme"] != "full_pressure" or data["vwis_incremental"]):
        raise ValueError("legacy configuration")
    vol = volumes(xyz)
    legacy_vol = np.asarray(data["volume"]).reshape(shape)
    if not np.all(np.isfinite(legacy_vol) & (legacy_vol > 0)):
        raise ValueError("invalid legacy volumes")
    print("legacy relative volume difference", np.max(abs(legacy_vol/vol-1.)))
    np.testing.assert_allclose(legacy_vol, vol, atol=0., rtol=1e-12)
    for i, row in enumerate(data["series"], 1):
        if not (row["step"] == i and abs(row["velocity_time"]-i*.0002) < 1e-14
                and abs(row["pressure_time"]-(i-.5)*.0002) < 1e-14
                and 0 <= row["momentum_defect"] <= 1e-8
                and 0 <= row["divergence"] <= 1e-9 and 0 <= row["boundary_flux_error"] <= 1e-9):
            raise ValueError(f"legacy step {i}")
        legacy_balance(row, xyz, vol)
    p = np.asarray(row["pressure"]).reshape(shape)
    v = np.asarray(row["velocity"]).reshape(3, *shape)
    if not (np.isfinite(p).all() and np.isfinite(v).all()):
        raise ValueError("nonfinite legacy field")
    if np.all(p == p.flat[0]):
        raise ValueError("invalid legacy reference norm")
    dv = np.stack([fields[key] for key in "uvw"])-v
    def norm(a):
        return np.sqrt((a*a*vol).sum())
    def centered(a):
        return a-np.average(a, weights=vol)
    def relative(diff, ref):
        denom = norm(ref)
        if not np.isfinite(denom) or denom <= 0.:
            raise ValueError("invalid legacy reference norm")
        error = norm(diff)/denom
        if not np.isfinite(error):
            raise ValueError("nonfinite relative error")
        return error
    dp = centered(fields["pressure"]-p)
    print("relative L2 velocity", relative(dv, v), "pressure", relative(dp, centered(p)))
    print("legacy pressure drop", profile(p, xyz)[0])
    return profile(p, xyz)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("app", type=Path)
    parser.add_argument("--grid-size", choices=("pair", "refined", "y", "z", "full"), default="pair")
    parser.add_argument("--outlet", choices=("balance", "pressure"), default="pressure")
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--half-dt", action="store_true")
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--stencil", choices=("default", "vwis"), default="vwis")
    args = parser.parse_args()
    if args.steps < 2 or (args.legacy and (args.half_dt or args.grid_size != "pair"
                                        or args.outlet != "pressure")):
        parser.error("legacy requires the paired grid, standard dt and pressure outlet")
    paired = args.grid_size != "full"
    xyz = load(args.grid, paired)
    axes = {"y": (1,), "z": (0,), "refined": (0, 1)}
    if args.grid_size in axes:
        xyz = refine(xyz, axes[args.grid_size])
    dt = (.0002 if paired else 1.e-5)/(2 if args.half_dt else 1)
    folder = args.out.resolve()
    prepare(folder, xyz, paired, args.outlet)
    interval = args.steps-1 if args.half_dt else max(1, args.steps//4)
    cmd = [str(args.app.resolve()), "--run", str(folder/"inputs"), "avwis.max_grid_size=128",
           f"avwis.run.steps={args.steps}", f"avwis.run.dt={dt}", f"avwis.run.interval={interval}",
           f"avwis.run.snapshot={folder}/s"]
    with (folder/"run.log").open("w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=1800)
    trace = []
    for step in sorted({*range(interval, args.steps+1, interval), args.steps}):
        fields, _ = snapshot(folder/f"s.{step}.h5", xyz, paired, step, args.outlet, dt)
        trace.append(profile(fields["pressure"], xyz))
    if args.legacy:
        reference(args.legacy, folder, xyz, args.steps, args.stencil)
        trace.append(compare(folder/"old.json", xyz, fields, args.steps, args.stencil))
    z = xyz[..., 2].mean((1, 2))
    np.savetxt(folder/"profiles.txt", np.column_stack([.5*(z[:-1]+z[1:]), *trace]),
               header="mean z, outlet-relative section pressures, optional legacy last")


if __name__ == "__main__":
    main()
