"""Run the physical channel, time refinement, and optional legacy comparison."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from channel import geometry, inputs, read, run


def pressure(p):
    return p - p.mean()


def norm(a):
    return np.sqrt(np.mean(a*a))


def sample(fields, volume):
    x, y, z = (fields[k] for k in ("qx", "qy", "qz"))
    net = np.roll(x, -1, 2)-x + np.diff(y, axis=1) + np.roll(z, -1, 0)-z
    if np.any(y[:, (0, -1), :] != 0) or not np.max(abs(net/volume)) <= 5.e-11:
        raise ValueError("wall or local continuity")
    if np.ptp(x.sum(axis=(0, 1))) > 5.e-11 or not abs(fields["pressure"].mean()) < 5.e-12:
        raise ValueError("section flow or pressure gauge")
    u = np.stack([fields[c] for c in "uvw"])
    return dict(velocity=u, flux=np.concatenate([q.ravel() for q in (x, y, z)]),
                pressure=pressure(fields["pressure"]))


def wall_drag(u, y):
    # The channel walls are planar. Independent quadratic derivative towards the fluid.
    def side(w, d):
        a, b = d[:, 0], d[:, 1]
        return ((b*w[:, 0]/a-a*w[:, 1]/b)/(b-a)).mean()
    return .01*(side(u, y) + side(u[:, ::-1], 1-y[:, ::-1]))


def advance(cmd, folder, method, n, count, ranks):
    file, nodes = inputs(folder, n, max(4, n//2))
    center, volume = geometry(nodes)
    prefix = folder/"flow"
    dt = .04/count
    rows = run(cmd, file, count, dt, prefix, method, interval=1)
    if len(rows) != count or any(int(r["ranks"]) != ranks for r in rows):
        raise ValueError("incomplete time history or wrong MPI size")
    impulse = drag = 0.
    samples = []
    for i in range(1, count+1):
        fields = read(prefix, i, dt)
        state = sample(fields, volume)
        new_drag = wall_drag(fields["u"], center[..., 1])
        impulse += .5*dt*(drag + new_drag)
        drag = new_drag
        if -1 <= i-count//2 <= 2:
            samples.append(state["pressure"])
    # Interpolate staggered pressure at t=.02 with O(dt^4) sampling error.
    a, b, c, d = samples
    mid = (9*(b+c)-(a+d))/16
    velocity = state["velocity"]
    flow = (volume*fields["u"]).sum()
    energy = .5*(volume*velocity**2).sum()
    balance = flow + impulse - .01*.04
    if not (0 < flow < .01*.04 and 0 < energy < .5*(.01*.04)**2 and drag > 0):
        raise ValueError((flow, energy, drag))
    if not abs(balance) <= 1.e-4*.01*.04:
        raise ValueError(("impulse defect", balance))
    print("channel", method, n, count, "flow", flow, "energy", energy, "impulse defect",
          balance, "p_rms", norm(mid), flush=True)
    # Compare pressures at the same physical instant, not the last staggered sample.
    state["pressure"] = mid
    return state, fields, flow, balance


def legacy(exe, original, folder, fields):
    folder.mkdir()
    subprocess.run([exe, original, "avwis.field_file=ref.csv"], cwd=folder,
                   check=True, timeout=240)
    r = json.loads((folder/"flow.json").read_text())
    if (r["status"] != "COMPLETED" or r["mapping"] != "warped_periodic_channel"
            or r["initial_condition"] != "zero" or r["time_scheme"] != "coupled_cn"
            or r["steps"] != 4 or r["dt"] != .01 or r["viscosity"] != .01
            or r["body_force"] != [.01, 0, 0] or r["n_cell"] != [6]*3):
        raise ValueError(r)
    a = np.loadtxt(folder/"ref.csv", skiprows=1, delimiter=",").reshape(6, 6, 6, 12)
    k, j, i = np.indices((6,)*3)
    if (abs(r["series"][-1]["pressure_time"]-.035) > 1.e-15
            or not np.isfinite(a).all() or r["series"][-1]["step"] != 4):
        raise ValueError("legacy fields or time")
    if not np.array_equal(a[..., :3], np.stack((i, j, k), axis=-1)):
        raise ValueError("legacy indexing")
    for c, key in enumerate(("qx", "qy", "qz", "u", "v", "w", "pressure"), 3):
        left, right = a[..., c], fields[key]
        if key == "qy":
            left = np.concatenate([left, a[:, -1:, :, 11]], axis=1)
        if key == "pressure":
            left, right = pressure(left), pressure(right)
        delta = np.max(abs(left-right))
        print("legacy", key, "rms", norm(left-right), "max", delta)
        # Gross mismatch guard in physical units, not a claim of scheme equivalence.
        if not delta < 0.01*(.01 if key == "pressure" else .01*.04/(36 if key[0] == "q" else 1)):
            raise ValueError(("legacy comparison", key, delta))


def spatial(cmd, folder, method, ranks):
    # Integrate the transient no-slip start-up solution across the channel.
    m = np.arange(1, 512, 2)*np.pi
    exact = 1/12 - 8*np.sum(np.exp(-.01*.04*m**2)/m**4)
    last = last_section = np.inf
    for n in (6, 12, 24, 48, 96):
        file, xyz = inputs(folder/f"mesh{n}", n, max(4, n//2))
        center, volume = geometry(xyz)
        prefix = file.parent/"final"
        rows = run(cmd, file, 32, .04/32, prefix, method)
        if len(rows) != 32 or any(int(r["ranks"]) != ranks for r in rows):
            raise ValueError("mesh history")
        fields = read(prefix, 32, .04/32)
        sample(fields, volume)
        y = center[..., 1]
        u = .5*y*(1-y)
        for k in m[:65]:
            u -= 4*np.exp(-.01*.04*k*k)*np.sin(k*y)/k**3
        rms = np.sqrt(np.sum(volume*((fields["u"]-u)**2+fields["v"]**2+fields["w"]**2)))
        error = abs(np.sum(volume*fields["u"])-exact)
        section = np.max(abs(fields["qx"].sum(axis=(0, 1))-exact))
        print("mesh", n, "bulk error", error, "section error", section, "velocity rms error", rms,
              "pressure rms", norm(pressure(fields["pressure"])), "reference", exact, flush=True)
        if not error < last:
            raise ValueError(("bulk error", n, error, last))
        if not section < last_section:
            raise ValueError(("section flow error", n, section, last_section))
        last, last_section = error, section


def audit(cmd, folder, method, ranks, reference=None):
    states = []
    for steps in (4, 8, 16, 32):
        state, fields, flow, budget = advance(cmd, folder/str(steps), method, 6, steps, ranks)
        if steps == 4 and reference:
            legacy(*reference, folder/"old", fields)
        states.append(state)
    for field in states[0]:
        diff = [norm(a[field]-b[field]) for a, b in zip(states, states[1:])]
        orders = [math.log2(a/b) for a, b in zip(diff, diff[1:])]
        print("time", field, diff, orders, flush=True)
        if not all(math.isfinite(v) and v >= 1.8 for v in orders):
            raise ValueError((field, orders))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--legacy", nargs=2, type=Path, metavar=("DRIVER", "INPUT"))
    cli.add_argument("--space", action="store_true")
    cli.add_argument("--method", default="midpoint")
    cli.add_argument("--ranks", type=int, default=1)
    cli.add_argument("folder", type=Path)
    cli.add_argument("cmd", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    if args.smoke:
        with tempfile.TemporaryDirectory(dir=args.folder) as tmp:
            advance(args.cmd, Path(tmp), args.method, 6, 4, args.ranks)
        raise SystemExit(0)
    audit(args.cmd, args.folder, args.method, args.ranks,
          [p.resolve() for p in args.legacy] if args.legacy else None)
    if args.space:
        spatial(args.cmd, args.folder, args.method, args.ranks)
