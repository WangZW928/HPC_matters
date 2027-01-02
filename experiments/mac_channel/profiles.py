"""Reconstruct the three plane means, variances and shear from channel180 snapshots."""
import argparse
import hashlib
from pathlib import Path
import sys

import h5py
import numpy as np

from prepare import laminar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from field_checks import check_sums, checksum

DNS = {"mean": "a020248f04de754fa85ec6e22a94e0e57cfcb920fede39147dcb8aee420f2a65",
       "vel_fluc": "b27326b6e8638f741287f32f366b6f583c4ecb887578a36f3e27be36e9efacdf"}
NU = .00035
DT = 1/256
MODELS = {"molecular": "channel180-bulk1-v1", "les": "channel180-cs01-v1",
          "wall": "channel180-cs01-wall-v1"}


def read_dns(path):
    tables = []
    for field, digest in DNS.items():
        data = path/f"LM_Channel_0180_{field}_prof.dat"
        if hashlib.sha256(data.read_bytes()).hexdigest() != digest:
            raise ValueError("wrong DNS profile")
        tables.append(np.loadtxt(data, comments="%"))
    mean, stress = tables
    return mean[:, 0], np.vstack((mean[:, 2], np.sqrt(stress[:, 2:5]).T, -stress[:, 5]))


def wall_drag(u, w, dy):
    # w at cell centers already averages both z faces. Interpolate it
    # to each x face before applying the nonlinear law, then average.
    w = .5*(w+np.roll(w, 1, axis=2))
    speed = np.hypot(u, w)
    distance = .5*dy[None, [0, -1], None]
    viscous = np.sqrt(NU*speed/distance)
    law = ((speed/8.3)**7*NU/distance)**(1/8)
    ut = np.where(np.maximum(law, viscous)*distance > 12*NU, law, viscous)
    return np.divide(ut**2*u, speed, out=np.zeros_like(u), where=speed > 1e-11).mean()


def sample(file, step, axes, experiment):
    dx, dy, dz = (np.diff(a) for a in axes)
    shape = (len(dz), len(dy), len(dx))
    volume = dz[:, None, None]*dy[None, :, None]*dx[None, None, :]
    with h5py.File(file) as f:
        def field(key, size):
            a = f[key][:]
            if a.shape != size or a.dtype != np.float64 or not np.isfinite(a).all():
                raise ValueError((file, key))
            return a
        for axis, key in zip(axes, "xyz"):
            np.testing.assert_array_equal(field(key+"_nodes", axis.shape), axis)
        np.testing.assert_array_equal(field("clock", (4,)), [step, step*DT, DT, (step-.5)*DT])
        meta = [token.decode("ascii") for token in bytes(f["metadata"][:]).split()]
        if meta[:5] != ["avwis-midpoint-v1", "snapshot", "kji", "SI", "pressure-midpoint-mean-zero"]:
            raise ValueError("wrong channel metadata")
        values = {}
        for token in meta[5:]:
            key, value = token.split("=", 1)
            values.setdefault(key, []).append(value)
        if values.pop("grid", None) != ["xyz"]:
            raise ValueError("wrong channel grid")
        if values.get("experiment", []) != ([experiment] if experiment else []):
            raise ValueError("different channel control or closure")
        expected = dict(n=list(shape[::-1]), axis=[0, 1, 2], periodic=[1, 0, 1], nu=[NU], dt=[DT],
                        user_source=[0], force=[0]*3, rate=[0]*3, bc=[0, 0, 1, 1, 0, 0],
                        u=[0]*18, parabolic=[0]*6, pressure=[0]*6)
        for key, ref in expected.items():
            if [float.fromhex(x) if "p" in x else float(x) for x in values.get(key, [])] != ref:
                raise ValueError((file, key))
        totals = [checksum(field("pressure", shape), step)]
        net = np.zeros(shape)
        moments = []
        for d, name in enumerate("xyz"):
            axis = 2-d
            size = list(shape)
            size[axis] += int(d == 1)
            q = field("q"+name, tuple(size))
            totals.append(checksum(q, step))
            if d == 1:
                if np.any(q[:, [0, -1], :]):
                    raise ValueError("nonzero wall flux")
                lo, hi = q[:, :-1], q[:, 1:]
            else:
                lo, hi = q, np.roll(q, -1, axis=axis)
            if d == 0:
                np.testing.assert_allclose(q.sum((0, 1))/(2*3*np.pi), 1, atol=1e-11, rtol=0.)
            net += hi-lo
            area = volume/[dx[None, None, :], dy[None, :, None], dz[:, None, None]][d]
            v = field("uvw"[d], shape)
            np.testing.assert_allclose((lo+hi)*.5/area, v, atol=2e-14, rtol=2e-14)
            moments.extend((v.mean((0, 2)), (v*v).mean((0, 2))))
            if d == 0:
                u = v
                if experiment == MODELS["wall"]:
                    face_u = q[:, [0, -1]]/area[:, [0, -1]]
            if d == 1:
                uv = (u*v).mean((0, 2))
        check_sums(f, totals)
        divergence = np.max(np.abs(net/volume))
        if not divergence <= 5e-11:
            raise ValueError(("divergence", divergence))
    moments.append(uv)
    print("step", step, "Ub", moments[0]@dy/2, "max div", divergence)
    tau = wall_drag(face_u, v[:, [0, -1]], dy) if experiment == MODELS["wall"] else None
    return np.stack(moments), tau


def audit(path, axes, steps, interval, dns=None, blocks=1, start=0, legacy=False, model="molecular"):
    if not (steps >= interval > 0 and steps % interval == 0):
        raise ValueError("expected equally spaced samples")
    x, y, z = axes
    for a, length in ((x, 8*np.pi), (z, 3*np.pi)):
        np.testing.assert_allclose(a, np.linspace(0., length, len(a)), atol=1e-14, rtol=0.)
    if len(y) < 5 or len(y) % 2 == 0 or y[0] != 0. or not np.all(np.diff(y) > 0.):
        raise ValueError("expected an even number of wall-normal cells")
    np.testing.assert_allclose(y+y[::-1], 2., atol=1e-14, rtol=0.)
    if start < 0 or start >= steps or start % interval or blocks < 1 or (steps-start)//interval % blocks:
        raise ValueError("expected equal nonempty time blocks")
    if legacy and model != "molecular":
        raise ValueError("untagged snapshots require the original molecular experiment")
    tag = None if legacy else MODELS[model]
    rows, drag = zip(*(sample(path/f"s.{step}.h5", step, axes, tag)
                       for step in range(start+interval, steps+1, interval)))
    if dns is None:
        for row in rows:
            expected = laminar()[1][0, 0, :, 0]
            np.testing.assert_allclose(row[0], expected, atol=2e-12, rtol=0.)
            np.testing.assert_allclose(row[1], expected**2, atol=5e-12, rtol=0.)
            np.testing.assert_allclose(row[2:], 0., atol=2e-12, rtol=0.)
        return
    reference = read_dns(dns)
    windows = []
    if blocks > 1:
        for i, block in enumerate(np.split(np.stack(rows), blocks)):
            last = start+(i+1)*len(block)*interval
            print("block ending", last)
            lo = i*len(block)
            windows.append([last, *compare(y, block, reference, drag[lo:lo+len(block)])])
        spread = np.std(np.array(windows)[:, 1:], axis=0, ddof=1)
        print("block standard deviations (Re_tau and five profile errors)", spread)
    print("whole window", start, steps)
    total = compare(y, rows, reference, drag, path/"profiles.txt")
    if blocks == 1:
        windows.append([steps, *total])
    np.savetxt(path/"blocks.txt", windows,
               header=f"start={start} interval={interval}\nend Re_tau relative errors U+ u v w -uv")


def compare(y, rows, reference, drag, output=None):
    dy = np.diff(y)
    half = len(dy)//2
    y = .5*(y[1:]+y[:-1])[:half]
    mean = np.mean(rows, axis=0)
    sign = np.array([1, 1, -1, 1, 1, 1, -1])[:, None]
    folded = .5*(mean[:, :half]+sign*mean[:, half:][:, ::-1])
    u, v, w = folded[:6:2]
    variance = folded[1:6:2]-folded[:6:2]**2
    if np.min(variance) < -1e-13:
        raise ValueError("negative variance")
    a, b = y[:2]
    tau = NU*(b*u[0]/a-a*u[1]/b)/(b-a) if drag[0] is None else np.mean(drag)
    if not tau > 0:
        raise ValueError("nonpositive mean wall shear")
    print("samples", len(rows), "tau", tau, "Re_tau", np.sqrt(tau)/NU)
    ref_y, profiles = reference
    mask = y <= ref_y[-1]
    target = np.stack([np.interp(y[mask], ref_y, row) for row in profiles])
    utau = np.sqrt(tau)
    measured = np.vstack((u/utau, np.sqrt(np.maximum(0., variance))/utau,
                          (u*v-folded[-1])/tau))[:, mask]
    weight = dy[:half][mask]
    error = np.sqrt(((measured-target)**2@weight)/(target**2@weight))
    print("dy-weighted relative L2 (U+, rms u v w, -uv+)", error)
    if not np.isfinite(error).all():
        raise ValueError("nonfinite profile statistic")
    if output:
        np.savetxt(output, np.column_stack((y[mask], measured.T, target.T)),
                   header="y; U+, rms u v w, -uv+; then corresponding DNS values")
    return utau/NU, *error


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--dns", type=Path)
    cli.add_argument("--steps", type=int, required=True)
    cli.add_argument("--interval", type=int, required=True)
    cli.add_argument("--start", type=int, default=0, help="exclude samples through this step")
    cli.add_argument("--blocks", type=int, default=1)
    cli.add_argument("--legacy", action="store_true", help="untagged molecular experiment only")
    cli.add_argument("--model", choices=MODELS, default="molecular")
    args = cli.parse_args()
    nodes = np.loadtxt(args.path/"axes")
    sizes = nodes[0].astype(int)
    xyz = [group[:, i] for i, group in enumerate(np.split(nodes[1:], sizes.cumsum()[:-1]))]
    audit(args.path, xyz, args.steps, args.interval, args.dns, args.blocks, args.start, args.legacy,
          args.model)
