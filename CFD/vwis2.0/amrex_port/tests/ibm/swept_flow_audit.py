"""Measure local swept-volume defects on accepted 3-D IBM cylinder fluxes.

The solver projects full Cartesian faces on a binary mask. Reweight its
checkpoint rates with geometric openings only for this diagnostic. The
checkpoint does not contain a time integral of the open-face velocity.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

from cylinder_audit import CASES, H, NX, NY, NZ, PERIOD, SPAN, polygon_mask, rows, run
from load_audit import require
from mask_threshold import first_transition
from regular_translation_restart import field
from swept_cylinder import columns, solid_areas, swept_flux
from swept_projection import weights
from transition_audit import verify_motion


V = H**3
A = H**2
OMEGA = math.tau/PERIOD
EPS = 1.e-7
AXES = "xyz"
SHAPE = (NZ, NY, NX)
PHASES = ("before", "turn", "return")


def peak(a):
    return float(np.max(np.abs(a), initial=0.))


def plane(points):
    mask = np.zeros((NY, NX), dtype=bool)
    for i, j in points:
        mask[j, i] = True
    return np.broadcast_to(mask, SHAPE)


def net(faces):
    """Outward flux. Input axis order x,y,z with each field in k,j,i order."""
    return sum(np.diff(q, axis=2-d) for d, q in enumerate(faces))


def active(solid):
    """Pairs of cell centers coupled by the production pressure correction."""
    for d in range(3):
        pads = [(0, 0)]*3
        pads[2-d] = (1, 1)
        fluid = np.pad(~solid, pads, mode="wrap" if d == 2 else "edge")
        yield np.take(fluid, range(fluid.shape[2-d]-1), axis=2-d) & \
              np.take(fluid, range(1, fluid.shape[2-d]), axis=2-d)


def openings(polys, shift):
    # A single translated polygon determines all sections. Its area
    # fraction in a cell equals the blocked fraction on each z face.
    xy = weights(polys, shift, shift)
    x, y, z = np.ones((NY, NX+1)), np.ones((NY+1, NX)), np.ones((NY, NX))
    split = NY*(NX-1)
    x[:, 1:-1] = xy[:split].reshape(NY, NX-1)
    y[1:-1] = xy[split:].reshape(NY-1, NX)
    for (i, j), blocked in solid_areas(polys, shift).items():
        z[j, i] -= blocked/A
    return x, y, z


def quadrature(polys, amplitude, t0, t1, order):
    # Split each monotonic piece of the sinusoid where a clipped-column
    # vertex reaches a horizontal grid face. This includes intersections
    # with the column walls and hence all changes in vertical openings.
    a, b = (math.pi/2 if abs(t-PERIOD/4) < 1.e-15 else OMEGA*t for t in (t0, t1))
    require(0 < a < b < math.pi and not a < math.pi/2 < b, "must split at reversal")
    points = {a, b}
    for poly in polys.values():
        for _, y in poly:
            for j in range(NY+1):
                ratio = (j*H-2-y)/amplitude
                if 0 < ratio < 1:
                    theta = math.asin(ratio)
                    if a >= math.pi/2:
                        theta = math.pi-theta
                    if a < theta < b:
                        points.add(theta)
    nodes, coefficients = np.polynomial.legendre.leggauss(order)
    mean = [np.zeros_like(s) for s in openings(polys, 0.)]
    last = [np.zeros_like(s) for s in mean]
    rigid = np.zeros_like(mean[1])
    cuts = sorted(points)
    for low, high in zip(cuts, cuts[1:]):
        half = (high-low)/2
        for xi, weight in zip(nodes, coefficients):
            theta = (low+high)/2+xi*half
            alpha = openings(polys, amplitude*math.sin(theta))
            for d, frac in enumerate(alpha):
                contribution = weight*half/(b-a)*frac
                mean[d] += contribution
                last[d] += contribution*((theta-a)/(b-a))
            rigid += weight*half*amplitude*math.cos(theta)*A*alpha[1]
    return mean, last, rigid


def geometry(polys, amplitude, old, new):
    s0, s1 = old["position_y"], new["position_y"]
    begin, end = openings(polys, s0), openings(polys, s1)
    delta = np.broadcast_to((end[2]-begin[2])*V, SHAPE)
    # Independent signed area swept by each y face. No wall-time
    # discretization or velocity quadrature enters this volume integral.
    swept = np.full_like(end[1], A*(s1-s0))
    for i, poly in polys.items():
        for j in range(NY+1):
            swept[j, i] = H*swept_flux(poly, -2+j*H, s0, s1)
    rigid = [np.zeros_like(end[0]), swept, np.zeros_like(end[2])]
    gcl = delta+np.diff(swept, axis=0)
    require(peak(gcl)/V < 1.e-12 and abs(delta.sum()) < 1.e-13, "swept geometry does not close")
    args = polys, amplitude, old["time"], new["time"]
    mean, last, check_sweep = quadrature(*args, 8)
    coarse, other, _ = quadrature(*args, 4)
    error = max(peak(a-b) for a, b in zip(mean+last, coarse+other))
    require(error < 1.e-12 and peak(check_sweep-swept)/V < 1.e-12, "unresolved aperture quadrature")
    return begin, end, mean, last, rigid, delta, gcl, error


def read_state(work, n, row):
    chk = work/f"{n}.chk"
    q = [field(chk, "F"+d)[0] for d in AXES]
    plot = field(work/f"{n}.plt"/f"plt{n:05d}"/"Level_0", "Cell")
    solid, forced = polygon_mask(row["position_y"])
    mask = plane(solid)
    require(np.array_equal(plot[4], 3*mask+plane(forced)), "plot mask and polygon centers differ")
    div = net(q)/V
    require(peak(div-plot[5]) < 1.e-12 and peak(div[~mask]) < 1.01e-10 and
            abs(peak(div[~mask])-row["divergence"]) < 1.e-12, "invalid accepted full-face divergence")
    require(abs(q[0][:, :, 0].sum()-row["inlet_flux"]) < 1.e-12 and
            abs(q[0][:, :, -1].sum()-row["outlet_flux"]) < 1.e-12, "boundary flux mismatch")
    wall = (0., A*row["velocity_y"], 0.)
    relative = [v-speed for v, speed in zip(q, wall)]
    fluid = list(active(mask))
    for d in range(3):
        require(peak(relative[d][~fluid[d]]) < 1.e-14, "nonzero relative flux on a blocked face")
    return dict(q=q, relative=relative, mask=mask, fluid=fluid, row=row)


def metrics(values, dt):
    magnitude = np.abs(values)
    return dict(count=int(values.size), signed_volume=float(values.sum()), l1_volume=float(magnitude.sum()),
                l1_rate=float(magnitude.sum()/dt), max_fraction=peak(values)/V,
                max_rate=peak(values)/(dt*V))


def summarize(residuals, regions, dt):
    return {name: {region: metrics(r[mask], dt) for region, mask in regions.items()}
            for name, r in residuals.items()}


def interval(work, phase, n, polys, amplitude, old, new, regions):
    a, b = old["row"], new["row"]
    dt = b["time"]-a["time"]
    begin, end, mean, last, rigid, delta, gcl, error = geometry(polys, amplitude, a, b)
    switched = old["mask"] ^ new["mask"]
    binary = V*(old["mask"].astype(float)-new["mask"])
    # Relative endpoint and linear-in-time reconstructions share the exact
    # swept part. No interpolated pressure or fitted correction is applied.
    rel, linear, absolute = [], [], []
    links = []
    archive = dict(old_solid=old["mask"], new_solid=new["mask"], delta_volume=delta)
    for d, axis in enumerate(AXES):
        r0, r1 = old["relative"][d], new["relative"][d]
        rel.append(dt*mean[d]*r1)
        linear.append(dt*((mean[d]-last[d])*r0+last[d]*r1))
        absolute.append(dt*mean[d]*new["q"][d])
        change = old["fluid"][d] ^ new["fluid"][d]
        if d == 2:
            change[-1] = False  # Count the periodic seam once.
        opening = change & new["fluid"][d]
        closing = change & old["fluid"][d]
        links.append(dict(axis=axis, opened=int(opening.sum()), closed=int(closing.sum()),
                          new_relative_rate=peak(r1[opening]), old_relative_rate=peak(r0[closing]),
                          aperture_change=peak(end[d]-begin[d])))
        # Apertures and rigid integrals are independent of k. Fluxes
        # retain every k plane, including the distinct z seam copy.
        for key, values in (("old_open", begin), ("new_open", end), ("mean_open", mean),
                            ("last_weight", last), ("rigid_volume", rigid),
                            ("old_rate", old["q"]), ("new_rate", new["q"])):
            archive[key+"_"+axis] = values[d]
    full = dt*net(new["q"])
    residuals = dict(full=full, gcl=gcl, binary=gcl+binary-delta, geometry=delta,
                     endpoint=delta+net(absolute), relative=gcl+net(rel), linear=gcl+net(linear))
    residuals["wall_time"] = residuals["endpoint"]-residuals["relative"]
    residuals["relative_time"] = residuals["relative"]-residuals["linear"]
    wet = ((begin[2] > 1.e-12) | (end[2] > 1.e-12))
    cut = wet & ((begin[2] < 1-1.e-12) | (end[2] < 1-1.e-12))
    bulk = (begin[2] > 1-1.e-12) & (end[2] > 1-1.e-12)
    local = dict(regions, cut=np.broadcast_to(cut, SHAPE), bulk=np.broadcast_to(bulk, SHAPE),
                 wet_masked=new["mask"] & wet, switched=switched)
    for name in ("endpoint", "relative", "linear"):
        require(peak(residuals[name][local["bulk"]])/(dt*V) < 1.1e-10, f"{name}: bulk imbalance")
    require(abs(residuals["endpoint"].sum()-full.sum()) < 1.e-13 and
            abs(residuals["relative"].sum()-full.sum()) < 1.e-13, "nonconservative face assembly")
    if switched.any():
        require(np.array_equal(switched, regions["focus"]) and peak(residuals["binary"])/V > .99 and
                sum(r["opened"]+r["closed"] for r in links[:2]) == 16, "wrong switching geometry")
    else:
        require(peak(residuals["binary"])/V < .01, "unexpected binary mask jump")
    np.savez_compressed(work/(phase+".npz"), **archive, **residuals)
    summary = dict(phase=phase, step=n, start=a["position_y"], end=b["position_y"],
                   speed=b["velocity_y"], dt=dt, pressure_force_y=b["pressure_force_y"],
                   viscous_force_y=b["viscous_force_y"], aperture_quadrature_error=error,
                   links=links, residuals=summarize(residuals, local, dt))
    return summary, residuals, mean, new["relative"]


def run_branch(command, folder, steps, polygons, amplitude, regions, high, extra=()):
    turn = steps//4
    folder.mkdir()
    options = [str(CASES/"oscillating_cylinder.in"), "ibm.surface=../cylinder.ucd",
               f"ibm.dt={PERIOD/steps}", f"ibm.motion_amplitude=0 {amplitude} 0"]
    history, states = [], []
    for n in range(turn-2, turn+2):
        args = [f"ibm.steps={n}", f"ibm.output={n}.csv", f"ibm.checkpoint={n}.chk",
                f"ibm.plot_dir={n}.plt", f"ibm.plot_interval={n}"]
        if history:
            args.append(f"ibm.restart={n-1}.chk")
        run(command+options+list(extra)+args, folder, str(n))
        history += rows(folder/f"{n}.csv", require_reaction="ibm.interface_reaction=1" in extra)
        require([r["step"] for r in history] == list(range(n+1)), "incomplete accepted trajectory")
        states.append(read_state(folder, n, history[-1]))
    changes = verify_motion(history, steps, amplitude)
    require([n for n, flag in enumerate(changes) if flag] == ([turn, turn+1] if high else []),
            "unexpected first switch")
    return [interval(folder, phase, turn-1+i, polygons, amplitude, states[i], states[i+1], regions)
            for i, phase in enumerate(PHASES)]


def difference(phase, low, high, regions, writer, check_open=True):
    """Separate the high-minus-low change into aperture and flow contributions."""
    ref, a, wa, ua = low
    test, b, wb, ub = high
    dt = ref["dt"]
    delta = {name: b[name]-v for name, v in a.items()}
    # Symmetric product difference, with no preferred branch.
    delta["opening_term"] = dt*net([.5*(y-x)*(u+v) for x, y, u, v in zip(wa, wb, ua, ub)])
    delta["flow_term"] = dt*net([.5*(x+y)*(v-u) for x, y, u, v in zip(wa, wb, ua, ub)])
    split = delta["relative"]-delta["gcl"]-delta["opening_term"]-delta["flow_term"]
    require(peak(split)/V < 1.e-13, "incomplete high-minus-low balance")
    if check_open and phase == "turn":
        require(max(x["new_relative_rate"] for x in test["links"][:2]) > 1.e-10,
                "missing real flux on the newly coupled faces")
    for k, j, i in np.argwhere(regions["patch"]):
        record = dict(phase=phase, i=i, j=j, k=k, focus=int(regions["focus"][k, j, i]))
        for branch, residuals in (("low", a), ("high", b), ("difference", delta)):
            for name, values in residuals.items():
                record[branch+"_"+name] = values[k, j, i]
        if not writer.fieldnames:
            writer.fieldnames = list(record)
            writer.writeheader()
        writer.writerow(record)
    return dict(phase=phase, step=ref["step"], dt=dt, split_error=peak(split)/V,
                max_aperture_difference=max(peak(y-x) for x, y in zip(wa, wb)),
                delta_pressure_force_y=test["pressure_force_y"]-ref["pressure_force_y"],
                delta_viscous_force_y=test["viscous_force_y"]-ref["viscous_force_y"],
                residuals=summarize(delta, regions, dt))


def compare(coarse, fine):
    require(coarse["steps"] == 64 and fine["steps"] == 128 and
            all(coarse[key] == fine[key] for key in ("threshold", "offset", "shape", "volume")),
            "need a matching 64-step reference")
    ratios = []
    for branch in ("low", "high", "difference"):
        for a, b, phase in zip(coarse[branch], fine[branch], PHASES):
            require(a["phase"] == b["phase"] == phase and abs(2*b["dt"]-a["dt"]) < 1.e-15,
                    "unaligned time intervals")
            for name in ("geometry", "endpoint", "relative", "linear", "wall_time", "relative_time"):
                for region in ("all", "focus", "patch"):
                    x, y = [obj["residuals"][name][region] for obj in (a, b)]
                    row = dict(branch=branch, phase=phase, quantity=name, region=region)
                    for key in ("max_fraction", "max_rate", "l1_volume", "l1_rate"):
                        row[key] = y[key]/x[key] if x[key] else None
                    ratios.append(row)
    return ratios


def audit(args, work, extra=()):
    command = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
    command.append(str(args.exe.resolve()))
    run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "mesh")
    threshold = first_transition()
    focus = plane(polygon_mask(threshold-EPS)[0] ^ polygon_mask(threshold+EPS)[0])
    require(focus.sum() == 2*NZ and SPAN == H*NZ, "unexpected cylinder lattice")
    patch = focus.copy()
    for axis in (1, 2):
        for sign in (-1, 1):
            patch |= np.roll(focus, sign, axis=axis)
    regions = dict(all=np.ones(SHAPE, dtype=bool), focus=focus, patch=patch)
    polys = columns()
    report = dict(steps=args.steps, threshold=threshold, offset=EPS, shape=list(SHAPE), volume=V,
                  command=command, scope="3-D accepted full-face rates, diagnostic aperture reweighting")
    branches = []
    for name, sign in (("low", -1), ("high", 1)):
        data = run_branch(command, work/name, args.steps, polys, threshold+sign*EPS, regions, sign > 0, extra)
        report[name] = [entry[0] for entry in data]
        branches.append(data)
    with (work/"patch.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[])
        report["difference"] = [difference(phase, a, b, regions, writer, check_open=not extra)
                                for phase, a, b in zip(PHASES, *branches)]
    if args.coarse:
        report["fine_over_coarse"] = compare(json.loads(args.coarse.read_text()), report)
    for branch in ("low", "high", "difference"):
        for record in report[branch]:
            r = record["residuals"]
            print(branch, record["phase"], "max rates in patch",
                  {key: r[key]["patch"]["max_rate"] for key in
                   ("full", "gcl", "binary", "endpoint", "relative", "linear")}, flush=True)
    (work/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--steps", type=int, choices=(64, 128), default=64)
    parser.add_argument("--coarse", type=Path, help="64-step summary.json for a 128-step run")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--work", type=Path, help="new directory for reference fields and diagnostics")
    target.add_argument("--work-root", type=Path, help="parent for a temporary CTest directory")
    args = parser.parse_args()
    if args.ranks < 1 or (args.coarse and args.steps != 128):
        parser.error("require positive ranks and use --coarse only with --steps 128")
    if args.work:
        args.work.resolve().mkdir(parents=True)
        audit(args, args.work.resolve())
    else:
        with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as directory:
            audit(args, Path(directory))
