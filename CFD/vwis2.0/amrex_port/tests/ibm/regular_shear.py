"""Attribute stationary cylinder shear differences on identical saved fields.

The grid split is an algebraic identity. The triangle split uses the finer
field at both sample distances. Neither supplies a physical reference force.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

from cylinder_audit import CASES, DT, SIDES, SPAN, RADIUS, check, close, run
from face_cli_audit import read
from load_audit import rms, statistics
from regular_flow_audit import CASE, LOADS, REGULAR
from regular_refinement import LEVELS, inspect

NU = .01
STEPS = (12, 16, 20, 24)
TIMES = [k*DT for k in STEPS]
FITS = ("linear", "quadratic")


def fields(directory, n, step):
    """Read a single-box, single-level AMReX plot in physical (x,y,z) order."""
    root = directory/f"plt{step:05d}"
    lines = (root/"Header").read_text().splitlines()
    check(lines[1:9] == ["6", "u", "v", "w", "p", "ib_tag", "div", "3"] and
          abs(float(lines[9])-step*DT) < 1.e-14 and int(lines[10]) == 0 and int(lines[15]) == step,
          "unexpected plot variables, level or step")
    level = root/"Level_0"
    records = re.findall(r"FabOnDisk:\s+(\S+)\s+(\d+)", (level/"Cell_H").read_text())
    check(len(records) == 1, "need a single-box plot")
    name, offset = records[0]
    shape = (6*n, 4*n, n//2)
    upper = ",".join(str(d-1) for d in shape)
    with (level/name).open("rb") as f:
        f.seek(int(offset))
        header = f.readline().decode("ascii")
        check(header.startswith("FAB ") and "8 7 6 5 4 3 2 1" in header and
              f"((0,0,0) ({upper}) (0,0,0)) 6" in header, "unexpected FAB layout")
        a = np.fromfile(f, dtype="<f8").reshape((6, *shape[::-1])).T
    check(np.isfinite(a).all() and np.isin(a[..., 4], [0, 1, 3]).all(), "invalid plot values")
    return a[..., :3], a[..., 3], a[..., 4]


def clip(poly, level, sign):
    result = []
    for a, b in zip(poly[-1:]+poly[:-1], poly):
        inside = sign*(b[2]-level) >= 0
        if (sign*(a[2]-level) >= 0) != inside:
            result.append(a+(b-a)*((level-a[2])/(b[2]-a[2])))
        if inside:
            result.append(b)
    return result


def surface(path):
    """Independently reproduce clipped triangle quadrature from the input mesh."""
    records = [line.split() for line in path.read_text().splitlines() if line and line[0] != "#"]
    vertices, faces = map(int, records[0][:2])
    points = {int(row[0]): np.array(row[1:4], dtype=float) for row in records[1:1+vertices]}
    samples, normals, weights = [], [], []
    for row in records[1+vertices:1+vertices+faces]:
        poly = [points[int(k)] for k in row[-3:]]
        cross = np.cross(poly[1]-poly[0], poly[2]-poly[0])
        normal = cross/np.linalg.norm(cross)
        poly = clip(clip(poly, 0., 1), SPAN, -1)
        for i in range(1, len(poly)-1):
            t = np.array([poly[0], poly[i], poly[i+1]])
            area = .5*np.linalg.norm(np.cross(t[1]-t[0], t[2]-t[0]))
            for q in t:
                samples.append((3*q+t.sum(axis=0))/6)
                normals.append(normal)
                weights.append(area/3)
    close(sum(weights), 2*RADIUS*SIDES*math.sin(math.pi/SIDES)*SPAN, 1.e-13, "triangle area")
    return np.array(samples), np.array(normals), np.array(weights)


def interpolate(points, u, tags, n):
    scaled = (points+[2., 2., 0.])*n-.5
    base = np.floor(scaled).astype(int)
    fractions = scaled-base
    velocity = np.zeros_like(points)
    forced = np.zeros(len(points))
    for shift in itertools.product((0, 1), repeat=3):
        index = base+shift
        index[:, 2] %= n//2
        weight = np.where(shift, fractions, 1-fractions).prod(axis=1)
        key = tuple(index.T)
        check(not ((tags[key] == 3) & (weight > 0.)).any(), "triangle sampled a solid donor")
        velocity += weight[:, None]*u[key]
        forced += weight*(tags[key] == 1)
    return velocity, forced


def triangles(quad, u, tags, n, sampling_n):
    points, normal, area = quad
    h = abs(normal).sum(axis=1)/sampling_n
    tangential = []
    result = {}
    for j, scale in enumerate((1.5, 2.5)):
        velocity, forced = interpolate(points+(scale*h)[:, None]*normal, u, tags, n)
        tangential.append(velocity-(velocity*normal).sum(axis=1)[:, None]*normal)
        result[f"forced_weight_{j+1}"] = float(np.average(forced, weights=area))
    for fit in FITS:
        a, b = tangential
        derivative = ((1.5*a+2.5*b)/(1.5**2+2.5**2) if fit == "linear" else
                      (2.5/1.5*a-1.5/2.5*b))
        result[fit] = (NU*(area/h) @ derivative).tolist()
    return result


def grid_faces(u, p, tags, n):
    """Decompose the Cartesian traction by normal and donor classification."""
    forced = np.argwhere(tags == 1)
    origin = tuple(forced.T)
    check(np.array_equal(tags, np.roll(tags, 1, axis=2)), "unexpected span variation in tags")
    regular, wall = [], []
    one_sided = []
    for axis in range(2):
        ends = []
        for side in (-1, 1):
            q = forced.copy()
            q[:, axis] += side
            hidden = tags[tuple(q.T)] == 3
            q[hidden] = forced[hidden]
            ends.append(q)
        low, high = ends
        distance = high[:, axis]-low[:, axis]
        one_sided.append(distance == 1)
        scale = np.maximum(distance, 1)[:, None]
        for target, tag in ((regular, 0), (wall, 1)):
            def sample(q):
                at = tuple(q.T)
                return u[at]*(tags[at] == tag)[:, None]
            target.append((sample(high)-sample(low))/scale)

    result = {}
    zeros = u[origin][:, 0] == 0
    result["zero_forced"] = int(zeros.sum())
    result["mean_forced_ux"] = float(u[origin][:, 0].mean())
    result["peak_forced_ux"] = float(abs(u[origin][:, 0]).max())
    result["forced_cells"] = len(forced)
    degree = np.zeros(len(forced), dtype=int)
    for axis, key in enumerate("xy"):
        outward = np.zeros(len(forced), dtype=int)
        face_count = np.zeros(len(forced), dtype=int)
        pressure = 0.
        for side in (-1, 1):
            q = forced.copy()
            q[:, axis] += side
            exposed = tags[tuple(q.T)] == 0
            outward += side*exposed
            face_count += exposed
            pressure -= side*p[tuple(q.T)][exposed].sum()/n**2
        degree += face_count
        count = int(face_count.sum())
        check(count > 0, "missing exposed faces")
        jump = [outward*(v[axis][:, 0]+v[0][:, axis]) for v in (regular, wall)]
        traction = NU/n*(jump[0]+jump[1])
        result[key] = dict(faces=count, area=count/n**2, pressure=float(pressure),
                           one_sided_fraction=float(face_count[one_sided[axis]].sum()/count),
                           zero_forced_fraction=float(face_count[zeros].sum()/count),
                           zero_forced_force_x=float(traction[zeros].sum()),
                           nonzero_forced_force_x=float(traction[~zeros].sum()),
                           regular_jump=float(jump[0].sum()/count),
                           forced_jump=float(jump[1].sum()/count),
                           force_x=float(traction.sum()))
    faces = int(degree.sum())
    result["multi_face_fraction"] = float(degree[degree > 1].sum()/faces)
    result["force_x"] = sum(result[d]["force_x"] for d in "xy")
    result["pressure_x"] = result["x"]["pressure"]
    return result


def split(a, b, n0, n1):
    """Exact symmetric product split of Fx = nu * A * (1/h) * J."""
    result = {}
    for d in "xy":
        lo, hi = a[d], b[d]
        area = .5*(lo["area"]+hi["area"])
        t0, t1 = lo["force_x"]/lo["area"], hi["force_x"]/hi["area"]
        result[d+"_area"] = (hi["area"]-lo["area"])*.5*(t0+t1)
        result[d+"_spacing"] = area*.5*(t0/n0+t1/n1)*(n1-n0)
        for key in ("regular_jump", "forced_jump"):
            result[d+"_"+key] = NU*area*.5*(n0+n1)*(hi[key]-lo[key])
    close(sum(result.values()), b["force_x"]-a["force_x"], 1.e-13, "grid split")
    return {key: result["x_"+key]+result["y_"+key]
            for key in ("area", "spacing", "regular_jump", "forced_jump")}


def diagnostics(directory, n, quad, reference, scheme):
    name = f"{scheme}-d{n}-s24"
    csv_path = directory/(name+".csv")
    inspect(csv_path, n, 24, scheme)
    rows = read(csv_path, 0, 24, True)
    if reference:
        for a, b in zip(rows, read(reference/csv_path.name, 0, 24, True)):
            for key in a:
                if "force" in key or "moment" in key or key in ("Cd", "Cl"):
                    close(a[key], b[key], 1.e-8, name+" reference "+key)
    root = directory/name
    seed, _, mask = fields(root, n, 0)
    forced = mask == 1
    result = {}
    for k in STEPS:
        u, p, tags = fields(root, n, k)
        check(np.array_equal(tags, mask) and np.array_equal(u[forced], seed[forced]),
              "static forced layer changed")
        grid = grid_faces(u, p, tags, n)
        close(grid["zero_forced"], rows[0]["regular_rejected_stencils"], 0., "rejected triangle count")
        close(grid["force_x"], rows[k]["viscous_force_x"], 1.e-12, "Cartesian shear")
        close(grid["pressure_x"], rows[k]["pressure_force_x"], 1.e-12, "Cartesian pressure")
        side = {m: triangles(quad, u, tags, n, m) for m, _ in LEVELS["space"] if m <= n}
        result[k] = {"grid": grid, "triangles": side}
    return result


def comparison(a, b, n0, n1):
    trace = {}
    for k in STEPS:
        first, second = a[k], b[k]
        terms = split(first["grid"], second["grid"], n0, n1)
        terms["grid"] = second["grid"]["force_x"]-first["grid"]["force_x"]
        for fit in FITS:
            coarse = first["triangles"][n0][fit][0]
            common = second["triangles"][n0][fit][0]
            fine = second["triangles"][n1][fit][0]
            terms[fit] = fine-coarse
            terms[fit+"_field"] = common-coarse
            terms[fit+"_offset"] = fine-common
            terms[fit+"_fixed_d8"] = second["triangles"][8][fit][0]-first["triangles"][8][fit][0]
        for key, value in terms.items():
            trace.setdefault(key, []).append(value)
    return {key: {"mean": statistics(TIMES, values)["mean"], "rms": rms(TIMES, values)}
            for key, values in trace.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--exe", type=Path, help="omit to read previously generated plots")
    p.add_argument("--reference", type=Path, help="matched CSV directory from regular_refinement.py")
    p.add_argument("--report", type=Path, help="new output for a repeated audit")
    p.add_argument("--momentum", choices=("legacy_cn", "explicit"), default="legacy_cn")
    args = p.parse_args()
    work = args.work.resolve()
    if args.exe:
        work.mkdir()
        run([sys.executable, "-B", str(CASES/"make_cylinder.py"), "cylinder.ucd"], work, "mesh")
    quad = surface(work/"cylinder.ucd")
    cases, pairs = {}, {}
    for n, steps in LEVELS["space"]:
        name = f"{args.momentum}-d{n}-s{steps}"
        if args.exe:
            run([str(args.exe.resolve()), str(CASE), REGULAR, LOADS, "ibm.regular_start=uniform",
                 "ibm.momentum_scheme="+args.momentum, f"ibm.n_cell={6*n} {4*n} {n//2}",
                 f"ibm.steps={steps}", "ibm.max_grid_size=128", "ibm.plot_interval=4",
                 f"ibm.plot_dir={name}", f"ibm.output={name}.csv"], work, name)
        cases[n] = diagnostics(work, n, quad, args.reference, args.momentum)
    for n0, n1 in ((8, 12), (12, 18)):
        values = comparison(cases[n0], cases[n1], n0, n1)
        pairs[f"{n0}-{n1}"] = values
        print(n0, n1, {k: round(v["mean"], 9) for k, v in values.items()})
    report = dict(status="DIAGNOSTIC_ONLY", momentum=args.momentum, times=TIMES,
                  reference=str(args.reference) if args.reference else None, levels=cases, pairs=pairs)
    with (args.report or work/"shear.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
