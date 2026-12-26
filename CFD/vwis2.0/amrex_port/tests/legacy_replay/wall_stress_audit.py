"""Verify smooth static IBM wall stresses and identify the native residual's state dependence."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from ibm_replay import ADVANCES, H, NATIVE_SIZE, check, digest, write_json
from native_wall_probe import solves


LIMITS = dict(profile=2.e-12, local_derivative=2.e-10, gradient=2.e-10, traction=2.e-12,
              residual=2.e-12, donor=2.e-13)
CELL = (slice(1,-1),)*3


def peak(values):
    check(np.isfinite(values).all(), "nonfinite stress data")
    return float(np.max(np.abs(values), initial=0.))


def field(root, name, n, components=3):
    from taylor_green import read_native
    return read_native(root/f"{name}{n:06d}_0.dat", NATIVE_SIZE, components).astype(float)


def faces(root, prefix, slot):
    return np.array([field(root, "stage-wm-"+prefix+"-"+axis, slot) for axis in "ijk"])


def residual(stresses, tags):
    # Native storage indexes each face by its lower cell in K,J,I arrays.
    # The stress already includes area. The face averaging factor is A/V.
    balance = np.zeros((*tags.shape,3))
    for d, values in enumerate(stresses):
        lower = list(CELL)
        lower[2-d] = slice(None,-2)
        balance += values[CELL]-values[tuple(lower)]
    rhs = np.zeros_like(balance)
    for d in range(3):
        axis = 2-d
        valid = (tags == 0) & (np.roll(tags,-1,axis) == 0)
        if d != 0:
            edge = [slice(None)]*3
            edge[axis] = -1
            valid[tuple(edge)] = False
        q = balance[...,d]
        rhs[...,d] = np.where(valid, .5/H*(q+np.roll(q,-1,axis)), 0.)
    return rhs


def evaluations(root, n, raw, tags):
    result = []
    cache = raw
    for slot in (2*n, 2*n+1):
        base, used = faces(root,"base",slot), faces(root,"used",slot)
        expected = np.where(abs(cache) < 1.e-9, base, cache)
        check(np.array_equal(expected,used), "unexpected component fallback")
        observed = field(root,"stage-wm-rhs",slot)[CELL]
        from_cache = residual(expected-base,tags)
        fresh = residual(np.where(abs(raw) < 1.e-9, base, raw)-base,tags)
        error = peak(observed-from_cache)
        check(error <= LIMITS["residual"], f"wall RHS mismatch {slot}: {error}")
        result.append(dict(evaluation=slot%2, rhs_linf=peak(observed), error=error,
                           cache_effect=peak(from_cache-fresh),
                           changed_components=int(np.count_nonzero((expected != base) & (abs(raw) < 1.e-9)))))
        cache = used
    return result


def samples(root, power, summary):
    meta = json.loads((root/"verification.json").read_text())
    check(meta["status"] == "VERIFIED_WALL_OBSERVATIONS" and meta["absolute_snes_tolerance"] == 5.e-12
          and len(meta["observed_sha256"]) == 60 and meta["solves"] == solves(root),
          "unverified probe")
    for files in (meta["input_sha256"], meta["observed_sha256"]):
        for name, checksum in files.items():
            check(digest(root/name) == checksum, "changed wall trace "+name)
    reynolds = float(meta["controls"]["-ren"])
    check(reynolds in (100.,1000.,10000.), "unsupported Reynolds number")
    points = np.loadtxt(root/"wm-points.dat")
    boundaries = np.loadtxt(root/"wm-faces.dat")
    check(points.shape == (144*ADVANCES,43) and boundaries.shape == (160*ADVANCES,45)
          and np.isfinite(points).all() and np.isfinite(boundaries).all(), "incomplete wall samples")
    data, targets = [], []
    previous = {}
    for n in range(ADVANCES):
        tags = field(root,"nvfield",1,1)[CELL]
        raw = faces(root,"raw",n)
        velocity = field(root,"stage-wm-input",n)
        observed = field(root,"stage-wm-output",n)
        nut = field(root,"stage-wm-nut",n,1)
        current = {}
        differences = []
        for point in points[points[:,0] == n]:
            key = tuple(point[1:4].astype(int))
            cell = key[::-1]
            check(key not in current and tags[tuple(x-1 for x in cell)] == 1 and point[5] == int(power)
                  and point[6] == 1./reynolds and not point[13:16].any(), "incorrect stationary forcing point")
            if not power:
                check(point[9] == (previous[key] if n else 0.), "incorrect incoming friction velocity")
            donors = tuple(point[31:40].reshape(3,3).astype(int).T[::-1])
            weights = point[40:43]
            check(abs(weights.sum()-1.) <= LIMITS["donor"], "incorrect donor weights")
            differences += [peak(weights @ velocity[donors]-point[16:19]),
                            peak(velocity[cell]-point[19:22]),
                            abs(float(weights @ nut[donors])-point[25])]
            # CalculateVisc updates lUcat in the native linked-list order.
            velocity[cell] = point[28:31]
            current[key] = point
        check(len(current) == 144 and peak((velocity-observed)[CELL]) == 0.,
              "unexpected local wall velocity writes")
        check(max(differences) <= LIMITS["donor"], "image donor mismatch "+str(max(differences)))
        previous = {key: p[26] for key,p in current.items()}
        expected = set()
        for i,j,k in current:
            for d in range(3):
                for sign in (-1,1):
                    other = np.array([i,j,k])
                    other[d] += sign
                    other[0] = 1+(other[0]-1)%4
                    if tags[tuple(other[::-1]-1)] == 0:
                        left = [i,j,k]
                        left[d] -= int(sign < 0)
                        expected.add((*left,d))
        count = 0
        for face in boundaries[boundaries[:,0] == n]:
            key = tuple(face[1:4].astype(int))
            p = current[key]
            i,j,k,d = map(int,face[4:8])
            check((i,j,k,d) in expected, "missing or repeated wall face")
            expected.remove((i,j,k,d))
            regular = list(key)
            regular[d] += 1 if (i,j,k) == key else -1
            check(face[8] == nut[tuple(regular[::-1])], "wrong eddy viscosity")
            check(np.array_equal(face[27:36].reshape(3,3),H*np.eye(3)), "non-Cartesian face")
            data.append(np.r_[p[5:13],p[16:19],p[22:25],d,H,face[8],face[9:18]])
            targets.append(np.r_[p[26:31],face[18:27],face[36:45]/H,raw[d,k,j,i]])
            count += 1
        check(count == 160 and not expected, "missing interface faces")
        summary.append(dict(ti=n, points=len(current), faces=count, donor_error=max(differences),
                            residuals=evaluations(root,n,raw,tags)))
    return np.array(data),np.array(targets)


def native_profiles(source, directory, cxx):
    # Direct original routines including the two outer branches that the
    # Re=100 cylinder alone cannot exercise. Only the owning class is stubbed.
    code = (source/"WallModel.C").read_text()
    methods = code[code.index("void WallModel::wallmodel_s("):
                   code.index("PetscErrorCode WallModel::ReadFromInput()")]
    unit = r"""
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
using namespace std;
using PetscInt = int;
using PetscReal = double;
struct Cmpnts { double x, y, z; };
struct WallModel {
  double d_dh1_wm = .001, d_dhratio_wm = 1.05;
  int d_num_innergrid = 0;
""" + methods.replace("WallModel::","") + r"""
};
int main() {
    WallModel model;
    int power;
    double nu,sb,sc,previous;
    while (cin >> power >> nu >> sb >> sc >> previous) {
        Cmpnts normal{},uc{},grad{},ub{},ua{};
        for (auto p : {&normal,&uc,&grad}) cin >> p->x >> p->y >> p->z;
        double ustar=previous, tau=0, eddy=0;
        if (power) model.wallmodel_s(nu,sb,sc,uc,&ub,ua,1,0,normal.x,normal.y,normal.z,
                                     &tau,&ustar,grad.x,grad.y,grad.z,&eddy,.002);
        else model.wallmodel_0424(0,&ustar,grad.x,grad.y,grad.z,nu,sb,sc,&ub,uc,ua,
                                   normal.x,normal.y,normal.z,0);
        cout << setprecision(17) << ustar << ' ' << ustar*ustar << ' '
             << ub.x << ' ' << ub.y << ' ' << ub.z << '\n';
    }
}
"""
    cpp = directory/"original.cpp"
    cpp.write_text(unit)
    exe = directory/"original"
    subprocess.run([cxx,"-std=gnu++17","-O0",str(cpp),"-o",str(exe)],check=True)
    tests = []
    for power in (0,1):
        for nu,prior in ((.01,0.), (.001,0.), (.0001,.05), (.0001,.001)):
            for grad in (-.1,.2):
                tests.append([power,nu,.027,.19,prior,.6,.8,0.,.8,-.6,.02,grad,-grad,.02])
    stream = "".join(" ".join(map(str,x))+"\n" for x in tests)
    output = subprocess.run([str(exe)], input=stream, text=True, capture_output=True, check=True)
    rows = np.array([x+[1,H,0.]+[0.]*9 for x in tests])
    return rows,np.array([list(map(float,r.split())) for r in output.stdout.splitlines()])


def execute(command, work, rows):
    src, dst = work/"in.bin", work/"out.bin"
    check(rows.shape[1] == 26, "unexpected wall input width")
    np.ascontiguousarray(rows,dtype=np.float64).tofile(src)
    subprocess.run(command+[str(src),str(dst)],check=True,timeout=150)
    result = np.fromfile(dst,dtype=np.float64).reshape((len(rows),28))
    check((result[:,0] == 1.).all() and np.isfinite(result).all(), "invalid kernel result")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","probe","work","exe"):
        parser.add_argument("--"+name, required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    check(args.ranks >= 1 and args.probe not in args.work.parents, "invalid audit configuration")
    command = ([] if args.ranks == 1 else ["mpiexec","-n",str(args.ranks)])+[str(args.exe)]
    args.work.mkdir(parents=True)
    report = dict(status="INCOMPLETE", limits=LIMITS, cases={}, source=digest(args.source/"WallModel.C"),
                  scope="Stationary, smooth, finite-Re, prescribed samples and input gradients")
    try:
        with tempfile.TemporaryDirectory(dir=args.work) as temp:
            work = Path(temp)
            rows, targets = native_profiles(args.source,work,args.cxx)
            values = execute(command,work,rows)
            report["synthetic_error"] = peak(values[:,2:7]-targets)
            check(report["synthetic_error"] <= LIMITS["profile"] and set(values[:,1]) == {0.,1.},
                  "manufactured profiles failed")
            for name in ("wm","power"):
                case = report["cases"][name] = dict(steps=[])
                rows, targets = samples(args.probe/name,name == "power",case["steps"])
                values = execute(command,work,rows)
                delta = values[:,2:]-targets
                case["reynolds"] = 1./rows[0,1]
                check((rows[:,1] == rows[0,1]).all(), "viscosity changed")
                case["outer_faces"] = int(values[:,1].sum())
                if case["reynolds"] == 10000:
                    check(case["outer_faces"] > 0, "expected actual outer-layer samples")
                for key,a,b in (("profile",0,5),("local_derivative",5,14),("gradient",14,23),("traction",23,26)):
                    case[key] = peak(delta[:,a:b])
                    check(case[key] <= LIMITS[key], f"{name} {key} error {case[key]}")
                case["cache_effect"] = max(s["residuals"][1]["cache_effect"] for s in case["steps"])
                print(name, "traction", case["traction"], "native cache effect", case["cache_effect"])
            check(report["cases"]["wm"]["reynolds"] == report["cases"]["power"]["reynolds"],
                  "mismatched Reynolds numbers")
            report["status"] = "MATCHED_WALL_STRESS_SAMPLES"
            print(report["status"])
    finally:
        write_json(args.work/"report.json", report)


if __name__ == "__main__":
    main()
