"""Rebuild the static cylinder wall operator from native velocity and pressure fields."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from ibm_replay import ADVANCES, H, NATIVE_SIZE, TO_NATIVE, check, surface, write_json
from wall_stress_audit import CELL, faces, field, peak, residual, samples


LIMITS = dict(eddy=2.e-13, local_velocity=2.e-12, friction=2.e-12, raw=2.e-12,
              ordinary=2.e-12, actual=2.e-12, fresh=2.e-12)


def vector(values):
    return values[:,:,::-1] @ TO_NATIVE


def rotated(root, kind, step):
    """Cartesian components on low then high faces, oriented along +x,+y,+z."""
    stage = faces(root,kind,step)
    result = []
    for d in range(3):
        for side in (0,1):
            sign = -1 if d == 2 else 1
            region = list(CELL)
            if side == int(d == 2):
                region[d] = slice(None,-2)
            result.append(sign*vector(stage[2-d][tuple(region)]))
    return np.concatenate(result,axis=-1)


def record(file, array):
    if array.ndim == 3:
        array = array[...,None]
    check(np.isfinite(array).all(),"nonfinite field")
    np.ascontiguousarray(array.transpose(3,2,1,0),dtype=np.float64).tofile(file)


def read(file, width):
    count = width*int(np.prod(NATIVE_SIZE))
    data = np.fromfile(file, dtype=np.float64, count=count)
    check(data.size == count and np.isfinite(data).all(),"invalid replay field")
    return data.reshape((width,)+NATIVE_SIZE).transpose(3,2,1,0)


def prepare(work, root):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"cases/ibm"))
    from make_cylinder import write_cylinder
    write_cylinder(work/"cylinder.ucd")
    native, original = surface(root/"ibmdata00")
    nodes, faces = surface(work/"cylinder.ucd")
    check(original == faces and np.array_equal(native @ TO_NATIVE,nodes),"different surface")
    tags = field(root,"nvfield",1,1)
    # ImmersedBoundary.C converts 2/4 to 1/3 only on the interior.
    # Check the actual tag test used by Compute1_du_i/j/k on both pads.
    for plane, adjacent in ((0,1),(-1,-2)):
        border = tags[1:-1,1:-1,plane]
        near = tags[1:-1,1:-1,adjacent]
        check(np.array_equal(border > 1.1, near != 0.), "unexpected native I padding mask")
    padded = np.pad(tags[CELL],1,mode="constant")
    padded[:,:,0] = padded[:,:,-2]
    padded[:,:,-1] = padded[:,:,1]
    with (work/"fields.bin").open("xb") as out:
        record(out,padded[:,:,::-1])
        for n in range(ADVANCES):
            record(out,vector(field(root,"stage-wm-input",n)))
            record(out,field(root,"stage-wm-pressure",n,1)[:,:,::-1])
            for slot in (2*n,2*n+1):
                record(out,vector(field(root,"stage-wm-candidate",slot)))
    return tags[CELL]


def compare(result, key, values, target, mask=None):
    check(values.shape == target.shape, "shape mismatch "+key)
    diff = np.abs(values-target)
    if mask is not None:
        diff = np.where(mask,diff,0.)
    index = np.unravel_index(int(diff.argmax()),diff.shape)
    error = peak(diff)
    if key not in result or error > result[key]["error"]:
        result[key] = dict(error=error, world_index=[int(i) for i in index],
                           value=float(values[index]), reference=float(target[index]))


def replay(work, root, command, size, case):
    power = root.name == "power"
    rows, _ = samples(root,power,[])
    nu = rows[0,1]
    case["reynolds"] = 1./nu
    points = np.loadtxt(root/"wm-points.dat")
    tags = prepare(work,root)
    subprocess.run(command+[str(nu),str(int(power)),str(size)],cwd=work,check=True,timeout=180)
    with (work/"results.bin").open("rb") as data:
        for n in range(ADVANCES):
            step = {}
            case["steps"].append(step)
            nut = read(data,1)[...,0]
            wall = read(data,4)
            next_friction = read(data,1)[...,0]
            expected = np.zeros_like(tags)
            for p in points[points[:,0] == n]:
                i,j,k = map(int,p[1:4])
                expected[k-1,j-1,4-i] = p[26]
            check(np.array_equal(next_friction,wall[...,3]),"inconsistent accepted friction")
            compare(step,"eddy",nut,field(root,"stage-wm-nut",n,1)[CELL][:,:,::-1])
            compare(step,"local_velocity",wall[...,:3],vector(field(root,"stage-wm-output",n)[CELL]))
            compare(step,"friction",next_friction,expected)
            raw = faces(root,"raw",n)
            for slot in (2*n,2*n+1):
                values = read(data,42)
                compare(step,"raw",values[...,:18],rotated(root,"raw",n))
                compare(step,"ordinary",values[...,18:36],rotated(root,"base",slot),
                        (tags[:,:,::-1] == 0)[...,None])
                compare(step,"actual",values[...,36:39],vector(field(root,"stage-wm-rhs",slot)[CELL]))
                base = faces(root,"base",slot)
                fresh = residual(np.where(abs(raw) < 1.e-9, base, raw)-base,tags)
                compare(step,"fresh",values[...,39:42],vector(fresh))
                effect = peak(values[...,36:39]-values[...,39:42])
                step["cache_effect"] = max(step.get("cache_effect",0.),effect)
        check(not data.read(1),"unexpected additional result fields")
    case["max_errors"] = {k:max(s[k]["error"] for s in case["steps"]) for k in LIMITS}
    case["max_cache_effect"] = max(s["cache_effect"] for s in case["steps"])
    print(root.name,"Re",case["reynolds"],case["max_errors"],"cache",case["max_cache_effect"],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("probe","work","exe"):
        parser.add_argument("--"+name, required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--ranks",default=1,type=int)
    parser.add_argument("--size",type=int,nargs="+",default=[48,8])
    args = parser.parse_args()
    check(args.ranks >= 1 and min(args.size) >= 4 and args.probe not in args.work.parents,"invalid options")
    command = ([] if args.ranks == 1 else ["mpiexec","-n",str(args.ranks)])+[str(args.exe)]
    args.work.mkdir(parents=True)
    report = dict(status="INCOMPLETE",limits=LIMITS,size=args.size,cases={},problems=[])
    try:
        for size in args.size:
            for name in ("wm","power"):
                label = f"{name}-{size}"
                case = report["cases"][label] = dict(steps=[])
                with tempfile.TemporaryDirectory(dir=args.work) as tmp:
                    replay(Path(tmp),args.probe/name,command,size,case)
                for key,value in case["max_errors"].items():
                    if value > LIMITS[key]:
                        report["problems"].append(f"{label}: {key} {value} exceeds {LIMITS[key]}")
                if case["max_cache_effect"] <= 2.e-12:
                    report["problems"].append(label+" did not expose residual history")
        check(len({c["reynolds"] for c in report["cases"].values()}) == 1,
              "different paired Reynolds numbers")
        check(not report["problems"],str(report["problems"]))
        report["status"] = "MATCHED_REGULAR_WALL_FIELDS"
        print(report["status"])
    finally:
        write_json(args.work/"report.json",report)


if __name__ == "__main__":
    main()
