"""Measure CN wall trajectories against the native stateful residual at matched times."""

import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np

from face_load_audit import half_ulp
from ibm_replay import (ADVANCES, DT, TO_NATIVE, check, compare_fields, native_loads, surface,
                        write_json)
from legacy_imm_replay import Trace
from regular_cn_checks import KEYS, integrate
from regular_flow_replay import native_state, rotate
from wall_stress_audit import peak, samples

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ibm"))
from cylinder_audit import CASES, run
from regular_translation_restart import field, moment
from regular_wall_restart import run_case


def first_residual(trace, seed, accepted, nu):
    """Invert only the regular-pair pressure correction at the first advance."""
    from regular_momentum import Cylinder, quantities, velocity, pad_velocity
    model = Cylinder(trace.tags)

    def flux(chk):
        fx,fy,fz = (field(chk,k)[0] for k in ("Fx","Fy","Fz"))
        # K,J,I coordinates, physical components K,J,I. Native positive I
        # is the low-z face and has opposite orientation.
        return np.stack([rotate_back(fx[:,:,1:]),rotate_back(fy[:,1:,:]),
                         -rotate_back(fz[:-1])],axis=-1)

    def rotate_back(a):
        return a[::-1].transpose(2,1,0)

    q0 = flux(seed)
    p1 = rotate_back(field(accepted,"Pressure")[0])
    q1 = flux(accepted)
    candidate = np.where(model.active,q1+DT*model.gradient(p1),q0)
    old = trace.raw("stage-velocity-local-old",0)[...,::-1]
    eddy = trace.raw("stage-wm-nut",0,1)
    wall = [trace.raw("stage-wm-raw-"+d,0)[...,::-1] for d in "kji"]
    previous = old[1:-1,1:-1,1:-1]
    current = model.rhs(q0,old,nu=nu,eddy=eddy)
    reference_old = quantities(trace.raw("stage-rhs-old",0))
    old_error = peak(current-reference_old)
    check(old_error < 2.e-12,f"inconsistent LES old RHS {old_error}")
    u = pad_velocity(velocity(candidate,trace.tags,previous),2*np.array([1.,0.,0.])-previous[0])
    ordinary = model.rhs(candidate,u,nu=nu,eddy=eddy)
    adjusted = model.rhs(candidate,u,nu=nu,eddy=eddy,wall=wall)
    correction = adjusted-ordinary
    base = np.where(model.active,(q0-candidate)/DT+.5*(current+ordinary),0.)
    actual = peak(base+correction)
    half = peak(base+.5*correction)
    # A binary64 checkpoint inversion perturbs q by O(eps * h^2).
    # Leave a separate allowance for summation order at the 1e-12 CN bound.
    check(actual <= 2.e-12 and half > 1.e-8,f"unexpected wall residual {actual}, half {half}")
    return dict(old_rhs_error=old_error,residual=actual,half_weight=half)


def inspect(work, args, name, result):
    root = args.probe/name
    closure = "power" if name == "power" else "integral"
    checked, _ = samples(root,name == "power",[])
    nu = checked[0,1]
    result["reynolds"] = 1./nu
    trace = Trace(root)
    loads = native_loads(root)
    table = np.loadtxt(root/"Force_Coeff_SI00_0.dat")
    points = np.loadtxt(root/"wm-points.dat")
    run([sys.executable,"-B",str(CASES/"make_cylinder.py"),"cylinder.ucd"],work,"mesh")
    nodes, topology = surface(work/"cylinder.ucd")
    original, legacy = surface(root/"ibmdata00")
    check(np.array_equal(original @ TO_NATIVE,nodes) and legacy == topology,"changed wall geometry")
    command = ([] if args.ranks == 1 else ["mpiexec","-n",str(args.ranks)])+[str(args.exe)]
    rows = run_case(command,work,"full",ADVANCES,closure,viscosity=nu,plot_interval=1,
                    plot_dir="frames",max_grid_size=8)
    cumulative = {key:np.zeros(3) for key in KEYS}
    result["steps"] = []
    for n,row in enumerate(rows):
        native = native_state(trace,n)
        values = field(work/f"frames/plt{n:05d}/Level_0","Cell")
        amrex = np.moveaxis(values[:3],0,-1), values[3],values[4]
        check(peak(amrex[2]-native[2]) == 0., "wrong mask")
        stats = compare_fields(native,amrex)
        step = dict(step=n,time=n*DT,fields=stats,divergence=row["divergence"],
                    momentum_residual=row["momentum_residual"],loads={})
        result["steps"].append(step)
        check(abs(row["time"]-n*DT) < 2.e-15 and row["inlet_flux"] == 2., "wrong time or inlet")
        check(peak((amrex[0]-native[0])[native[2]!=0]) < 2.e-13, "wall or solid velocity drift")
        if n == 0:
            check(peak(amrex[0]-native[0]) < 2.e-13 and peak(amrex[1]-native[1]) < 2.e-13,
                  "different initial fields")
        else:
            if n == ADVANCES:
                path = work/"full.chk"
            else:
                label = f"step-{n}"
                run_case(command,work,label,n,closure,viscosity=nu,max_grid_size=8)
                path = work/(label+".chk")
            check(peak(field(path,"Velocity")-values[:3]) <= 2.e-10 and
                  peak(field(path,"Pressure")[0]-values[3]) <= 2.e-8, "checkpoint not on plotted step")
            friction = field(path,"Friction")[0]
            target = np.zeros_like(friction)
            for sample in points[points[:,0] == n-1]:
                i,j,k = map(int,sample[1:4])
                target[4-i,j-1,k-1] = sample[26]
            step["friction_linf_delta"] = peak(friction-target)
            check(not friction[amrex[2]!=1].any() and np.all(friction >= 0.), "invalid wall history")
            if n == 1:
                run_case(command,work,"seed",0,closure,viscosity=nu,max_grid_size=8)
                step["independent_cn"] = first_residual(trace,work/"seed.chk",path,nu)
                check(step["friction_linf_delta"] < 2.e-12, "wrong initial friction update")
        # FSI.C samples loads before each physical advance. The fifth CSV
        # record has no native force counterpart.
        if n == ADVANCES:
            continue
        first,area,faces = integrate(native,viscosity=nu)
        second,area2,faces2 = integrate(amrex,viscosity=nu)
        check(faces == faces2 == 160 and np.array_equal(area,area2)
              and np.array_equal(area,loads["projected_area"][n]),"area mismatch")
        scale = np.where(abs(area)>1.e-6,.5*area,1.)
        half = {"force":scale*half_ulp(table[n,1:4] @ TO_NATIVE),
                "pressure_force":scale*half_ulp(table[n,4:7] @ TO_NATIVE),
                "moment":half_ulp(loads["moment"][n])}
        half["viscous_force"] = half["force"]+half["pressure_force"]
        for key in KEYS:
            csv = np.array(moment(row,key) if key in ("force","moment") else
                           [row[f"{key}_{a}"] for a in "xyz"])
            text = loads[key][n]
            rounding = 64*np.finfo(float).eps*faces*np.maximum(1.,np.maximum(abs(text),abs(csv)))
            check(np.all(abs(first[key]-text) <= half[key]+rounding), f"native {key} quadrature")
            check(np.all(abs(second[key]-csv) <= rounding), f"port {key} quadrature")
            delta = second[key]-first[key]
            cumulative[key] += DT*delta
            step["loads"][key] = dict(native_field=first[key].tolist(),port_field=second[key].tolist(),
                                      field_delta=delta.tolist(),cumulative_delta=cumulative[key].tolist())
    q = trace.raw("stage-flux-corrected",ADVANCES-1)
    ref = [q[:-1,1:-1,1:-1,2], q[1:-1,:-1,1:-1,1], -q[1:-1,1:-1,:-1,0]]
    ref[2][:,:,0] = ref[2][:,:,-1]
    result["final_flux_linf"] = {key:peak(field(work/"full.chk",key)[0]-rotate(ref[d]))
                                  for d,key in enumerate(("Fx","Fy","Fz"))}
    result["load_linf"] = max(peak(np.asarray(x["field_delta"]))
                              for step in result["steps"] for x in step["loads"].values())
    print(closure,"Re",result["reynolds"],"final",stats,"loads",result["load_linf"],
          "flux",result["final_flux_linf"],flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("probe","exe","work"):
        p.add_argument("--"+name,required=True,type=lambda s:Path(s).resolve())
    p.add_argument("--ranks",type=int,default=1)
    args = p.parse_args()
    check(args.ranks > 0 and args.probe not in args.work.parents,"wrong rank count or work directory")
    args.work.mkdir(parents=True)
    report = dict(status="INCOMPLETE",cases={},absolute_snes_tolerance=5.e-12,
                  scope="Original persistent fallback vs independent candidate fallback. "
                        "Field differences after the common seed are measurements.")
    try:
        for name in ("wm","power"):
            result = report["cases"][name] = {}
            with tempfile.TemporaryDirectory(dir=args.work) as tmp:
                inspect(Path(tmp),args,name,result)
        check(report["cases"]["wm"]["reynolds"] == report["cases"]["power"]["reynolds"],
              "different paired Reynolds numbers")
        report["status"] = "DIAGNOSTIC_ONLY"
    finally:
        write_json(args.work/"report.json",report)


if __name__ == "__main__":
    main()
