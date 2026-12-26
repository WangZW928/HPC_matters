"""Exercise the stationary legacy_cn Smagorinsky and immersed stress options."""

import argparse
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from cylinder_audit import CASES, check, run
from face_cli_audit import compare, read
from legacy_imm_audit import CASE, OPTIONS, checkpoint_history, compare_checkpoint
from regular_translation_restart import field


def run_case(command, work, label, steps, wall=None, start=None, error=None, **extra):
    opts = dict(OPTIONS, steps=steps, regular_les=1, max_grid_size=16,
                viscosity=.0001, output=label+".csv", checkpoint=label+".chk")
    if start:
        opts.update(restart=start+".chk", max_grid_size=8)
    if wall:
        opts["regular_wall"] = wall
    opts.update(extra)
    cmd = command+[str(CASE)]+[f"ibm.{k}={v}" for k,v in opts.items()]
    run(cmd,work,label,error)
    path = work/opts["checkpoint"]
    if error:
        check(not path.exists(), "published a failed checkpoint")
        return
    lines = (path/"Header").read_text().splitlines()
    check((" regular-les-v1" in lines[5]) == bool(opts["regular_les"]), "wrong LES signature")
    check((path/"Friction_H").is_file() == bool(wall), "incorrect friction payload")
    if wall:
        check(" regular-"+wall+"-v1" in lines[5], "wrong wall signature")
        check("Friction_H" in (path/"Manifest").read_text(), "unprotected wall history")
    first = int(start.rsplit("-",1)[1])+1 if start else 0
    rows = read(work/opts["output"],first,steps,True)
    for row in rows:
        if row["step"]:
            check(row["momentum_residual"] <= 1.e-12 and row["divergence"] <= 1.e-10,
                  "failed nonlinear or pressure solve")
            check(abs(row["outlet_flux"]-2.) <= 1.e-10, "outlet mismatch")
    return rows


def audit(command, work):
    run([sys.executable,"-B",str(CASES/"make_cylinder.py"),"cylinder.ucd"],work,"mesh")

    def solve(*args, **kwargs):
        return run_case(command,work,*args,**kwargs)

    solve("laminar",4,regular_les=0)
    for model in (None,"integral","power"):
        label = model or "les"
        full = solve(label,4,model,plot_interval=1,plot_dir=label+".plt")
        chk = work/(label+".chk")
        checkpoint_history(chk,full)
        tags = field(work/(label+".plt/plt00000/Level_0"),"Cell")[4]
        check((tags == 1).sum() == 144 and full[0]["regular_rejected_stencils"] == 32,
              "changed stationary mask")
        for step in (0,2):
            begin = f"{label}-{step}"
            end = begin+"-restored"
            early = solve(begin,step,model)
            part = work/(begin+".chk")
            if model:
                f = field(part,"Friction")[0]
                check((f >= 0).all() and not f[tags != 1].any(), "friction away from the wall")
                if step:
                    check(np.max(f) > 0, "missing friction at restart")
                else:
                    check(not f.any(), "nonzero seed history")
                    v = field(part,"Velocity")[:,tags == 1]
                    check(not v[1:].any() and (v[0] == 1).sum() == 112 and (v[0] == 0).sum() == 32,
                          "incorrect startup velocity")
            late = solve(end,4,model,start=begin)
            compare(full,early+late)
            final = work/(end+".chk")
            compare_checkpoint(chk,final)
            if model:
                check(np.max(abs(field(chk,"Friction")-field(final,"Friction"))) <= 2.e-10,
                      "friction restart mismatch")
        if model:
            other = "power" if model == "integral" else "integral"
            solve(label+"-cross",4,other,start=label+"-2",error="incompatible format")
    def distinct(a,b,path):
        delta = np.max(abs(field(work/(a+".chk"),path)-field(work/(b+".chk"),path)))
        check(delta > 1.e-10, f"{a} vs {b} had no effect on {path}")
    distinct("les","laminar","Velocity")
    distinct("integral","power","Friction")
    distinct("integral","power","Velocity")
    solve("disabled",4,None,start="les-2",regular_les=0,error="incompatible format")
    shutil.copytree(work/"integral-2.chk",work/"damaged-2.chk")
    (work/"damaged-2.chk/Friction_H").unlink()
    solve("damaged",4,"integral",start="damaged-2",error="integrity mismatch")
    solve("fail",1,"integral",momentum_max_iterations=1,error="momentum did not converge")
    read(work/"fail.csv",0,0,True)
    solve("bad-model",0,"rough",error="regular_wall requires integral or power")
    solve("bad-les",0,regular_les=2,error="regular_les requires 0 or 1")
    solve("missing-les",0,"integral",regular_les=0,error="regular_wall requires regular_les")
    solve("translation",0,"integral",fsi=1,dgf="1 0 0",red_vel=2,mu_s=.01,damp=.1,
          regular_translation="moving_wall",error="regular_les requires a stationary body")
    for key,value in (("legacy_imm",2),("regular_refresh",1),("regular_symmetry",1),
                      ("momentum_scheme","explicit"),("viscosity",0)):
        solve("invalid-"+key,0,"power",error="regular_les requires stationary",**{key:value})
    print("VERIFIED_REGULAR_WALL_RESTART")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe",required=True,type=Path)
    parser.add_argument("--work-root",required=True,type=Path)
    parser.add_argument("--ranks",default=1,type=int)
    args = parser.parse_args()
    check(args.ranks > 0,"invalid rank count")
    prefix = [] if args.ranks == 1 else ["mpiexec","-n",str(args.ranks)]
    with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as tmp:
        audit(prefix+[str(args.exe.resolve())],Path(tmp))
