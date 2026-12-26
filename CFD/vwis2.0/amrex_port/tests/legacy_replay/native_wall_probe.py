"""Observe the original stationary LES wall closure on one native MPI rank."""

import argparse
import difflib
from pathlib import Path
import re
import shutil
import subprocess
import sys

import bump_channel
from ibm_replay import ADVANCES, check, digest, observations, write_json


PREAMBLE = """
#include "native_stage.H"
static int wm_step = -1;
static int wm_eval = 0;
"""

BEGIN = """
    int wm_size;
    MPI_Comm_size(PETSC_COMM_WORLD,&wm_size);
    if (wm_size != 1 || !d_les->useLES() || d_ib_wm!=1 || d_infRe) abort();
    ++wm_step;
    wm_eval = 0;
    FILE* points = fopen("wm-points.dat","a");
    FILE* faces = fopen("wm-faces.dat","a");
    if (!points || !faces) abort();
    replay_write_local_stage("wm-pressure",wm_step,da,lP);
    replay_write_local_stage("wm-input",wm_step,fda,lUcat);
    replay_write_local_stage("wm-nut",wm_step,da,lNu_t);
"""

POINT = r"""
                fprintf(points,"%d %d %d %d %d %d",wm_step,i,j,k,ni,(int)d_powerlawwallmodel);
                // The power-law closure has no incoming friction velocity.
                for (double x : {nu,sb,sc,wm_prior,nx,ny,nz,
                                 Ua.x,Ua.y,Ua.z,Uc.x,Uc.y,Uc.z,Ub.x,Ub.y,Ub.z,
                                 dp_dx,dp_dy,dp_dz,nu_t_c,ustar[k][j][i],tau_w,
                                 ucat[k][j][i].x,ucat[k][j][i].y,ucat[k][j][i].z})
                    fprintf(points," %.17g",x);
                fprintf(points," %d %d %d %d %d %d %d %d %d %.17g %.17g %.17g\n",
                        ip1,jp1,kp1,ip2,jp2,kp2,ip3,jp3,kp3,sk1,sk2,sk3);
"""

FACE = r"""
                        fprintf(faces,"%d %d %d %d %d %d %d %d",
                                wm_step,i,j,k,i1,j1,k1,@AXIS@);
                        for (double x : {nu_t,du_dx,du_dy,du_dz,dv_dx,dv_dy,dv_dz,dw_dx,dw_dy,dw_dz,
                                         dundn,dundt1,dundt2,dut1dn,dut1dt1,dut1dt2,dut2dn,dut2dt1,dut2dt2,
                                         dxdc,dxde,dxdz,dydc,dyde,dydz,dzdc,dzde,dzdz,
                                         dudc,dude,dudz,dvdc,dvde,dvdz,dwdc,dwde,dwdz})
                            fprintf(faces," %.17g",x);
                        fprintf(faces,"\n");
"""

END = """
    if (ferror(points) || ferror(faces) || fclose(points) || fclose(faces)) abort();
    replay_write_local_stage("wm-output",wm_step,fda,lUcat);
    replay_write_local_stage("wm-raw-i",wm_step,fda,d_lVisc1_wm);
    replay_write_local_stage("wm-raw-j",wm_step,fda,d_lVisc2_wm);
    replay_write_local_stage("wm-raw-k",wm_step,fda,d_lVisc3_wm);
"""

EVALUATION = """
    if (wm_eval < 2) {
        int const slot = 2*wm_step+wm_eval;
        replay_write_local_stage("wm-candidate",slot,fda,d_data->getlUcat());
        replay_write_local_stage("wm-base-i",slot,fda,d_lVisc1);
        replay_write_local_stage("wm-base-j",slot,fda,d_lVisc2);
        replay_write_local_stage("wm-base-k",slot,fda,d_lVisc3);
        replay_write_local_stage("wm-used-i",slot,fda,d_lVisc1_wm);
        replay_write_local_stage("wm-used-j",slot,fda,d_lVisc2_wm);
        replay_write_local_stage("wm-used-k",slot,fda,d_lVisc3_wm);
        // Rhs is duplicated from PETSc SNES workspace. Its attached DM
        // can be a shell on MFFD evaluations. Copy into the known grid DM.
        Vec snapshot;
        CHKERRABORT(PETSC_COMM_WORLD, DMCreateGlobalVector(fda,&snapshot));
        CHKERRABORT(PETSC_COMM_WORLD, VecCopy(Rhs,snapshot));
        replay_write_stage("wm-rhs",slot,snapshot);
        CHKERRABORT(PETSC_COMM_WORLD, VecDestroy(&snapshot));
    }
    ++wm_eval;
"""


def patch(source):
    body = PREAMBLE + source
    a = body.index("void WallModel::CalculateVisc()")
    b = body.index("    double ni[3], nj[3], nk[3];", a)
    prefix, mid, suffix = body[:a], body[a:b], body[b:]
    for site, replacement in [
            ("    VecSet(d_lVisc1_wm, 0.0);", BEGIN+"    VecSet(d_lVisc1_wm, 0.0);"),
            ("                double nut_b, nut_c, tau_w, nut_2sb;",
             "                const double wm_prior = d_powerlawwallmodel ? 0. : ustar[k][j][i];\n"
             "                double nut_b, nut_c, tau_w, nut_2sb;"),
            ("tau[k][j][i]=tau_w;", "tau[k][j][i]=tau_w;"+POINT)]:
        check(mid.count(site) == 1, "changed wall observer site: "+site)
        mid = mid.replace(site, replacement)
    parts = mid.split("dudz = dudz_wm, dvdz = dvdz_wm, dwdz = dwdz_wm;")
    check(len(parts) == 4, "expected three IBM stress assignments")
    mid = parts[0]
    for d, segment in enumerate(parts[1:]):
        mid += "dudz = dudz_wm, dvdz = dvdz_wm, dwdz = dwdz_wm;"+FACE.replace("@AXIS@", str(d))+segment
    end = suffix.index("\n}", suffix.index("    DMDAVecRestoreArray(da, KAj, &kaj);"))
    suffix = suffix[:end]+END+suffix[end:]
    check(suffix.count("    VecDestroy(&Fp_wm);") == 1, "changed wall RHS observer site")
    return prefix+mid+suffix.replace("    VecDestroy(&Fp_wm);", EVALUATION+"    VecDestroy(&Fp_wm);")


def build(source, work, jobs):
    fixture = Path(__file__).resolve().parent
    destination = work/"staging/amrex_port/tests/legacy_replay"
    legacy = work/"staging/vwis2.0"
    destination.mkdir(parents=True)
    legacy.mkdir()
    for name in ("build.py", "native_stage_patches.py", "ReplayCompat.H", "native_stage.H"):
        shutil.copyfile(fixture/name,destination/name)
    (destination.parent/"legacy_snes").symlink_to(fixture.parent/"legacy_snes", target_is_directory=True)
    (legacy/"native_stage.H").symlink_to(destination/"native_stage.H")
    for path in source.iterdir():
        if path.name != "WallModel.C" and path.is_file():
            (legacy/path.name).symlink_to(path)
    original = (source/"WallModel.C").read_text()
    instrumented = patch(original)
    (legacy/"WallModel.C").write_text(instrumented)
    (work/"observer.patch").write_text("".join(difflib.unified_diff(
        original.splitlines(True), instrumented.splitlines(True), "original/WallModel.C","probe/WallModel.C")))
    with (work/"build.log").open("x") as log:
        subprocess.run([sys.executable, "-B", str(destination/"build.py"), "--channel-stage-trace",
                        "--build", str(work/"build"), "--jobs", str(jobs)],
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
    return work/"build/vwis_channel_stage_trace"


def solves(directory):
    control = dict(line.split() for line in (directory/"control.dat").read_text().splitlines() if line.strip())
    records, problems = observations(directory,bump_channel,viscosity=1./float(control["-ren"]))
    check(not problems, str(problems))
    values = re.findall(r"^REPLAY_SNES_ATOL (\S+)", (directory/"original.log").read_text(), re.M)
    check(len(values) == ADVANCES and all(float(v) == 5.e-12 for v in values), "changed SNES absolute tolerance")
    return records


def run(archive, out, exe, kind, reynolds):
    before = {name: h for h, name in (line.split() for line in (archive/"before.sha256").read_text().splitlines())}
    control = dict(line.split() for line in (archive/"control.dat").read_text().splitlines() if line.strip())
    check(control["-IB_wm"] == "1" and control["-use_les"] == "true" and
          control["-les"] == "1" and control["-fsi"] == "0" and control["-imm"] == "1" and
          control.get("-powerlawwallmodel", "0") == str(int(kind == "power")) and
          int((archive/"exit_code").read_text()) == 0, "incorrect LES archive")
    check(before.keys() == {"grid.dat","bcs.dat","ibmdata00","control.dat","cs000000_0.dat",
                            "ufield000000_0.dat","vfield000000_0.dat","nvfield000000_0.dat","pfield000000_0.dat"},
          "incomplete wall inputs")
    check(all(float(control["-"+key]) == value for key, value in
              dict(dt=.005, ren=reynolds, totalsteps=3, body=1, rfsi=0, str=1, second_order=1,
                   imp_tol=1.e-11, replay_snes_step_tolerance=1.e-14, replay_snes_absolute_tolerance=5.e-12,
                   i_periodic=1, rstart=0).items()), "changed cylinder controls")
    stages = {f"stage-{key}{n:06d}_0.dat" for n in range(ADVANCES)
              for key in ("velocity-old","velocity-local-old","rhs-old","dp-old","predictor-snes",
                          "predictor-clipped","predictor-repaired","phi","pressure","flux-corrected")}
    check({f.name for f in archive.glob("stage-*.dat")} == stages, "missing or unexpected archive stages")
    solves(archive)
    out.mkdir()
    for name, expected in before.items():
        check((archive/name).parent == archive and digest(archive/name) == expected, "changed input "+name)
        shutil.copyfile(archive/name, out/name)
    with (out/"original.log").open("x") as log:
        subprocess.run([str(exe)], cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
    verified = solves(out)
    names = [f"{key}{n:06d}_0.dat" for n in range(ADVANCES)
             for key in ("ufield","vfield","nvfield","pfield","cs")]
    names += sorted(stages)
    for name in names:
        check((archive/name).read_bytes() == (out/name).read_bytes(), "changed reference field "+name)
    write_json(out/"verification.json", dict(status="VERIFIED_WALL_OBSERVATIONS", source=str(archive),
                absolute_snes_tolerance=5.e-12, solves=verified, controls=control, input_sha256=before,
                observed_sha256={k:digest(out/k) for k in names}))
    print(kind, "VERIFIED_WALL_OBSERVATIONS", len(names), "matched files", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "archive", "work"):
        parser.add_argument("--"+name, required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--re", choices=(100,1000,10000), type=int, default=100)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    check(args.jobs >= 1, "invalid job count")
    args.work.mkdir(parents=True)
    exe = build(args.source, args.work, args.jobs)
    for kind in ("wm", "power"):
        run(args.archive/("les-"+kind+"-5e-12"), args.work/kind, exe, kind, args.re)
