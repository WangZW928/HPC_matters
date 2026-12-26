"""Instrument and run the native IBM cylinder without changing its state updates."""

import difflib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

import bump_channel
import native_fsi
from ibm_replay import ADVANCES, DT, check, digest, write_json

HELPER = r"""
// Single-rank observer. Read only initialized structure channels. In
// particular current force and moment are not read at initialization.
static void joint_state(int n, UData* data, FSI* fsi)
{
    const FSInfo& s = fsi->getFSInfo()[0];
    FILE* state = fopen("joint-state.dat","a");
    if (!state) abort();
    fprintf(state,"%d %.17g %.17g %.17g %.17g %.17g %.17g",
            n,s.red_vel,s.damp,s.mu_s,s.x_c,s.y_c,s.z_c);
    for (auto array : {s.S_new,s.S_old,s.S_real,s.S_realm1,
                       s.S_ang_n,s.S_ang_o,s.S_ang_r,s.S_ang_rm1}) {
        for (int i=0; i<6; ++i) fprintf(state," %.17g",array[i]);
    }
    fprintf(state," %.17g %.17g %.17g\n",s.M_x_real,s.M_y_real,s.M_z_real);
    if (ferror(state) || fclose(state)) abort();

    // The normal output at ti=0 is skipped on a restart. Keep both the
    // post-IBM seed and that first accepted state under distinct names.
    if (n <= 1) {
        char name[64];
        sprintf(name,"joint-u-%d.dat",n); data->WriteFile(name,data->getUcat());
        sprintf(name,"joint-v-%d.dat",n); data->WriteFile(name,data->getUcont());
        sprintf(name,"joint-p-%d.dat",n); data->WriteFile(name,data->getP());
        sprintf(name,"joint-nv-%d.dat",n); data->WriteFile(name,data->getNvert());
    }
}
"""

LOAD = r"""
    // ti denotes the accepted time when the following structure solve
    // samples this load. All vectors here are in the native I,J,K frame.
    {
        FILE* record = fopen("joint-load.dat","a");
        if (!record) abort();
        fprintf(record,"%d %d",ti,ibi);
        for (auto value : {joint_fx,joint_fy,joint_fz,A_xSum,A_ySum,A_zSum,
                           F_xSum,F_ySum,F_zSum,M_xSum,M_ySum,M_zSum}) {
            fprintf(record," %.17g",value);
        }
        fprintf(record,"\n");
        if (ferror(record) || fclose(record)) abort();
    }
"""

PATCHES = {
    "main.C": (
        ("using namespace std;", "using namespace std;\n"+HELPER),
        ("    time = dt*tistart;", """    time = dt*tistart;
    if (size != 1 || tistart != 0 || sisteps != 1) abort();
    joint_state(0,data,fsi);"""),
        ("        data->WriteData(ti);", """        data->WriteData(ti);
        joint_state(ti+1,data,fsi);"""),
    ),
    "FSI.C": (
        ("    F_zSum = F_pzSum + F_nzSum;", """    F_zSum = F_pzSum + F_nzSum;
    const PetscReal joint_fx=F_xSum,joint_fy=F_ySum,joint_fz=F_zSum;"""),
        ("    M_zSum = M_pzSum + M_nzSum;", "    M_zSum = M_pzSum + M_nzSum;\n"+LOAD),
    ),
}


def build(source, work, jobs, patches=PATCHES):
    """Use the ordinary compatibility builder in a private source layout."""
    source = source.resolve()
    stage = work/"source/vwis2.0"
    stage.mkdir(parents=True)
    fixture = work/"source/amrex_port/tests/legacy_replay"
    fixture.mkdir(parents=True)
    here = Path(__file__).resolve().parent
    for name in ("build.py", "native_stage_patches.py", "ReplayCompat.H"):
        shutil.copyfile(here/name, fixture/name)
    (fixture.parent/"legacy_snes").symlink_to(here.parent/"legacy_snes", target_is_directory=True)
    diff, hashes = [], {}
    for item in source.iterdir():
        name = item.name
        if name not in patches:
            if item.is_file():
                (stage/name).symlink_to(item)
            continue
        new = old = item.read_text()
        hashes[name] = digest(item)
        for before, after in patches[name]:
            check(new.count(before) == 1, "changed observer site "+name+" "+before)
            new = new.replace(before, after)
        (stage/name).write_text(new)
        diff.extend(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                         "original/"+name, "observed/"+name))
    check(hashes.keys() == patches.keys(), "native source not found")
    (work/"observer.patch").write_text("".join(diff))
    write_json(work/"observer.json", dict(original=hashes, observer=digest(Path(__file__)),
                                         compatibility=digest(here/"ReplayCompat.H")))
    with (work/"build.log").open("x") as log:
        subprocess.run([sys.executable, "-B", str(fixture/"build.py"),
                        "--build", str(work/"build"), "--jobs", str(jobs)],
                       check=True, stdout=log, stderr=subprocess.STDOUT, timeout=600)
    return work/"build/vwis_original"


def same_file(a, b):
    check(a.read_bytes() == b.read_bytes(), "native field bytes changed "+str(b))
    return digest(b)


def run(exe, weak, directory, extra):
    directory.mkdir()
    inputs = json.loads((weak/"inputs.json").read_text())["files"]
    for name in inputs:
        shutil.copyfile(weak/name, directory/name)
    if extra:
        path = directory/"control.dat"
        changed, count = re.subn(r"^-totalsteps 3$", "-totalsteps 4", path.read_text(), flags=re.M)
        check(count == 1, "unexpected native step count")
        path.write_text(changed)
    input_hashes = {name: digest(directory/name) for name in inputs}
    write_json(directory/"inputs.json", dict(files=input_hashes, executable_sha256=digest(exe)))
    log = directory/"original.log"
    with log.open("x") as stream:
        subprocess.run([str(exe)], cwd=directory, check=True, stdout=stream,
                       stderr=subprocess.STDOUT, timeout=300)
    verify(weak, directory, extra, save=True)


def verified_inputs_and_solves(weak, directory, extra):
    inputs = json.loads((weak/"inputs.json").read_text())["files"]
    for name, expected in inputs.items():
        if extra and name == "control.dat":
            control = (weak/name).read_text().replace("-totalsteps 3\n", "-totalsteps 4\n")
            check((directory/name).read_text() == control, "extension control mismatch")
        else:
            check(digest(directory/name) == expected, "changed probe input "+name)
    text = (directory/"original.log").read_text(errors="replace")
    # The final load belongs to the end of step four, sampled before the
    # extension's fifth advance. Verify that extra solve separately.
    prefix = re.split(r"^Time: 4\s", text, flags=re.M)
    check(len(prefix) == 1+int(extra), "unexpected native extension")
    report = native_fsi.parse(prefix[0], directory, 1)
    check(report["status"] == "NATIVE_SOLVES_VERIFIED", str(report["problems"]))
    if extra:
        block = prefix[1]
        check(math.isclose(float(block.splitlines()[0]), ADVANCES*DT, abs_tol=1.e-9)
              and re.findall(r"^Inner Loop # (\d+)", block, re.M) == ["0"], "extra step timing")
        row = {"advance": ADVANCES+1}
        for source, key in (("REPLAY_SNES", "snes"), ("REPLAY_HYPRE", "hypre")):
            rows = re.findall("^"+source+" (.*)$", block, re.M)
            check(len(rows) == 1, "extra step "+source)
            row[key] = native_fsi.metadata(rows[0])
        divs = re.findall("^Maxdiv (.*)$", block, re.M)
        check(len(divs) == 1, "extra step divergence")
        step, _, row["maxdiv"] = native_fsi.numbers(divs[0])
        check(step == ADVANCES and not bump_channel.verify_native_solver(row),
              "extension solve did not converge")
        report["extension"] = row
    return report


def verify(weak, directory, extra, save=False):
    report = verified_inputs_and_solves(weak, directory, extra)
    hashes = {}
    for ti in range(ADVANCES):
        for field in ("u", "v", "p", "nv"):
            name = f"{field}field{ti:06d}_0.dat"
            hashes[name] = same_file(weak/name, directory/name)
    for name in ("Force_Coeff_SI00_0.dat", "Momt_Coeff_SI00_0.dat"):
        reference = (weak/name).read_text().splitlines()
        observed = (directory/name).read_text().splitlines()
        check(len(reference) == ADVANCES and len(observed) == ADVANCES+int(extra), "wrong load count")
        for ti, (before, after) in enumerate(zip(reference, observed)):
            if name.startswith("Momt") and ti == 0:
                # CopyToOld reads M_x before CalculateForces defines it the first
                # time. This unused diagnostic is never an accepted load.
                a, b = before.split(), after.split()
                check(len(a) == len(b) == 7 and a[:4]+a[5:] == b[:4]+b[5:],
                      "initial native moment differs")
                report["uninitialized_M_x_old_text"] = {"archived": a[4], "observed": b[4]}
            else:
                check(before == after, "printed load differs "+name)
    report["matched_field_sha256"] = hashes
    if save:
        write_json(directory/"verified.json", report)
    print(directory.name, "byte-identical native vectors", len(hashes), flush=True)


def probe(weak, source, work, jobs):
    work.mkdir()
    exe = build(source, work, jobs)
    base, extended = work/"four", work/"five"
    run(exe, weak, base, False)
    run(exe, weak, extended, True)
    return check_observed(weak, work, verify_runs=False)


def check_observed(weak, work, verify_runs=True):
    base, extended = work/"four", work/"five"
    if verify_runs:
        verify(weak, base, False)
        verify(weak, extended, True)
    for n in (0, 1):
        for field in ("u", "v", "p", "nv"):
            name = f"joint-{field}-{n}.dat"
            same_file(base/name, extended/name)
    for name in ("joint-state.dat", "joint-load.dat"):
        original = (base/name).read_bytes().splitlines()
        longer = (extended/name).read_bytes().splitlines()
        check(len(longer) == len(original)+1 and original == longer[:-1],
              "probe prefix changed in extension "+name)
    return base, extended
