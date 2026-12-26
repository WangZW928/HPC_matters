"""Controlled single-body VWiS runs for moving_fsi_reference.py.

Only 'observe' follows the original weak loop. 'history' and 'wall' are
deliberate source-level controls. The same executable runs all three.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from ibm_replay import ADVANCES, DT, TO_NATIVE, check, digest, surface, write_json
import joint_state_probe as probe
from joint_state_audit import peak, read_states, read_loads

MODES = ("observe", "history", "wall")
VARIABLE = "AVWIS_WEAK_CONTROL"

HELPER = r"""
// This hook is linked only into the single-rank diagnostic executable.
static ImmersedBoundary* control_ibm = nullptr;

void control_refresh_wall(CurvGrid* grid, UData* data, PetscInt ti)
{
    if (!control_ibm) return;
    const IBMNodes& body = control_ibm->getIBMNodes()[0];
    // Set the single translating body's *global* interior velocity.
    // The native interpolation reads the independent old local lUcat
    // until its full sweep completes, then forms the new Ucont faces.
    DM da = grid->getDA(), fda = grid->getFDA();
    Vec velocity = data->getUcat(), tags = data->getNvert();
    DMDALocalInfo box;
    Cmpnts*** u;
    PetscReal*** t;
    const auto checked = [](PetscErrorCode err) { CHKERRABORT(PETSC_COMM_WORLD,err); };
    checked(DMDAGetLocalInfo(da,&box));
    checked(DMDAVecGetArray(da,tags,&t));
    checked(DMDAVecGetArray(fda,velocity,&u));
    int count = 0;
    for (int k=1; k<box.mz-1; ++k)
        for (int j=1; j<box.my-1; ++j)
            for (int i=1; i<box.mx-1; ++i)
                if (t[k][j][i] > 2.9) {
                    u[k][j][i] = body.u[0];
                    ++count;
                }
    checked(DMDAVecRestoreArray(fda,velocity,&u));
    checked(DMDAVecRestoreArray(da,tags,&t));
    if (count != 208) abort();
    checked(control_ibm->IBMInterpolationAdvanced(ti));
    printf("CONTROL_WALL %d\n",int(ti));
}

// This snapshot is taken after the geometry search, before the IBM
// velocity history shifts. Sample every node, including both end caps.
static void control_nodes(int ti, ImmersedBoundary* ibm, FSI* fsi)
{
    const auto& s = fsi->getFSInfo()[0];
    const auto& b = ibm->getIBMNodes()[0];
    FILE* file = fopen("control-nodes.dat","a");
    if (!file || b.n_v != 130 || b.n_elmt != 256) abort();
    for (int i=0; i<b.n_v; ++i) {
        fprintf(file,"%d %d %.17g %.17g %.17g",ti,i,b.x_bp[i],b.y_bp[i],b.z_bp[i]);
        for (auto values : {b.u,b.uold,b.urm1}) {
            fprintf(file," %.17g %.17g %.17g",values[i].x,values[i].y,values[i].z);
        }
        fprintf(file,"\n");
    }
    if (ferror(file) || fclose(file)) abort();
    printf("CONTROL_HISTORY %d %.17g %.17g %.17g %.17g %.17g %.17g\n",ti,
           s.S_real[4],s.S_real[5],s.S_realm1[4],s.S_realm1[5],s.F_z_real,s.F_z);
}
"""

SETUP = r"""
    const char* mode = getenv("AVWIS_WEAK_CONTROL");
    if (!mode || (strcmp(mode,"observe") && strcmp(mode,"history") && strcmp(mode,"wall"))) abort();
    const bool shift = strcmp(mode,"observe") != 0;
    if (!strcmp(mode,"wall")) control_ibm = ibm;
    printf("CONTROL_MODE %s\n",mode);
    if (shift) {
        // Initialize dormant values that CopyToOld and the newly invoked
        // CopyLastStep read before the first physical sample exists.
        auto& s = fsi->getFSInfo()[0];
        s.F_x = s.F_y = s.F_z = s.M_x = s.M_y = s.M_z = 0;
        s.M_x_rm2 = s.M_y_rm2 = s.M_z_rm2 = 0;
        s.atk = 0;
        for (int k=0; k<6; ++k) s.dS[k] = 0;
    }
"""

PATCHES = {
    "main.C": probe.PATCHES["main.C"] + (
        ("using namespace std;", "using namespace std;\n"+HELPER),
        ("    joint_state(0,data,fsi);", "    joint_state(0,data,fsi);\n"+SETUP),
        ("            struc->Solve(si, ti, time, &isConverged);",
         "            struc->Solve(si, ti, time, &isConverged);\n            control_nodes(ti,ibm,fsi);"),
        ("        ibm->CopyLastStep();", "        ibm->CopyLastStep();\n        if (shift) fsi->CopyLastStep();"),
    ),
    "FSI.C": probe.PATCHES["FSI.C"] + (
        ("        fsi[ibi].M_z_real=fsi[ibi].M_z;\n    }\n\n}",
         "        fsi[ibi].M_z_real=fsi[ibi].M_z;\n    }\n    return 0;\n}"),
    ),
    "FlowSolver.C": (
        ("    //Here is where interpolation_advanced",
         "    // Preserve the accepted CN RHS and pressure gradient above.\n"
         "    extern void control_refresh_wall(CurvGrid*,UData*,PetscInt);\n"
         "    control_refresh_wall(d_grid,d_data,ti);"),
    ),
}


def execute(exe, weak, target, mode, extra):
    target.mkdir()
    inputs = json.loads((weak/"inputs.json").read_text())["files"]
    for name in inputs:
        shutil.copyfile(weak/name, target/name)
    if extra:
        path = target/"control.dat"
        path.write_text(path.read_text().replace("-totalsteps 3\n", "-totalsteps 4\n"))
    write_json(target/"inputs.json", dict(files={k: digest(target/k) for k in inputs},
               executable_sha256=digest(exe), diagnostic_control={VARIABLE: mode}))
    with (target/"original.log").open("x") as log:
        subprocess.run([str(exe)], cwd=target, env=dict(os.environ, AVWIS_WEAK_CONTROL=mode),
                       check=True, timeout=300, stdout=log, stderr=subprocess.STDOUT)


def audit_log(weak, directory, mode, extra):
    report = probe.verified_inputs_and_solves(weak, directory, extra)
    n = ADVANCES+int(extra)
    log = (directory/"original.log").read_text().splitlines()
    check([line for line in log if line.startswith("CONTROL_MODE ")] == ["CONTROL_MODE "+mode],
          "incorrect diagnostic mode")
    refresh = [int(line.split()[1]) for line in log if line.startswith("CONTROL_WALL ")]
    check(refresh == (list(range(n)) if mode == "wall" else []), "wrong wall refresh order")
    check(not any("PETSC ERROR" in line or "Searching Fail" in line or
                  "Searching Error" in line for line in log), "native failure in "+mode)
    return report


def native_runs(source, weak, original, target, jobs, reuse):
    reference = probe.check_observed(weak, original)
    if not reuse:
        target.mkdir()
        exe = probe.build(source, target, jobs, patches=PATCHES)
        write_json(target/"controls.json", dict(diagnostic=digest(Path(__file__)), variable=VARIABLE,
                   modes=MODES, patch=digest(target/"observer.patch"), executable=digest(exe),
                   compat=digest(target/"build/compat.patch")))
    else:
        meta = json.loads((target/"controls.json").read_text())
        check(digest(target/"observer.patch") == meta["patch"] and
              digest(target/"build/compat.patch") == meta["compat"], "changed diagnostic patch")
    result = {}
    for mode in MODES:
        parent = target/mode
        if not reuse:
            parent.mkdir()
        four, five = parent/"four", parent/"five"
        for extra, directory in enumerate((four, five)):
            if not reuse:
                execute(exe, weak, directory, mode, extra)
            meta = json.loads((target/"controls.json").read_text())
            info = json.loads((directory/"inputs.json").read_text())
            check(info["executable_sha256"] == meta["executable"] and
                  info["diagnostic_control"] == {VARIABLE: mode} and
                  all(digest(directory/k) == v for k, v in info["files"].items()), "probe provenance")
            report = audit_log(weak, directory, mode, extra)
            if mode == "observe":
                probe.verify(weak, directory, extra)
                for name in ["joint-state.dat", "joint-load.dat"] + [
                        f"joint-{k}-{n}.dat" for n in (0, 1) for k in ("u", "v", "p", "nv")]:
                    probe.same_file(reference[extra]/name, directory/name)
            if not reuse:
                write_json(directory/"verified.json", report)
            if not extra:
                steps = report["observations"]
        for name in ("joint-state.dat", "joint-load.dat", "control-nodes.dat"):
            lines = (four/name).read_bytes().splitlines()
            longer = (five/name).read_bytes().splitlines()
            check(lines == longer[:len(lines)] and len(longer)-len(lines) ==
                  (130 if name == "control-nodes.dat" else 1), "changed extended trajectory "+name)
        for k in ("u", "v", "p", "nv"):
            for n in range(ADVANCES+1):
                name = f"joint-{k}-{n}.dat" if n <= 1 else f"{k}field{n-1:06d}_0.dat"
                probe.same_file(four/name, five/name)
                if mode == "history" or n == 0:
                    probe.same_file(reference[0]/name, four/name)
        result[mode] = (four, five, steps)
        print(mode, "four solves and fifth-step force sampling verified", flush=True)
    return result


def history(four, five, steps, mode):
    raw, levels = read_states(four, steps)
    forces, areas, inputs, moments = read_loads(four, five)
    if mode != "observe":
        check(np.array_equal(-(raw[1:, -3:] @ TO_NATIVE), moments[:-1]), "wrong accepted moment")
    x = levels[:, 0, 4:6]
    check(np.array_equal(x[0], [0., 0.]), "nonzero startup motion")
    records = np.loadtxt([line.split(maxsplit=1)[1] for line in (four/"original.log").read_text().splitlines()
                          if line.startswith("CONTROL_HISTORY ")])
    check(records.shape == (4, 7) and np.isfinite(records).all() and
          np.array_equal(records[:, 0], np.arange(4)), "missing native structure inputs")
    nodes, _ = surface(four/"ibmdata00")
    track = np.loadtxt(four/"control-nodes.dat").reshape(4, 130, 14)
    check(np.isfinite(track).all() and np.all(track[:, :, 0] == np.arange(4)[:, None]) and
          np.all(track[:, :, 1] == np.arange(130)), "wrong node order")
    shifts = []
    for n in range(1, ADVANCES+1):
        row = records[n-1]
        current, previous, older = x[n], x[n-1], x[max(0, n-2)]
        accepted = mode != "observe"
        s0 = previous if accepted else np.zeros(2)
        s1 = older if accepted else np.zeros(2)
        old_force = inputs[n-2, 0] if accepted and n > 1 else 0.
        check(np.array_equal(row[1:3], s0) and np.array_equal(row[3:5], s1) and
              row[5] == old_force and row[6] == inputs[n-1, 0], "wrong load or physical history")
        if accepted:
            check(np.array_equal(levels[n, 2], levels[n, 0]) and
                  np.array_equal(levels[n, 3], levels[n-1, 0]), "wrong accepted history shift")
        else:
            check(not levels[n, 2:4].any(), "original stale history no longer present")
        def defect(a, b):
            d = (3*current-4*a+b)/(2*DT)
            return peak(d-[current[1], .01*row[6]-.4*current[1]-4*current[0]])
        check(defect(s0, s1) < 2.e-11, "native structure iteration did not satisfy BDF2")
        expected = np.zeros((130, 12))
        expected[:, :3] = nodes
        expected[:, 2] += current[0]
        expected[:, [5, 8, 11]] = [current[1], previous[1], older[1]]
        node_error = peak(track[n-1, :, 2:]-expected)
        check(node_error <= 2.e-15, "native geometry or wall speed history mismatch")
        shifts.append(dict(advance=n, input_force=row[6], previous_force=row[5],
                           position=current[0], velocity=current[1], node_error=node_error,
                           bdf2_physical=defect(previous, older), bdf2_used=defect(s0, s1)))
    if mode == "observe":
        check(max(item["bdf2_physical"] for item in shifts) > .1, "missing stale-history control")
    return shifts, forces, areas, inputs, moments
