#!/usr/bin/env python3
"""Add read-only LES observation to a retained native_time.py executable."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import difflib
import json
from pathlib import Path

from audit import require
from build import UNITS, logged, patch_source
from full_native import sha256
from full_native_projected_inlet import compile_copy, replace_argument


def insert(source, before, after):
    require(source.count(before) == 1, f"unexpected LES trace context: {before!r}")
    return source.replace(before, after)


def observe_flow(source):
    return insert(source, "    //Setup LES\n", """    replay_les_old_ti = d_les->useLES() ? ti : -1;
    //Setup LES
""").replace(
        "    d_rhs->Solve(d_data->getRhs_o(), 1.0);\n",
        "    d_rhs->Solve(d_data->getRhs_o(), 1.0);\n    replay_les_old_ti = -1;\n",
    )


def observe_model(source):
    # Native accumulates this unused value before weight has been written.
    # Removing the dead load leaves the live test-width and filter inputs intact.
    source = insert(source, "                double sum_weight=0;\n", "")
    source = insert(source, "                            sum_weight += weight[R][Q][P] * coef[R][Q][P];\n", "")
    read = source.index("void LESModel::ReadCs()")
    write = source.index("void LESModel::WriteCs(")
    seed = insert(source[read:write], "    d_data->ReadFile(filen, d_Cs);\n",
                  '    d_data->ReadFile(filen, d_Cs);\n'
                  '    replay_write_stage("les-cs-restart", ti, d_Cs);\n')
    source = source[:read] + seed + source[write:]
    source = insert(source, "    //Constant Smag\n", """    PetscPrintf(PETSC_COMM_WORLD,
                "REPLAY_LES ti=%d model=%d ik=%d average_i=%d average_j=%d average_k=%d "
                "cs2_constant=%.17g max_cs2=%.17g epsilon=%.17g filter_size=%d wallfunction=%d\\n",
                static_cast<int>(ti), static_cast<int>(d_les), static_cast<int>(d_testfilter_ik),
                static_cast<int>(d_i_homo_filter), static_cast<int>(d_j_homo_filter),
                static_cast<int>(d_k_homo_filter), 0.01, d_max_cs, d_les_eps,
                static_cast<int>(d_filter_size), static_cast<int>(d_wallfunction));
    if (ti == d_data->get_tistart()) {
        replay_write_local_stage("les-inverse-jacobian", ti, d_grid->getDA(), d_grid->getlAj());
    }

    //Constant Smag
""")
    source = insert(source, "    VecDestroy(&d_lLM);\n", """    replay_write_local_stage("les-lm", ti, da, d_lLM);
    replay_write_local_stage("les-mm", ti, da, d_lMM);
    VecDestroy(&d_lLM);
""")
    start = source.index("void LESModel::ComputeEddyViscosity()")
    end = source.index("PetscReal LESModel::integrate_testfilter_simpson(", start)
    model = source[start:end]
    model = insert(model, "    VecSet(d_lNu_t, 0);\n", """    VecSet(d_lNu_t, 0);
    ReplayLESField<PetscReal> strain(da, true);
    ReplayLESField<Cmpnts> stress_first(fda, true);
    ReplayLESField<Cmpnts> stress_last(fda, true);
""")
    model = insert(model, "                    lnu_t[k][j][i]=0;\n        \n            }\n", """                    lnu_t[k][j][i]=0;

                strain[k][j][i] = Sabs;
                double const twice_nu_t = 2.0 * lnu_t[k][j][i];
                stress_first[k][j][i] = Cmpnts{twice_nu_t * Sxx, twice_nu_t * Sxy, twice_nu_t * Sxz};
                stress_last[k][j][i] = Cmpnts{twice_nu_t * Syy, twice_nu_t * Syz, twice_nu_t * Szz};
            }
""")
    model = insert(model, "    VecMax(d_lNu_t, &p, &lmax_norm);\n", """    strain.write("les-strain");
    stress_first.write("les-stress-first");
    stress_last.write("les-stress-last");
    replay_write_local_stage("les-cs2", replay_les_old_ti, da, d_lCs);
    replay_write_local_stage("les-eddy-viscosity", replay_les_old_ti, da, d_lNu_t);
    VecMax(d_lNu_t, &p, &lmax_norm);
""")
    return source[:start] + model + source[end:]


def observe_rhs(source):
    anchor = (
        "    DMDAVecGetArray(fda, d_Visc3, &visc3);\n"
        "    \n"
        "    \n"
        "    if (d_les->useLES())"
    )
    source = insert(source, anchor, """    DMDAVecGetArray(fda, d_Visc3, &visc3);

    bool const observe_les = replay_les_old_ti >= 0;
    ReplayLESField<Cmpnts> sgs_i(fda, observe_les);
    ReplayLESField<Cmpnts> sgs_j(fda, observe_les);
    ReplayLESField<Cmpnts> sgs_k(fda, observe_les);

    if (d_les->useLES())""")
    for axis, index in zip("ijk", range(1, 4)):
        before = f"visc{index}[k][j][i].x += "
        offset = source.index(before)
        line = source.rfind("\n", 0, offset) + 1
        source = source[:line] + (
            f"                if (observe_les) sgs_{axis}[k][j][i] = visc{index}[k][j][i];\n"
        ) + source[line:]
    source = insert(source, "    DMDALocalToLocalBegin(fda, d_Div1, INSERT_VALUES, d_Div1);\n",
                    """    if (observe_les) {
        sgs_i.write("les-traction-i");
        sgs_j.write("les-traction-j");
        sgs_k.write("les-traction-k");
        replay_write_local_stage("les-advection-i", replay_les_old_ti, fda, d_Div1);
        replay_write_local_stage("les-advection-j", replay_les_old_ti, fda, d_Div2);
        replay_write_local_stage("les-advection-k", replay_les_old_ti, fda, d_Div3);
    }
    DMDALocalToLocalBegin(fda, d_Div1, INSERT_VALUES, d_Div1);
""")
    return insert(source, "    DMDALocalToLocalBegin(fda, d_Visc1, INSERT_VALUES, d_Visc1);\n", """    if (observe_les) {
        replay_write_local_stage("les-viscous-i", replay_les_old_ti, fda, d_Visc1);
        replay_write_local_stage("les-viscous-j", replay_les_old_ti, fda, d_Visc2);
        replay_write_local_stage("les-viscous-k", replay_les_old_ti, fda, d_Visc3);
        if (replay_les_old_ti == d_data->get_tistart()) {
            replay_write_local_stage("les-center-area-i", replay_les_old_ti, fda, Csi);
            replay_write_local_stage("les-center-area-j", replay_les_old_ti, fda, Eta);
            replay_write_local_stage("les-center-area-k", replay_les_old_ti, fda, Zet);
            replay_write_local_stage("les-face-inverse-jacobian-i", replay_les_old_ti, da, IAj);
            replay_write_local_stage("les-face-inverse-jacobian-j", replay_les_old_ti, da, JAj);
            replay_write_local_stage("les-face-inverse-jacobian-k", replay_les_old_ti, da, KAj);
        }
    }
    DMDALocalToLocalBegin(fda, d_Visc1, INSERT_VALUES, d_Visc1);
""")


def protect_dormant_probe(source):
    # Without savepoints, the native destructor otherwise passes two
    # indeterminate pointers to free(). Neither pointer is used by the solver.
    return insert(source, "    d_npoints = 0;\n", '''    d_npoints = 0;
    d_savecoor = nullptr;
    d_saveindx = nullptr;
''')


def configure_integrator(source):
    return insert(source, "    MatCreateSNESMF(d_snes, &J);\n", '''    MatCreateSNESMF(d_snes, &J);
    PetscReal replay_les_mffd_error = 0;
    PetscOptionsGetReal(PETSC_NULL, "-replay_les_mffd_error", &replay_les_mffd_error, PETSC_NULL);
    if (replay_les_mffd_error > 0) {
        MatMFFDSetFunctionError(J, replay_les_mffd_error);
    }
''').replace(
        "    SNESSetTolerances(d_snes, PETSC_DEFAULT, d_imp_free_tol,\n",
        '    PetscReal replay_les_atol = PETSC_DEFAULT;\n'
        '    PetscOptionsGetReal(PETSC_NULL, "-replay_les_snes_absolute_tolerance", &replay_les_atol, PETSC_NULL);\n'
        '    SNESSetTolerances(d_snes, replay_les_atol, d_imp_free_tol,\n',
    )


def build_les(base, output, jobs):
    from native_time import validate_build

    fixture = Path(__file__).resolve().parent
    original = fixture.parents[2] / "vwis2.0"
    time = json.loads((base.parent / "native_time.json").read_text())
    staged_diagnostics = base.parent / "diagnostic.json"
    diagnostic = json.loads(staged_diagnostics.read_text()) if staged_diagnostics.exists() else None
    build = validate_build(base, time["time_scheme"], diagnostic is not None,
                           bool(diagnostic and diagnostic["neumann_rhs_projection"]))
    require(build["original_source_sha256"] == {name: sha256(original / name) for name in UNITS} and
            time["source_header_sha256"] == sha256(original / "UData.h") and
            time["trace_header_sha256"] == sha256(fixture / "native_stage.H"),
            "base native executable differs from the original source or trace header")
    require(not (base.parent / "native_les.json").exists(), "base executable already traces LES")
    output.mkdir(parents=True)
    header = output / "native_les.H"
    header.write_bytes((fixture / header.name).read_bytes())
    link = json.loads((base.parent / "link.command.json").read_text())
    executable = output / (base.name + "_les")
    link = replace_argument(link, base, executable)
    patch = [(base.parent / "compat.patch").read_text()]
    objects = {Path(arg).name[:-2]: Path(arg) for arg in link if arg.endswith(".o")}
    commands = []
    for name, observe in (("FlowSolver.C", observe_flow), ("LESModel.C", observe_model),
                          ("RHSSolver.C", observe_rhs), ("PointProbe.C", protect_dormant_probe),
                          ("Integrator.C", configure_integrator)):
        obj = objects.pop(name)
        command = json.loads((obj.parent / f"{name}.command.json").read_text())
        previous = Path(command[command.index("-c") + 1])
        expected = patch_source(name, (original / name).read_text(), trace=True, time_scheme=time["time_scheme"])
        require(previous.read_text() == expected, f"base source differs from the documented time build: {name}")
        new = observe(expected)
        source = output / name
        source.write_text(new)
        patch.extend(difflib.unified_diff(expected.splitlines(True), new.splitlines(True),
                                          f"time-traced/{name}", f"les-observed/{name}"))
        commands.append((obj, name, source))
        link = replace_argument(link, obj, output / obj.name)
    (output / "compat.patch").write_text("".join(patch))
    (output / "original_sha256.json").write_text(json.dumps(build["original_source_sha256"], indent=2) + "\n")

    def compile_observer(command):
        obj, name, source = command
        compile_copy(obj.parent / base.name, output, name, source, original, fixture,
                     ["-I", str(fixture), "-include", str(header)])

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(compile_observer, commands))
    logged(link, output / "link.log")
    time["executable_sha256"] = sha256(executable)
    (output / "native_time.json").write_text(json.dumps(time, indent=2) + "\n")
    if diagnostic:
        (output / staged_diagnostics.name).write_bytes(staged_diagnostics.read_bytes())
        if diagnostic["neumann_rhs_projection"]:
            pressure_header = base.parent / "native_neumann_rhs.H"
            (output / pressure_header.name).write_bytes(pressure_header.read_bytes())
    (output / "native_les.json").write_text(json.dumps({
        "schema": 1,
        "executable_sha256": sha256(executable),
        "base_executable_sha256": sha256(base),
        "header_sha256": sha256(header),
        "patch_sha256": sha256(output / "compat.patch"),
        "reused_objects_sha256": {name: sha256(obj) for name, obj in objects.items()},
    }, indent=2) + "\n")
    print(executable)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path, help="retained native CN or BDF2 stage executable")
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    build_les(args.base.resolve(), args.build.resolve(), args.jobs)
