#!/usr/bin/env python3
"""Build a staged native diagnostic with the low-K flux from exterior nodes."""

import argparse
import difflib
import json
from pathlib import Path

from audit import require
from build import UNITS, logged
from bump_channel import provenance
from full_native import sha256

ANCHOR = "                        ubcs[k][j][i] = ucat[k][j][i];\n"
REFLECTION = "                            ucat[k][j][i].x = - ucat[k+1][j][i].x + 2*u.x;\n"
CARTESIAN_VELOCITY = """                            // Prescribe the same unit Cartesian inlet velocity
                            // as the physical exterior-face flux below.
                            if (d_inletprofile == 0 && !d_pseudo_periodic && d_inlet_flux < 0) {
                                u = Cmpnts{0, 0, 1};
                            }
"""
PROJECTION = """                        // Keep the primitive ghost computed above. The unit
                        // axial velocity transports through the exterior face.
                        if (d_inletprofile == 0 && !d_pseudo_periodic && d_inlet_flux < 0) {
                            Cmpnts const& p0 = coor[k][j-1][i-1];
                            Cmpnts const& p1 = coor[k][j-1][i];
                            Cmpnts const& p2 = coor[k][j][i];
                            Cmpnts const& p3 = coor[k][j][i-1];
                            ucont[k][j][i].z = 0.5 * (
                                (p2.x - p0.x) * (p3.y - p1.y) -
                                (p2.y - p0.y) * (p3.x - p1.x));
                        }
"""


def replace_argument(command, old, new):
    require(command.count(str(old)) == 1, f"original build command does not identify {old}")
    return [str(new) if arg == str(old) else arg for arg in command]


def compile_copy(base, output, name, source, original, fixture, extra_flags=()):
    command = json.loads((base.parent / f"{name}.command.json").read_text())
    require("-include" in command and "-c" in command and "-I" in command,
            "unexpected original compiler flags")
    previous_compat = Path(command[command.index("-include") + 1])
    compatibility = fixture / "ReplayCompat.H"
    require(sha256(previous_compat) == sha256(compatibility) and
            sha256(previous_compat.parent.parent / "legacy_snes/Petsc34Compat.H") ==
            sha256(fixture.parent / "legacy_snes/Petsc34Compat.H"),
            "archived native build used different PETSc compatibility headers")
    command = replace_argument(command, command[command.index("-c") + 1], source)
    command = replace_argument(command, command[command.index("-I") + 1], original)
    command = replace_argument(command, previous_compat, compatibility)
    command = replace_argument(command, base.parent / f"{name}.o", output / f"{name}.o")
    index = command.index("-c")
    command[index:index] = extra_flags
    logged(command, output / f"{name}.log")


def build_diagnostic(base, output, cartesian_inlet, eigen_include, relax_amg_coarse_grid):
    fixture = Path(__file__).resolve().parent
    original = fixture.parents[2] / "vwis2.0"
    base_hashes = provenance(base, corrected=True)
    require(base_hashes == {name: sha256(original / name) for name in UNITS},
            "base native executable was compiled against different original sources")
    base_patch = (base.parent / "compat.patch").read_text()
    require("BcsUtility.C" not in base_patch, "base executable already patches boundary code")
    source = original / "BcsUtility.C"
    method, anchor, rest = source.read_text().partition("PetscErrorCode BcsUtility::InflowFlux(PetscInt ti)")
    require(anchor and rest.count("double lFluxIn0=0, sumFluxIn0=0;") >= 1,
            "native inlet method signature or flux totals changed")
    type5, split, other = rest.partition("    // made just for subcritical levelset flow")
    require(split and type5.count(ANCHOR) == 1,
            "original type-5 ghost assignment changed")
    if cartesian_inlet:
        require(type5.count(REFLECTION) == 1, "original type-5 velocity reflection changed")
        type5 = type5.replace(REFLECTION, CARTESIAN_VELOCITY + REFLECTION)
    modified = method + anchor + type5.replace(ANCHOR, ANCHOR + PROJECTION) + split + other
    patch = "".join(difflib.unified_diff(source.read_text().splitlines(True), modified.splitlines(True),
                                         "original/BcsUtility.C", "projected-inlet/BcsUtility.C"))

    link = json.loads((base.parent / "link.command.json").read_text())
    executable = output / "vwis_projected_inlet_diagnostic"
    link = replace_argument(link, base, executable)

    output.mkdir(parents=True, exist_ok=False)
    staged = output / source.name
    staged.write_text(modified)
    (output / "compat.patch").write_text(base_patch + patch)
    (output / "original_sha256.json").write_text(json.dumps(base_hashes, indent=2) + "\n")
    rebuilt = [source.name]
    compile_copy(base, output, source.name, staged, original, fixture)
    if eigen_include is not None or relax_amg_coarse_grid:
        name = "PoissonSolver.C"
        original_poisson = (original / name).read_text()
        prefix, method, body = original_poisson.partition("void PoissonSolver::Projection()")
        old = "Vec JAj = d_grid->getlKAj();"
        require(method and body.count(old) == 1, "native J-face correction context changed")
        expected = prefix + method + body.replace(old, "Vec JAj = d_grid->getlJAj();")
        require((base.parent / name).read_text() == expected,
                "the base Poisson source differs from the documented J-face correction")
        staged_poisson = output / name
        flags = []
        modified_poisson = expected
        if eigen_include is not None:
            require((eigen_include / "Eigen/SparseLU").is_file(), "invalid Eigen3 include directory")
            header = output / "full_native_pressure.H"
            header.write_bytes((fixture / header.name).read_bytes())
            flags = ["-I", str(fixture), "-I", str(eigen_include), "-include", str(header)]
        if relax_amg_coarse_grid:
            coarse_setup = "    HYPRE_BoomerAMGSetMaxIter(d_precon_p,1);\n"
            require(expected.count(coarse_setup) == 1, "native AMG setup context changed")
            modified_poisson = expected.replace(
                coarse_setup, coarse_setup +
                "    // Relax the singular Neumann coarse system instead of factoring it.\n"
                "    HYPRE_BoomerAMGSetCycleRelaxType(d_precon_p, 6, 3);\n")
            coarse_patch = difflib.unified_diff(
                expected.splitlines(True), modified_poisson.splitlines(True),
                "projection-corrected/PoissonSolver.C", "coarse-relaxation/PoissonSolver.C")
            (output / "compat.patch").write_text(base_patch + patch + "".join(coarse_patch))
        staged_poisson.write_text(modified_poisson)
        compile_copy(base, output, name, staged_poisson, original, fixture, flags)
        rebuilt.append(name)
    for name in rebuilt:
        link = replace_argument(link, base.parent / f"{name}.o", output / f"{name}.o")
    (output / "base_objects_sha256.json").write_text(json.dumps(
        {name: sha256(base.parent / f"{name}.o") for name in UNITS if name not in rebuilt},
        indent=2) + "\n")
    (output / "diagnostic.json").write_text(json.dumps({
        "projected_inlet_flux": True, "cartesian_inlet_velocity": cartesian_inlet,
        "pressure_solver": "eigen_bordered_sparse_lu" if eigen_include else "native_hypre_gmres",
        "amg_coarse_grid_relaxation": "hybrid_symmetric_gauss_seidel" if relax_amg_coarse_grid else None,
        "base_executable_sha256": sha256(base),
        "direct_pressure_header_sha256": sha256(header) if eigen_include else None,
    }, indent=2) + "\n")
    logged(link, output / "link.log")
    print(executable)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path,
                        help="projection-corrected executable and retained build objects")
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--cartesian-inlet", action="store_true",
                        help="also reflect the native inlet ghost about Cartesian (0, 0, 1)")
    pressure = parser.add_mutually_exclusive_group()
    pressure.add_argument("--eigen-include", type=Path,
                          help="use Eigen SparseLU on the assembled native pressure system")
    pressure.add_argument("--relax-amg-coarse-grid", action="store_true",
                          help="use symmetric Gauss–Seidel on BoomerAMG's coarsest level")
    args = parser.parse_args()
    build_diagnostic(args.base.resolve(), args.build.resolve(), args.cartesian_inlet,
                     args.eigen_include.resolve() if args.eigen_include else None,
                     args.relax_amg_coarse_grid)
