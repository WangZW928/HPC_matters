#!/usr/bin/env python3
"""Check AVWiS command help, input rejection and Cartesian outputs."""

import argparse
import math
from pathlib import Path
import subprocess
import tempfile


CARTESIAN = ("avwis.mode=solve", "avwis.n_cell=4 4 4", "avwis.is_periodic=1 1 1",
             "avwis.run_steps=1", "avwis.metadata_file=run.json")
MAC = ("nx=4", "ny=4", "nz=4", "steps=0", "laminar=1", "sample_interval=0",
       "report=run.json", "checkpoint=run.chk")


def run(executable, work, *args, launcher=()):
    command = [*launcher, str(executable), *args]
    return subprocess.run(command, cwd=work, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=30)


def require(condition, result):
    if not condition:
        raise AssertionError(f"{result.args} exited {result.returncode}\n{result.stdout}")


def unchanged(work, existing=()):
    found = {entry.name for entry in work.iterdir()}
    if found != set(existing):
        raise AssertionError(f"Expected only {existing} in {work}, found {sorted(found)}")


def help_flags(executable, work, topic):
    for args in (("-h",), ("missing-input-file", "--help")):
        result = run(executable, work, *args)
        require(result.returncode == 0 and "Usage" in result.stdout and topic in result.stdout
                and "strict_unused=0" in result.stdout and "Initializing AMReX" not in result.stdout,
                result)
        unchanged(work)


def rejects(executable, work, args, *keys, existing=(), file_keys=()):
    result = run(executable, work, *args, *(f"{key}=1" for key in keys))
    require(result.returncode != 0 and "unconsumed input parameters" in result.stdout
            and all(key in result.stdout for key in (*keys, *file_keys)), result)
    unchanged(work, existing)


def cartesian(executable, work):
    help_flags(executable, work, "avwis.mode")
    # Test both an input-file typo and command-line overrides in a nested namespace.
    (work / "inputs").write_text("\n".join((*CARTESIAN, "avwis.run_stpes=2", "")))
    rejects(executable, work, ("inputs",), "avwisbcs.enabeld", "avwis.mapping.epsilno",
            existing=("inputs",), file_keys=("avwis.run_stpes",))
    result = run(executable, work, "inputs", "avwis.strict_unused=0", "amrex.verbose=0",
                 "mlmg.verbose=0")
    require(result.returncode == 0 and "AVWiS warning:" in result.stdout
            and "avwis.run_stpes" in result.stdout and "mlmg.verbose" not in result.stdout
            and (work / "run.json").is_file(), result)
    legacy = work / "legacy"
    legacy.mkdir()
    legacy_args = tuple(arg.replace("avwis.", "vwis.", 1) for arg in CARTESIAN)
    rejects(executable, legacy, legacy_args, "vwis.run_stpes", "vwisbcs.enabeld")
    result = run(executable, legacy, *legacy_args, "vwis.run_stpes=2", "vwis.strict_unused=0")
    require(result.returncode == 0 and "AVWiS warning:" in result.stdout
            and "legacy vwis.*" in result.stdout and (legacy / "run.json").is_file(), result)


def contract(executable, work):
    args = ("avwis.mode=contract_base", "avwis.is_periodic=1 1 1", "avwis.max_grid_size=8",
            "avwis.run_stpes=1")
    warning = run(executable, work, *args)
    require(warning.returncode == 0 and "AVWiS warning:" in warning.stdout
            and "avwis.run_stpes" in warning.stdout, warning)
    error = run(executable, work, *args, "avwis.strict_unused=1")
    require(error.returncode != 0 and "unconsumed input parameters" in error.stdout
            and "avwis.run_stpes" in error.stdout, error)
    unchanged(work)


def flow(executable, work):
    help_flags(executable, work, "avwis.")
    rejects(executable, work,
            ("avwis.n_cell=4 4 4", "avwis.steps=1", "avwis.report_file=run.json",
             "avwis.field_file=fields.csv", "avwis.checkpoint_file=run.chk"),
            "avwis.pressure_max_iteratons", "avwis.time_schmee")


def ibm(executable, work):
    help_flags(executable, work, "ibm.surface")
    rejects(executable, work,
            ("ibm.surface=missing.inp", "ibm.output=run.csv", "ibm.n_cell=4 4 4",
             "ibm.prob_lo=0 0 0", "ibm.prob_hi=1 1 1", "ibm.moment_center=0.5 0.5 0.5",
             "ibm.steps=0", "ibm.dt=0.0002", "ibm.reference_area=1", "ibm.plot_interval=1",
             "ibm.plot_dir=plots"), "ibm.projection_tolerence", "ibm.max_grid_szie")


def mac(executable, work):
    help_flags(executable, work, "avwis_turbulent_channel")
    rejects(executable, work, MAC, "chnanel_gpus", "stpes")
    result = run(executable, work, *MAC, "strict_unused=0", "stpes=1", "amrex.verbose=0",
                 "mlmg.verbose=0")
    require(result.returncode == 0 and "AVWiS warning:" in result.stdout and "stpes" in result.stdout
            and "mlmg.verbose" not in result.stdout and (work / "run.chk").is_file(), result)


def native(executable, work, mac_executable):
    help_flags(executable, work, "initial_checkpoint=")
    seed = work / "seed"
    seed.mkdir()
    result = run(mac_executable, seed, *MAC)
    require(result.returncode == 0 and (seed / "run.chk").is_file(), result)
    rejects(executable, work,
            ("initial_checkpoint=seed/run.chk", "dt=0.0002", "steps=1", "report=run.json",
             "checkpoint_file=run.chk"), "pressure_max_iteratons", "stpes", existing=("seed",))


def bump(executable, work):
    help_flags(executable, work, "analytic_fixture")
    rejects(executable, work,
            ("analytic_fixture=1", "compact_report=1", "vwis_stencil=1", "dt=0.0002",
             "viscosity=0.01", "steps=3", "box_size=4", "report=run.json"),
            "pressure_max_iteratons", "stpes")


def domain(executable, work):
    args = (*CARTESIAN, "avwis.prob_lo=-1 2 0.25", "avwis.prob_hi=3 3 2.25")
    result = run(executable, work, *args, "avwis.checkpoint_file=run.chk")
    header = work / "run.chk" / "Header"
    require(result.returncode == 0 and header.is_file(), result)
    values = dict(line.split(maxsplit=1) for line in header.read_text().splitlines() if " " in line)
    assert [float(value) for value in values["prob_lo"].split()] == [-1, 2, 0.25]
    assert [float(value) for value in values["prob_hi"].split()] == [3, 3, 2.25]
    assert [float(value) for value in values["dx"].split()] == [1, 0.25, 0.5]
    result = run(executable, work, *args, "avwis.restart_file=run.chk")
    require(result.returncode == 0, result)

    errors = work / "errors"
    errors.mkdir()
    big = "1e308" if values["real_bytes"] == "8" else "3e38"
    for options, diagnostic in (
        (("avwis.prob_lo=-1 2",), "require three values each"),
        (("avwis.prob_hi=3 3 2.25 4",), "require three values each"),
        (("avwis.prob_hi=1 0 1",), "positive finite lengths"),
        (("avwis.prob_lo=0 0 2",), "positive finite lengths"),
        ((f"avwis.prob_lo=-{big} 0 0", f"avwis.prob_hi={big} 1 1"), "positive finite lengths"),
        (("avwis.prob_lo=-1 0 0", "avwis.mode=benchmark_cartesian"), "non-unit physical domain"),
        (("avwis.prob_hi=2 1 1", "avwis.coordinates=mapped"), "non-unit physical domain"),
        (("avwis.prob_hi=2 1 1", "avwis.time_integrator=implicit_trapezoidal",
          "avwis.initial_condition=periodic_vortex"), "non-unit physical domain"),
        (("avwis.restart_file=../run.chk",), "prob_lo"),
    ):
        result = run(executable, errors, *CARTESIAN, *options, "avwis.checkpoint_file=bad.chk")
        require(result.returncode != 0 and diagnostic in result.stdout, result)
        unchanged(errors)


def plot(executable, work, launcher=()):
    help_flags(executable, work, "avwis.plot_dir")
    errors = work / "errors"
    errors.mkdir()
    existing = errors / "existing"
    existing.mkdir()
    witness = existing / "original"
    witness.write_text("existing output\n")
    (errors / "dangling").symlink_to("missing")
    (errors / "alias").symlink_to("existing", target_is_directory=True)
    for options, diagnostic in (
        (("avwis.plot_dir=existing",), "destination already exists"),
        (("avwis.plot_dir=dangling/",), "destination already exists"),
        (("avwis.plot_dir=plots", "avwis.metadata_file=plots/run.json"), "overlaps another run path"),
        (("avwis.plot_dir=plots/last", "avwis.checkpoint_file=plots"), "overlaps another run path"),
        (("avwis.plot_dir=plots", "avwis.restart_file=plots/old"), "overlaps another run path"),
        (("avwis.plot_dir=plots", "avwis.c3_pressure_plot=plots"), "overlaps another run path"),
        (("avwis.plot_dir=alias/new", "avwis.restart_file=existing/new/old"), "overlaps another run path"),
        (("avwis.plot_dir=plots", "avwis.coordinates=mapped"), "requires Cartesian solve"),
    ):
        result = run(executable, errors, *CARTESIAN, *options, launcher=launcher)
        require(result.returncode != 0 and diagnostic in result.stdout
                and "sub-contract" not in result.stdout, result)
        unchanged(errors, ("existing", "dangling", "alias"))
        unchanged(existing, ("original",))
        assert witness.read_text() == "existing output\n"

    result = run(executable, work, *CARTESIAN, "avwis.plot_dir=plots/final/",
                 "avwis.prob_lo=-1 2 0.25", "avwis.prob_hi=3 3 2.25", "avwis.max_grid_size=2",
                 "avwis.run_steps=2", "avwis.dt=0.001", "avwis.body_force=1 2 3",
                 "amrex.async_out=1", launcher=launcher)
    directory = work / "plots" / "final"
    header_path = directory / "Header"
    require(result.returncode == 0 and header_path.is_file() and (work / "run.json").is_file(), result)
    header = header_path.read_text().splitlines()
    require(header[1:8] == ["5", "u", "v", "w", "P", "Phi", "3"]
            and math.isclose(float(header[8]), 0.002, rel_tol=1e-6) and header[9] == "0"
            and [float(value) for value in header[10].split()] == [-1, 2, 0.25]
            and [float(value) for value in header[11].split()] == [3, 3, 2.25]
            and header[14].strip() == "2" and header[-1] == "Level_0/Cell", result)
    description = (directory / "AVWiSFields.txt").read_text()
    require("P: accumulated discrete projection correction" in description
            and "Phi: most recent discrete projection correction" in description, result)
    level = directory / "Level_0"
    require(any(data.stat().st_size > 0 for data in level.glob("Cell_D_*")), result)
    # The VisMF header records per-box minima and maxima for all five components.
    cell_header = (level / "Cell_H").read_text().splitlines()
    bounds = [[float(value) for value in line.rstrip(",").split(",")]
              for line in cell_header if line.endswith(",")]
    expected = (0.002, 0.004, 0.006, 0, 0)
    require(len(bounds) == 16 and all(len(row) == len(expected) for row in bounds)
            and all(math.isclose(value, target, rel_tol=1e-6, abs_tol=1e-12)
                    for row in bounds for value, target in zip(row, expected)), result)
    unchanged(work / "plots", ("final",))

    result = run(executable, work, *CARTESIAN, "avwis.plot_dir=incremental",
                 "avwis.state_contract=face_authoritative", "avwis.pressure_contract=incremental_pressure",
                 launcher=launcher)
    require(result.returncode == 0, result)
    description = (work / "incremental" / "AVWiSFields.txt").read_text()
    require("P: cumulative discrete projection multiplier" in description
            and "Phi: last accepted projection increment" in description, result)


def main():
    audits = {check.__name__: check for check in (cartesian, contract, flow, ibm, mac, native, bump, domain, plot)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=audits)
    parser.add_argument("executable", type=Path)
    parser.add_argument("mac_executable", nargs="?", type=Path)
    parser.add_argument("--mpi-exec", type=Path)
    args = parser.parse_args()
    if (args.case == "native") != (args.mac_executable is not None):
        parser.error("the native case requires the MAC executable as its second executable")
    if args.mpi_exec and args.case != "plot":
        parser.error("--mpi-exec is available for the plot case")
    with tempfile.TemporaryDirectory(prefix=f"avwis-input-{args.case}-") as directory:
        extra = [args.mac_executable.resolve()] if args.mac_executable else []
        if args.mpi_exec:
            extra.append((str(args.mpi_exec.resolve()), "-n", "2"))
        audits[args.case](args.executable.resolve(), Path(directory), *extra)


if __name__ == "__main__":
    main()
