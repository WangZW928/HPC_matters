"""Additional failure paths. Do not count a timeout or launcher failure as a rejection."""
from pathlib import Path
import sys

from process_check import run_checked


def rejected(command, message):
    result = run_checked(command, timeout=30)
    output = result.stdout
    if (result.returncode != 2 or "AVWiS error" not in output or message not in output
            or "AVWiS check " in output):
        raise RuntimeError(f"{command}: exit {result.returncode}\n{output}")


flow, mesh, inputs, *launcher = sys.argv[1:]
if not launcher:
    boundary = str(Path(inputs).parents[1]/"boundary"/"inputs")
    for app in (flow, mesh):
        for option in ("avwis.pressure=+1.0", "avwis.length=1e80 1e80 1e80",
                       "avwis.length=1e-85 1e-85 1e-85"):
            result = run_checked([app, "--check", inputs, "amrex.verbose=0", option], timeout=30)
            if result.returncode != 0 or result.stdout.count("AVWiS check ") != 1:
                raise RuntimeError(result.stdout)
        for option in ("amr.max_level=2", "amr.max_grid_size=4", "amr.totally_fake_typo=999",
                       "geometry.typo=0", "mlmg.verbose=0", "particles.typo=0", "eb2.typo=0",
                       "sensei.typo=0", "fab.not_used=1"):
            rejected([app, "--check", inputs, option], "unknown input")
        rejected([app, "--check", inputs, "avwis.pressure=+-1"], "invalid number")
        for invalid in ("1e-325", "1e-308x", "1e400"):
            rejected([app, "--check", inputs, f"avwis.pressure={invalid}"], "invalid number")
        rejected([app, "--check", boundary, "avwis.periodic=2 0 1"], "periodic entries")
        rejected([app, "--check", boundary, "avwis.bc.yhi.velocity=0 1 0"], "tangential")
        rejected([app, "--check", inputs, "avwsi.max_grid_size=4"], "unknown input: avwsi.max_grid_size")
        rejected([app, "--check", inputs, "n_cell=1.5"], "unknown input: n_cell")
        rejected([app, "--check", inputs, "avwis.typo=1"], "unknown input: avwis.typo")
        rejected([app, "--check", inputs, "--steps", "1"], "--steps")
        rejected([app, "--check", inputs, "--unknown"], "--unknown")
        rejected([app, "--check", inputs, "avwis.max_grid_size=8 #comment", "avwis.steps=1"],
                 "expected key=value")
        rejected([app, "--check", inputs + ".missing"], "cannot read")
    rejected([flow, "--check", boundary, "avwis.bc.xlo.velocity=-1 0 0",
              "avwis.velocity=1e13 0 0"], "negative balance target")
    # The run profile accepts zero pressure only. A parsed subnormal must
    # reach that check as a nonzero value.
    vortex = str(Path(inputs).parents[1]/"runtime"/"vortex")
    rejected([flow, "--check", vortex, "avwis.pressure=4.9406564584124654e-324"],
             "zero initial pressure")
    for length, pressure in (("1e80", "1e80"), ("1e-85", "1e-70"), ("1", "4.9406564584124654e-324")):
        result = run_checked([flow, "--check", boundary, f"avwis.pressure={pressure}",
                              "avwis.length="+" ".join([length]*3)], timeout=30)
        lines = [s for s in result.stdout.splitlines() if s.startswith("AVWiS check ")]
        if result.returncode or len(lines) != 1:
            raise RuntimeError(result.stdout)
        report = dict(item.split("=", 1) for item in lines[0].split()[2:])
        if not 0 <= float(report["max_pressure_error"]) <= 5.e-12*min(1.,float(pressure)):
            raise ValueError(report)
else:
    # The colon syntax below is for Open MPI / Hydra multi-program launches.
    probe = Path(flow).with_name("test_mesh_state" + Path(flow).suffix)
    two = [*launcher[:2], "2", *launcher[3:], str(probe)]
    result = run_checked([*two, "--agreed-failure", inputs], timeout=30)
    output = result.stdout
    if (result.returncode or "AVWiS error: injected collective rejection" not in output
            or "AVWiS check " in output
            or any(output.splitlines().count(f"returned rank={rank} rc=2") != 1 for rank in (0, 1))):
        raise RuntimeError(f"collective rejection did not return on both ranks: {output}")
    result = run_checked([*two, "--local-failure", inputs], timeout=30)
    if (result.returncode == 0 or "AVWiS fatal on rank 1: injected local failure" not in result.stdout
            or "AVWiS check " in result.stdout):
        raise RuntimeError(f"local failure did not terminate the job: {result.stdout}")
    version = run_checked([launcher[0], "--version"], timeout=10).stdout
    if not any(tag in version for tag in ("Open MPI", "OpenRTE", "HYDRA")):
        print("Unrecognized multi-program launcher")
        sys.exit(77)
    mpiexec, *flags = launcher
    one = [*flags, flow, "--check", inputs]
    for second in (one + ["avwis.max_grid_size=0"], one + ["avwis.periodic=1 0 0"],
                   [*flags, "env", "AMREX_DEFAULT_INIT=avwis.steps=1", flow, "--check", inputs],
                   [*flags, "env", "AMREX_DEFAULT_INIT=FILE=" + inputs, flow, "--check", inputs]):
        rejected([mpiexec, *one, ":", *second], "all ranks")
    rejected([mpiexec, *one, "avwis.max_grid_size=8\n--unknown", ":",
              *one, "avwis.max_grid_size=8", "--unknown"], "all ranks")
