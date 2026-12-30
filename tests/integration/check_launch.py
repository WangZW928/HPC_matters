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
    for app in (flow, mesh):
        result = run_checked([app, "--check", inputs, "amr.max_level=0", "mlmg.verbose=0",
                                 "tiny_profiler.verbose=0", "fab.verbose=0"], timeout=30)
        if result.returncode != 0 or result.stdout.count("AVWiS check ") != 1:
            raise RuntimeError(result.stdout)
        rejected([app, "--check", inputs, "avwsi.max_grid_size=4"], "unknown input: avwsi.max_grid_size")
        rejected([app, "--check", inputs, "n_cell=1.5"], "unknown input: n_cell")
        rejected([app, "--check", inputs, "avwis.typo=1"], "unknown input: avwis.typo")
        rejected([app, "--check", inputs, "--steps", "1"], "--steps")
        rejected([app, "--check", inputs, "--unknown"], "--unknown")
        rejected([app, "--check", inputs, "avwis.max_grid_size=8 #comment", "avwis.steps=1"],
                 "expected key=value")
        rejected([app, "--check", inputs + ".missing"], "cannot read")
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
