"""Additional failure paths. Do not count a timeout or launcher failure as a rejection."""
import subprocess
import sys


def rejected(command, message):
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=30)
    output = result.stdout
    if (result.returncode <= 0 or "AVWiS error" not in output or message not in output
            or "AVWiS check " in output):
        raise RuntimeError(f"{command}: exit {result.returncode}\n{output}")


flow, mesh, inputs, *launcher = sys.argv[1:]
if not launcher:
    for app in (flow, mesh):
        rejected([app, "--check", inputs, "--steps", "1"], "--steps")
        rejected([app, "--check", inputs, "--unknown"], "--unknown")
        rejected([app, "--check", inputs, "avwis.max_grid_size=8 #comment", "avwis.steps=1"],
                 "expected key=value")
        rejected([app, "--check", inputs + ".missing"], "cannot read")
else:
    # The colon syntax below is for Open MPI / Hydra multi-program launches.
    version = subprocess.run([launcher[0], "--version"], text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=10).stdout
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
