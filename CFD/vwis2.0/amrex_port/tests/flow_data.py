"""Check imposed velocity, integrated forcing and continuation on a curved grid."""

import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def run(name, *args, error=None):
    path = root / name
    path.mkdir()
    command = [executable, "avwis.steps=3", "avwis.dt=.01", "avwis.viscosity=0",
               "avwis.field_file=fields.csv", "avwis.report_file=report.json", *args]
    result = subprocess.run(command, cwd=path, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=60)
    if error is not None:
        assert result.returncode and error in result.stdout, result.stdout
        assert not (path / "report.json").exists() and not (path / "fields.csv").exists()
        return
    assert result.returncode == 0, result.stdout
    with (path / "fields.csv").open() as source:
        rows = list(csv.DictReader(source))
    report = json.loads((path / "report.json").read_text())
    assert len(rows) == math.prod(report["n_cell"])
    return report, rows


def check_velocity(rows, expected):
    worst = max(abs(float(r[key]) - v) for r in rows for key, v in zip(("u", "v", "w"), expected))
    assert worst <= 1.e-12, worst


def audit():
    # Uniform inviscid flow tangent to the walls is an exact solution:
    # u(t) = u(0) + t*a. Use both tangential components and a warped mesh.
    force = "avwis.body_force=0.01 0 -0.02"
    for scheme in ("coupled_cn", "vwis_cn", "vwis_bdf2"):
        controls = [f"avwis.time_scheme={scheme}", force]
        report, rows = run(scheme, *controls, "avwis.initial_condition=zero")
        assert report["initial"]["energy"] == 0 and report["body_force"] == [.01, 0, -.02]
        check_velocity(rows, (.0003, 0., -.0006))
        first, _ = run(scheme + "-first", *controls, "avwis.initial_condition=zero",
                       "avwis.stop_after=2", "avwis.checkpoint_file=state")
        assert first["status"] == "CHECKPOINTED"
        restart = f"avwis.restart_file=../{scheme}-first/state"
        resumed, continued = run(scheme + "-last", *controls, restart, "avwis.max_grid_size=3")
        assert resumed["initial_step"] == 2 and resumed["status"] == "COMPLETED"
        check_velocity(continued, (.0003, 0., -.0006))
        run(scheme + "-reject", controls[0], restart, "avwis.body_force=0.01 0 0",
            error="contract mismatch")
        run(scheme + "-missing", controls[0], restart, error="contract mismatch")

    report, rows = run("uniform", "avwis.initial_velocity=.125 0 -.25",
                       "avwis.velocity_boundary=periodic periodic slip slip periodic periodic")
    assert report["initial_condition"] == "uniform"
    assert report["initial_velocity"] == [.125, 0, -.25]
    check_velocity(rows, (.125, 0., -.25))
    report, rows = run("periodic", "avwis.initial_velocity=.125 .0625 -.25", "avwis.periodic=1 1 1")
    check_velocity(rows, (.125, .0625, -.25))
    report, rows = run("rest", "avwis.initial_condition=zero")
    check_velocity(rows, (0., 0., 0.))
    run("short-grid", "avwis.n_cell=6 6", error="n_cell requires three")
    run("normal", "avwis.initial_velocity=0 1 0", error="wall-normal")
    run("shape", "avwis.body_force=0 1", error="three finite")
    run("conflict", "avwis.initial_condition=zero", "avwis.initial_velocity=1 0 0",
        error="initial_velocity")
    run("ambiguous", "avwis.initial_condition=zero", "avwis.restart_file=missing", error="restart_file")
    for flag in ("energy_constraint", "audit_energy_budget", "local_conservation"):
        run(flag, force, f"avwis.{flag}=1", error="body_force")


if __name__ == "__main__":
    executable = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="avwis-data-") as directory:
        root = Path(directory)
        audit()
