"""Check the inlet flux, VTK output and restart identity of the installed example."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


def run(report, *args, error=None):
    result = subprocess.run([executable, example, "report=" + report, *args],
                            cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=90)
    if error:
        assert result.returncode and error in result.stdout, result.stdout
        assert not (root / report).exists()
        return
    assert result.returncode == 0, result.stdout
    data = json.loads((root / report).read_text())
    assert data["inlet_velocity"] == 0.35
    for state in data["series"]:
        assert abs(state["inlet_flux"] - 0.35) < 1.e-12
        assert abs(state["mass_imbalance"]) < 1.e-10
        assert state["boundary_flux_error"] < 1.e-12
    return data


executable, example = (str(Path(arg).resolve()) for arg in sys.argv[1:])
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    speed = "inlet_velocity=0.35"
    first = run("first.json", speed, "vtk_dir=vtk", "checkpoint_file=save", "stop_after=2")
    assert first["status"] == "CHECKPOINTED"
    assert abs(first["series"][0]["kinetic_energy"] - 0.35**2 / 2) < 1.e-12
    pieces = ET.parse(root / "vtk/flow.pvts").findall(".//Piece")
    assert pieces and all((root / "vtk" / p.attrib["Source"]).is_file() for p in pieces)
    last = run("last.json", speed, "restart_file=save")
    assert last["initial_step"] == 2 and last["status"] == "COMPLETED"
    run("changed.json", "restart_file=save", error="contract mismatch")
    run("negative.json", "inlet_velocity=-1", error="positive finite")
