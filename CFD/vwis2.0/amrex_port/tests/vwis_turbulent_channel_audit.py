#!/usr/bin/env python3
"""Transfer the evolved MAC channel to both native VWiS time integrators."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


MAC_SOURCE_FIELDS = ("run_id", "step", "time", "dt", "mac_max_divergence",
                     "mac_bulk_velocity", "mac_kinetic_energy")
MAC_TRANSFER_ERRORS = ("plane_moment_max_scaled_error", "wall_shear_max_scaled_error")


def mac_source_identity(source):
    require(isinstance(source, dict) and set(source) == set(MAC_SOURCE_FIELDS + MAC_TRANSFER_ERRORS),
            "invalid MAC source metadata fields")
    require(isinstance(source["run_id"], str) and bool(source["run_id"])
            and type(source["step"]) is int and source["step"] >= 0
            and all(type(source[key]) in (int, float) and math.isfinite(source[key])
                    for key in MAC_SOURCE_FIELDS[2:])
            and source["dt"] > 0 and source["time"] == source["step"]*source["dt"]
            and source["mac_max_divergence"] >= 0 and source["mac_kinetic_energy"] >= 0,
            "invalid MAC source identity")
    for key in MAC_TRANSFER_ERRORS:
        error = source[key]
        require(type(error) in (int, float) and 0 <= error <= 5e-12 and math.isfinite(error),
                f"invalid MAC import diagnostic {key}")
    # Independent imports reduce the native moments in their own execution
    # order. Keep the validated errors in the report, outside source identity.
    return {key: source[key] for key in MAC_SOURCE_FIELDS}


def check_mac_restart_source(saved, resumed):
    mac_source_identity(saved)
    mac_source_identity(resumed)
    require(resumed == saved, "native continuation changed its saved MAC provenance")


def launch(work, label, executable, arguments, rejection=None, report_name="run.json"):
    directory = work / label
    directory.mkdir()
    command = [str(executable), *arguments, f"report={report_name}"]
    (directory / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    log = directory / "run.log"
    with log.open("w") as output:
        process = subprocess.run(command, cwd=directory, stdout=output, stderr=subprocess.STDOUT,
                                 timeout=90, env={**os.environ, "OMP_NUM_THREADS": "1"})
    report = directory / report_name
    if rejection:
        require(process.returncode != 0 and rejection in log.read_text() and not (directory/"run.json").exists()
                and not list(report.parent.glob(report.name + ".staging-*")),
                f"{label} did not reject before publishing a report. See {log}")
        return None
    require(process.returncode == 0, f"{label} failed. See {log}")
    return json.loads(report.read_text())


def close(a, b):
    return math.isclose(a, b, rel_tol=5e-12, abs_tol=5e-12)


def audit_transfer(mac, native, shape, backend, method):
    require(native["schema"] == "avwis-vwis-turbulent-channel-v1" and native["status"] == "COMPLETED"
            and native["shape"] == shape and native["backend"] == backend
            and native["nonlinear_solver"] == "newton_gmres"
            and native["pressure_preconditioner"] == "geometric_mg"
            and native["time_scheme"] == method and native["streamwise_acceleration"] == 1
            and native["viscosity"] == mac["nu"], f"{method} run contract changed")
    config = native["les"]
    require(config["model"] == "smagorinsky" and config["time_treatment"] == "implicit"
            and config["wall_treatment"] == "mixing_length" and config["cs2"] == mac["cs"]**2,
            f"{method} did not apply the requested SGS closure")
    source = mac_source_identity(native["initial_checkpoint"])
    require(source["run_id"] == mac["run_id"] and source["step"] == mac["step"]
            and source["dt"] == mac["dt"] and native["dt"] == .0004 and native["dt"] != mac["dt"]
            and source["time"] == mac["time"], "wrong MAC endpoint or native time-step reset")
    require(native["y_faces"] == mac["y_face"] and native["y_centers"] == mac["y_center"],
            "wall-normal physical mesh changed during transfer")
    expected, actual = mac["final"], native["series"][0]
    require(actual["step"] == 0 and actual["time"] == actual["pressure_time"] == actual["pressure_linf"] == 0,
            "native time or pressure inherited the MAC history")
    require(actual["max_divergence"] <= native["solver_options"]["divergence_tolerance"],
            "transferred flux lost discrete continuity")
    for key in ("bulk_velocity", "kinetic_energy", "fluctuation_kinetic_energy",
                "wall_gradient_lower", "wall_gradient_upper", "wall_shear_lower", "wall_shear_upper"):
        require(close(actual[key], expected[key]), f"transferred {key} differs from MAC")
    require(set(actual["center"]) == set(expected["center"]) == {"u","v","w","uu","vv","ww","uv"},
            "incomplete plane moment schema")
    for key, values in actual["center"].items():
        require(len(values) == len(expected["center"][key]) == shape[1]
                and all(close(a, b) for a, b in zip(values, expected["center"][key])),
                f"transferred plane moment {key} differs from MAC")


def audit_steps(native, method):
    rows = native["series"]
    require([row["step"] for row in rows] == list(range(6)), f"{method} accepted steps missing")
    require([row["step"] for row in rows if "center" in row] == [0, 2, 4, 5],
            f"{method} sampling interval or final sample missing")
    options = native["solver_options"]
    dt = native["dt"]
    dual_height = native["native_dual_height"]
    widths = native["native_dual_dy"]
    require(len(widths) == native["shape"][1] and min(widths) > 0 and close(sum(widths), dual_height),
            "invalid native wall-normal dual quadrature")
    for row in rows[1:]:
        step = row["step"]
        bdf2 = method == "vwis_bdf2" and step > 1
        require(row["time_scheme"] == ("vwis_bdf2" if bdf2 else "vwis_cn")
                and row["time_coefficient"] == (1.5 if bdf2 else 1)
                and math.isclose(row["time"], dt*step, abs_tol=1e-15, rel_tol=0)
                and math.isclose(row["pressure_time"], dt*(step if bdf2 else step-.5), abs_tol=1e-15, rel_tol=0),
                f"{method} step {step} used the wrong native update")
        initial, final = row["initial_residual_l2"], row["final_residual_l2"]
        require(row["advance_status"] == "Converged"
                and row["linear_iterations"] > 0 and row["nonlinear_evaluations"] > 0
                and 0 <= final <= options["absolute_tolerance"]+options["relative_tolerance"]*initial
                and 0 <= row["max_divergence"] <= options["divergence_tolerance"]
                and row["max_boundary_flux_error"] == 0
                and 0 < row["advance_seconds"] < math.inf,
                f"{method} step {step} failed the solve, continuity or wall-flux contract")
        previous = rows[step-1]
        increment = row["native_dual_bulk_velocity"]-previous["native_dual_bulk_velocity"]
        wall = row["wall_shear_upper"]-row["wall_shear_lower"]
        if bdf2:
            increment = 1.5*increment-.5*(previous["native_dual_bulk_velocity"]-rows[step-2]["native_dual_bulk_velocity"])
        else:
            wall = .5*(wall+previous["wall_shear_upper"]-previous["wall_shear_lower"])
        balance = row["native_momentum"]
        require(close(balance["storage_rate"], increment/dt) and close(balance["wall_rate"], wall/dual_height)
                and balance["body_acceleration"] == 1 and abs(balance["residual"]) <= 1e-8
                and close(balance["residual"], balance["storage_rate"]-balance["wall_rate"]-1),
                f"{method} step {step} did not close the native dual-volume streamwise budget")
        les = row["les"]
        require(les["time"] == rows[step-1]["time"] and les["eddy_viscosity_max"] > 0
                and les["modeled_dissipation"] > 0 and les["boundary_work"] == les["outlet_work"] == 0,
                f"{method} step {step} has incorrect incoming SGS diagnostics")
    require(rows[-1]["pressure_linf"] > 0 and abs(rows[-1]["bulk_velocity"]-rows[0]["bulk_velocity"]) > 1e-7
            and rows[-1]["fluctuation_kinetic_energy"] > 0 and rows[-1]["center"] != rows[0]["center"],
            f"{method} did not evolve a turbulent velocity and pressure")


def audit_restart(work, vwis, checkpoint, direct):
    saved = work / "native.chk"
    split = launch(work, "native-split", vwis,
                   [f"initial_checkpoint={checkpoint}", "dt=0.0004", "steps=5", "stop_after=2",
                    "sample_interval=2", "box_size=8", "time_scheme=vwis_bdf2", f"checkpoint_file={saved}"])
    require(split["status"] == "CHECKPOINTED" and split["stop_after"] == 2 and split["initial_step"] == 0,
            "split run used the wrong native bounds")
    require((saved / "State/Fx_previous_H").is_file(), "native BDF2 checkpoint lacks the previous face field")
    resumed = launch(work, "native-resumed", vwis,
                     [f"restart_file={saved}", "steps=5", "sample_interval=2", "box_size=12"])
    require(resumed["status"] == "COMPLETED" and resumed["initial_step"] == 2 and resumed["stop_after"] == 5
            and resumed["initialization"] == "native_checkpoint" and resumed["run_id"] == split["run_id"]
            and resumed["time_scheme"] == split["time_scheme"] == direct["time_scheme"]
            and resumed["les"] == split["les"] == direct["les"],
            "native continuation lost the provenance, time method or SGS contract")
    check_mac_restart_source(split["initial_checkpoint"], resumed["initial_checkpoint"])
    require(mac_source_identity(split["initial_checkpoint"]) == mac_source_identity(direct["initial_checkpoint"]),
            "independent MAC imports used different source identities")
    geometry_keys = ("shape", "lx", "lz", "stretch", "retau", "viscosity",
                     "streamwise_acceleration", "y_faces", "y_centers")
    for key in geometry_keys:
        require(resumed[key] == split[key] == direct[key], f"native continuation changed the physical control {key}")
    for row, reference in zip(resumed["series"], direct["series"][2:]):
        require(all(row[key] == reference[key] for key in ("step", "time", "pressure_time")),
                "native continuation replayed startup or used a different accepted clock")
        for key in ("bulk_velocity", "native_dual_bulk_velocity", "wall_shear_lower", "wall_shear_upper"):
            require(close(row[key], reference[key]), f"native continuation changed {key}")
        if "native_momentum" in row:
            require(row["time_coefficient"] == 1.5 and abs(row["native_momentum"]["residual"]) <= 1e-8
                    and abs(row["native_momentum"]["storage_rate"]-reference["native_momentum"]["storage_rate"]) <= 1e-8,
                    "resumed BDF2 momentum budget lost its previous state")
        if "center" in row:
            for key, plane in row["center"].items():
                require(all(close(a, b) for a, b in zip(plane, reference["center"][key])),
                        f"native continuation changed plane moment {key}")
    launch(work, "native-reject-dt", vwis, [f"restart_file={saved}", "steps=5", "dt=0.0005"],
           rejection="contract mismatch")
    launch(work, "native-reject-alias", vwis, [f"restart_file={saved}", "steps=5", f"checkpoint_file={saved}"],
           rejection="paths must be separate")
    launch(work, "native-reject-early-stop", vwis, [f"restart_file={saved}", "steps=1"],
           rejection="restart step is beyond the requested stop")

    protected = saved / "State/P_H"
    saved_pressure_header = protected.read_bytes()
    for name, link in (("report-symlink", lambda alias: alias.symlink_to(protected)),
                       ("report-hardlink", lambda alias: os.link(protected, alias))):
        alias = work / name
        link(alias)
        launch(work, "native-reject-"+name, vwis, [f"restart_file={saved}", "steps=5"],
               rejection="paths must be separate", report_name=alias)
        require(protected.samefile(alias) and protected.read_bytes() == saved_pressure_header,
                f"{name} or checkpoint changed after the rejected alias")

    malformed = work / "malformed.chk"
    shutil.copytree(saved, malformed)
    channel = malformed / "Channel"
    original = channel.read_text().split()
    header = malformed / "State/Header"
    lines = header.read_text().splitlines(keepends=True)
    wrong = original.copy()
    wrong[2] = "256"
    channel.write_text(" ".join(wrong) + "\n")
    launch(work, "native-reject-mesh-mismatch", vwis, [f"restart_file={malformed}", "steps=5"],
           rejection="contract mismatch between Channel and State/Header")
    lines[6] = lines[6].replace(" ".join(original), " ".join(wrong))
    dimensions = lines[7].split()
    dimensions[0] = wrong[2]
    lines[7] = " ".join(dimensions) + " \n"
    header.write_text("".join(lines))
    launch(work, "native-reject-short-payload", vwis, [f"restart_file={malformed}", "steps=5"],
           rejection="pressure payload is too short for its grid")
    wrong = original.copy()
    wrong[8] = "0"
    channel.write_text(" ".join(wrong) + "\n")
    launch(work, "native-reject-physics", vwis, [f"restart_file={malformed}", "steps=5"],
           rejection="invalid physical grid or options")


def check_help(executable):
    for flag in ("-h", "--help"):
        help_run = subprocess.run([str(executable), flag], capture_output=True, text=True, timeout=10)
        require(help_run.returncode == 0 and "initial_checkpoint=" in help_run.stdout
                and "restart_file=" in help_run.stdout and "Initializing AMReX" not in help_run.stdout,
                f"{flag} failed to print usage before AMReX initialization")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mac", type=Path, required=True)
    parser.add_argument("--vwis", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run-", dir=args.work.resolve()))
    shape = [19, 18, 13]
    check_help(args.vwis.resolve())
    checkpoint = work / "projected.chk"
    mac = launch(work, "mac", args.mac.resolve(),
                 ["nx=19", "ny=18", "nz=13", "steps=40", "dt=0.0005", "sample_interval=10",
                  "guard_interval=10", "samples=none", f"checkpoint={checkpoint}"])
    require(mac["guard_passed"] is True and mac["backend"].lower() == args.backend
            and mac["step"] == 40 and mac["final"]["fluctuation_kinetic_energy"] > 0,
            "MAC checkpoint does not contain evolved projected turbulence")
    digest = hashlib.sha256(checkpoint.read_bytes()).digest()
    for method in ("vwis_cn", "vwis_bdf2"):
        native = launch(work, method, args.vwis.resolve(),
                        [f"initial_checkpoint={checkpoint}", "dt=0.0004", "steps=5", "sample_interval=2",
                         "box_size=8", f"time_scheme={method}"])
        audit_transfer(mac, native, shape, args.backend, method)
        audit_steps(native, method)
    audit_restart(work, args.vwis.resolve(), checkpoint, native)
    require(digest == hashlib.sha256(checkpoint.read_bytes()).digest(), "native driver modified its input checkpoint")
    print(f"Native VWiS turbulent channel audit passed in {work}")


if __name__ == "__main__":
    main()
