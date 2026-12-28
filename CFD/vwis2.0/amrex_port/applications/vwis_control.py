#!/usr/bin/env python3
"""Run a fresh AVWiS case from the supported subset of VWiS control.dat."""

import math
import os
from pathlib import Path
import re
import shlex
import sys


def controls(argv):
    words = shlex.split(Path("control.dat").read_text(), comments=True) + argv
    options = {}
    for key, value in zip(words[::2], words[1::2]):
        if not key.startswith("-") or key in options or not value:
            raise ValueError(f"expected a unique -option value pair at {key!r}")
        options[key] = value
    if len(words) % 2:
        raise ValueError(f"missing value or unsupported flag: {words[-1]}")
    if "-rstart" in options:
        raise ValueError("-rstart selects a PETSc restart, even at 0. Import it separately.")
    return options


def read_inputs(path):
    # Inspect only flat inputs. The executable still reads the original file.
    params = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        line = line.partition("#")[0].strip()
        if not line:
            continue
        key, sep, value = map(str.strip, line.partition("="))
        if not sep or "=" in value or not value or key == "FILE" or key in params:
            raise ValueError(f"{path}:{number}: expected one unique assignment per line")
        if key.split(".")[-1] in {"restart", "restart_file", "stop_after"}:
            raise ValueError(f"{key}: use the native application for restarts or partial runs")
        params[key] = value
    return params


def application(params):
    prefixes = {k.split(".")[0] for k in params if "." in k}
    families = prefixes & {"actuator", "ibm", "avwis", "vwis"}
    if {"nx", "ny", "nz", "retau"} <= params.keys():
        families.add("mac")
    if "initial_checkpoint" in params:
        families.add("native")
    if len(families) != 1:
        raise ValueError("expected inputs for one AVWiS application")
    family = families.pop()
    if family in {"avwis", "vwis"}:
        mode = params.get(family + ".mode")
        if mode is None and family == "avwis":
            return "avwis_general_flow", "avwis.", "steps"
        if mode in {"solve", "case_lid_cavity", "benchmark_cartesian", "benchmark_physical_channel"}:
            return "avwis", family + ".", "run_steps"
        raise ValueError(f"{mode}: use the native driver for this mode")
    if family == "mac":
        return "avwis_turbulent_channel", "", "steps"
    if family == "native":
        return "avwis_vwis_turbulent_channel", "", "steps"
    return f"avwis_{family}_flow", family + ".", "steps"


def integer(text, lower, upper):
    if not re.fullmatch(r"[+]?[0-9]+", text) or not lower <= int(text) <= upper:
        raise ValueError(f"expected integer in [{lower}, {upper}], got {text!r}")
    return int(text)


def positive(text):
    number = float(text)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"expected a finite positive number, got {text!r}")
    return number


def ibm_options(options, params):
    if "ibm.bodies" in params:
        return {}  # No global aliases for per-body controls.
    values = {}
    if "-imm" in options:
        mode = integer(options.pop("-imm"), 1, 3)
        # The old interface modes apply only to the regular fluid projection.
        values.update(legacy_imm=str(mode), projection_scheme="legacy_regular",
                      regular_start="uniform", load_scheme="legacy_faces", momentum_scheme="legacy_cn")
        for key, value in values.items():
            if params.get("ibm." + key, value) != value:
                raise ValueError(f"-imm conflicts with ibm.{key}")
        if "-second_order" in options:
            integer(options.pop("-second_order"), 1, 1)
    if "-body" in options:
        integer(options.pop("-body"), 1, 1)
    for name in ("fsi", "rfsi"):
        if "-" + name in options:
            values[name] = str(integer(options.pop("-" + name), 0, 1))
    fsi = values.get("fsi", params.get("ibm.fsi", "0")) == "1"
    rfsi = values.get("rfsi", params.get("ibm.rfsi", "0")) == "1"
    if fsi and rfsi:
        raise ValueError("select either -fsi or -rfsi")
    if rfsi and "legacy_imm" in values:
        raise ValueError("-imm selects regular projection, which does not support rotation")
    if not (fsi or rfsi) and "-str" in options:
        integer(options.pop("-str"), 1, 1)
    if "-char_length_ibm" in options:
        values["char_length_ibm"] = str(positive(options.pop("-char_length_ibm")))
    if fsi or rfsi:
        for name in ("str", "str_tol", "mu_s", "damp", "red_vel" if fsi else "rotdir"):
            if "-" + name in options:
                text = options.pop("-" + name)
                if name == "str":
                    text = str(integer(text, 1, 2147483647))
                elif name == "rotdir":
                    text = str(integer(text, 0, 2))
                elif not math.isfinite(float(text)):
                    raise ValueError(f"invalid -{name}")
                else:
                    text = str(float(text))
                values[name] = text
    axes = ("-dgf_x", "-dgf_y", "-dgf_z")
    if fsi and any(k in options for k in axes):
        if not all(k in options for k in axes):
            raise ValueError("provide -dgf_x, -dgf_y and -dgf_z together")
        values["dgf"] = " ".join(str(integer(options.pop(k), 0, 1)) for k in axes)
    return values


def command(argv):
    options = controls(argv)
    path = Path(options.pop("-avwis_input", "inputs")).absolute()
    if "-totalsteps" not in options:
        raise ValueError("set -totalsteps N explicitly (fresh run, N + 1 advances)")
    params = read_inputs(path)
    exe, prefix, steps = application(params)
    # main.C advances for ti = 0 through ti = tisteps, inclusive.
    count = integer(options.pop("-totalsteps"), 0, 2147483645) + 1
    args = {steps: str(count)}
    if "-dt" in options:
        args["dt"] = str(positive(options.pop("-dt")))
    if "-ren" in options and prefix:
        args["viscosity"] = str(positive(1.0 / positive(options.pop("-ren"))))
    if prefix == "ibm.":
        args.update(ibm_options(options, params))
    elif "-imm" in options:
        integer(options.pop("-imm"), 0, 0)
    if options:
        raise ValueError("unsupported control option(s) for " + exe + ": " + ", ".join(options))
    return [str(Path(__file__).resolve().with_name(exe)), str(path),
            *(f"{prefix}{key}={value}" for key, value in args.items())]


def main(argv):
    if argv in (["--help"], ["-h"]):
        print(__doc__)
        print("Usage: test_ [--dry-run] [-option value ...]")
        print("Set -totalsteps N in control.dat for N + 1 advances from step zero.")
        print("Put the native case in inputs or select it with -avwis_input FILE.")
        return
    preview = argv[:1] == ["--dry-run"]
    cmd = command(argv[1:] if preview else argv)
    if preview:
        print(" ".join(shlex.quote(arg) for arg in cmd))
        return
    # Keep the original MPI process and device binding. Do not nest mpiexec.
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (ValueError, OSError, OverflowError) as error:
        sys.exit(f"test_: {error}")
