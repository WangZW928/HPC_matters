"""Compare accepted 3-D translating-wall projections across the first mask change.

The diagnostic apertures use exact polygon geometry. The production face
mobility is a gap model. Neither the aperture diagnostic nor the momentum
remap test certifies a full-step wall impulse or wall-work balance.
"""
import argparse
import json
from pathlib import Path
import tempfile

from cylinder_audit import CASES, PERIOD, rows, run
from load_audit import require
from regular_translation_restart import LIMITS, field
from swept_flow_audit import audit, peak

MODES = {"default": (), "coupled": ("ibm.open_sweep=1", "ibm.mirror_remap=1"),
         "mirror": ("ibm.mirror_remap=1",)}
FIELDS = ("Velocity", "Pressure", "Fx", "Fy", "Fz")


def disabled(path, report, previous):
    """Check the old contract with the new option absent and explicitly off."""
    turn = report["steps"]//4
    amplitude = report["threshold"]+report["offset"]
    common = [str(CASES/"oscillating_cylinder.in"), "ibm.surface=../cylinder.ucd",
              f"ibm.dt={PERIOD/report['steps']}", f"ibm.motion_amplitude=0 {amplitude} 0"]
    launch = report["command"]
    source = path/f"{turn-1}.chk"
    flags = (source/"Header").read_text().splitlines()[5]
    require("open-sweep" not in flags, "default checkpoint changed")
    if previous:
        run(launch[:-1]+[str(previous.resolve()), *common, f"ibm.steps={turn-1}",
                         "ibm.output=previous.csv", "ibm.checkpoint=previous.chk"], path, "previous")
        source = path/"previous.chk"
        require((source/"Header").read_text().splitlines()[5] == flags, "previous contract differs")
    run(launch+common+[f"ibm.restart={source.name}", "ibm.open_sweep=0", f"ibm.steps={turn+1}",
                       "ibm.output=disabled.csv", "ibm.checkpoint=disabled.chk"], path, "disabled")
    saved = path/"disabled.chk"
    require((saved/"Header").read_text().splitlines()[5] == flags, "disabled checkpoint changed")
    errors = {name: peak(field(saved, name)-field(path/f"{turn+1}.chk", name)) for name in FIELDS}
    for key, error in errors.items():
        require(error <= LIMITS[key], f"disabled option changed {key}")
    return errors


def invalid_options(path, command):
    base = command+[str(CASES/"static_cylinder.in"), "ibm.surface=../cylinder.ucd", "ibm.steps=0"]
    for name, flags, message in (
        ("alone", ["ibm.open_sweep=1"], "open_sweep requires ibm.mirror_remap=1"),
        ("invalid", ["ibm.open_sweep=2"], "open_sweep requires 0 or 1"),
        ("rotating", [*MODES["coupled"], "ibm.rotor_omega=1"], "open_sweep requires a single translating")
    ):
        run(base+flags+[f"ibm.output={name}.csv"], path, name, message)


def measure(report, path, require_reaction=False):
    values = {}
    for record, high in zip(report["difference"], report["high"]):
        n = record["step"]
        a, b = [rows(path/name/f"{n}.csv", require_reaction=require_reaction)[-1] for name in ("low", "high")]
        data = dict(new=max(s["new_relative_rate"] for s in high["links"][:2]),
                    old=max(s["old_relative_rate"] for s in high["links"][:2]))
        for name in ("pressure_force_y", "viscous_force_y", "Cl", "Cd"):
            data[name] = b[name]-a[name]
        if require_reaction:
            for axis in "xyz":
                key = f"reaction_force_{axis}"
                data[key] = b[key]-a[key]
            data["reaction_power"] = sum(b[f"reaction_force_{d}"]*b[f"velocity_{d}"] -
                                         a[f"reaction_force_{d}"]*a[f"velocity_{d}"] for d in "xyz")
        for name in ("flow_term", "opening_term", "relative", "linear"):
            data[name] = record["residuals"][name]["patch"]["max_rate"]
        data["high_relative"] = high["residuals"]["relative"]["patch"]["max_rate"]
        data["divergence"] = max(a["divergence"], b["divergence"])
        values[high["phase"]] = data
    # An improvement at a single endpoint can coexist with a larger
    # signed impulse. Keep all three comparisons over the same two steps.
    dt = PERIOD/report["steps"]
    values["pair"] = {}
    keys = ("pressure_force_y", "viscous_force_y", "Cl", "Cd")
    if require_reaction:
        keys += ("reaction_force_x", "reaction_force_y", "reaction_force_z", "reaction_power")
    for key in keys:
        a, b = values["turn"][key], values["return"][key]
        values["pair"][key] = dict(peak=max(abs(a), abs(b)), signed=dt*(a+b),
                                   absolute=dt*(abs(a)+abs(b)))
    return values


def restart(path, report):
    """Compare a continuous trajectory with a restart just before release."""
    n = report["steps"]//4
    amplitude = report["threshold"]+report["offset"]
    base = report["command"]+[str(CASES/"oscillating_cylinder.in"), "ibm.surface=../cylinder.ucd",
                              f"ibm.dt={PERIOD/report['steps']}", f"ibm.motion_amplitude=0 {amplitude} 0",
                              f"ibm.steps={n+1}"]
    run(base+[*MODES["coupled"], "ibm.output=direct.csv", "ibm.checkpoint=direct.chk"], path, "direct")
    resumed = base+[f"ibm.restart={n-1}.chk", "ibm.max_grid_size=8"]
    run(resumed+[*MODES["coupled"], "ibm.output=split.csv", "ibm.checkpoint=split.chk"], path, "split")
    run([arg for arg in resumed if not arg.startswith("ibm.steps=")]+[f"ibm.steps={n}", *MODES["coupled"],
         "ibm.output=turn.csv", "ibm.checkpoint=turn.chk"], path, "turn")
    require("mirror-remap-v1 open-sweep-v1" in (path/"direct.chk"/"Header").read_text().splitlines()[5],
            "missing sweep checkpoint marker")
    run(resumed+["ibm.mirror_remap=1", "ibm.open_sweep=0", "ibm.output=wrong.csv"],
        path, "wrong", "incompatible format")
    run(resumed+[*MODES["coupled"], "ibm.n_cell=56 32 4", "ibm.output=grid.csv"],
        path, "grid", "incompatible format")
    expected = rows(path/"direct.csv")[-2:]
    actual = rows(path/"split.csv")
    require([r["step"] for r in actual] == [n, n+1], "restart lost mask switch")
    errors = {}
    for name in FIELDS:
        a = field(path/"direct.chk", name)
        errors["turn_"+name] = peak(field(path/f"{n}.chk", name)-field(path/"turn.chk", name))
        require(errors["turn_"+name] <= LIMITS[name], f"layout changed {name} at release")
        for label in ("split", str(n+1)):
            errors[label+"_"+name] = peak(a-field(path/(label+".chk"), name))
            require(errors[label+"_"+name] <= LIMITS[name], f"layout changed {name}")
    for key in ("pressure_force_y", "viscous_force_y", "Cd", "Cl"):
        errors[key] = max(abs(x[key]-y[key]) for x, y in zip(actual, expected))
        require(errors[key] < 1.e-8, f"layout changed {key}")
    return errors


def compare(args, work):
    summary = dict(steps=args.steps, modes={}, coupled_options=MODES["coupled"])
    for mode, flags in MODES.items():
        if args.quick and mode not in ("default", "coupled"):
            continue
        path = work/mode
        path.mkdir()
        print("mode", mode, flush=True)
        reaction = getattr(args, "require_reaction", False) and mode != "default"
        if reaction:
            flags += ("ibm.interface_reaction=1",)
        report = audit(args, path, flags)
        values = measure(report, path, require_reaction=reaction)
        summary["modes"][mode] = values
        print(mode, values, flush=True)
        if mode == "default":
            summary["disabled"] = disabled(path/"high", report, args.previous)
            invalid_options(path/"high", report["command"])
        if mode == "coupled":
            summary["restart"] = restart(path/"high", report)
        (work/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    candidate = summary["modes"]["coupled"]
    for name in ("default", "mirror"):
        if name not in summary["modes"]:
            continue
        control = summary["modes"][name]
        require(0 < candidate["turn"]["new"] < 1.e-3*control["turn"]["new"],
                f"ineffective opening treatment or disabled face versus {name}")
        require(candidate["turn"]["relative"] < 1.e-3*control["turn"]["relative"],
                f"aperture-weighted local rate did not improve versus {name}")
        for key in ("pressure_force_y", "viscous_force_y", "Cl", "Cd"):
            ref, result = control["pair"][key], candidate["pair"][key]
            fraction = 0.25 if key == "viscous_force_y" else 0.1
            require(result["peak"] < fraction*ref["peak"] and result["absolute"] < fraction*ref["absolute"],
                    f"unresolved two-step jump in {key} versus {name}")
    print("open_sweep checks complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--steps", type=int, choices=(64, 128), default=64)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--quick", action="store_true", help="omit the mirror-only control")
    parser.add_argument("--require-reaction", action="store_true",
                        help="record and compare reaction in the mirror and coupled cases")
    parser.add_argument("--previous", type=Path, help="previous executable for old-format restart")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--work", type=Path)
    destination.add_argument("--work-root", type=Path)
    parser.set_defaults(coarse=None)
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("require positive ranks")
    if args.work:
        args.work.resolve().mkdir(parents=True)
        compare(args, args.work.resolve())
    else:
        with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as dirname:
            compare(args, Path(dirname))
