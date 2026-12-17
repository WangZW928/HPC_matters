#!/usr/bin/env python3
"""Check opt-in LES controls, wall metrics, and checkpoint compatibility."""

import argparse
import math
from pathlib import Path
import tempfile

from les_flow_audit import (
    accepted_rows,
    compare,
    compare_channel_restart,
    compare_flow_fields,
    make_channel_seed,
    require,
    run,
)


def header(path):
    return (path / "Header").read_text().splitlines()


def check_configuration(report, time, wall):
    config = report["les"]
    require(config.get("time_treatment") == time and config.get("wall_treatment") == wall,
            "LES treatment metadata differs from the selected controls")


def flow_audit(work, executable, launch):
    base = dict(steps=3, dt=.005, viscosity=.01, field_file="fields.csv", report_file="run.json")

    def flow(name, rejection=None, preserve=False, **options):
        return run(work, name, executable, launch, base, options, "avwis.", rejection, preserve)

    for control, value, invalid in (("les_time", "frozen", "lagged"), ("les_wall", "none", "damped")):
        flow(f"flow-unused-{control}", **{control: value}, rejection="require an LES model")
        flow(f"flow-invalid-{control}", les_model="smagorinsky", **{control: invalid}, rejection=control)

    native = dict(time_scheme="vwis_bdf2", nonlinear_solver="picard")
    for version, options in ((1, {}), (2, native)):
        path = work / f"legacy-{version}"
        split = flow(f"legacy-split-{version}", **options, stop_after=1, checkpoint_file=path)
        resumed = flow(f"legacy-resume-{version}", **options, restart_file=path)
        method = options.get("time_scheme", "coupled_cn")
        require(header(path)[0] == f"avwis-general-checkpoint-v{version}", "changed no-LES checkpoint format")
        accepted_rows(split, 0, 1, "none", method)
        accepted_rows(resumed, 1, 3, "none", method)

    frozen = {**native, "les_model": "smagorinsky", "les_cs2": .09}
    legacy = work / "legacy-3"
    legacy_explicit = work / "legacy-3-explicit"
    flow("frozen-split", **frozen, stop_after=1, checkpoint_file=legacy)
    explicit = flow("frozen-explicit", **frozen, les_time="frozen", les_wall="none",
                    stop_after=1, checkpoint_file=legacy_explicit)
    require(header(legacy) == header(legacy_explicit)
            and header(legacy)[0] == "avwis-general-checkpoint-v3", "changed frozen checkpoint format")
    check_configuration(explicit, None, None)
    frozen_resume = flow("frozen-resume", **frozen, les_time="frozen", les_wall="none", restart_file=legacy)
    accepted_rows(frozen_resume, 1, 3, "smagorinsky", "vwis_bdf2")

    treatments = dict(les_time="implicit", les_wall="mixing_length")
    active = {**frozen, **treatments}
    path = work / "implicit-wall"
    direct = flow("flow-direct", **active, verify_rollback=1)
    require(direct["rollback_verified"], "failed-step state and accepted LES fields were not checked")
    accepted_rows(direct, 0, 3, "smagorinsky", "vwis_bdf2")
    check_configuration(direct, "implicit", "mixing_length")
    split = flow("flow-split", **active, max_grid_size=2, stop_after=1, checkpoint_file=path)
    require(split["box_count"] != direct["box_count"], "restart did not change layouts")
    require(header(path)[0] == "avwis-general-checkpoint-v4"
            and "implicit mixing_length" in header(path), "checkpoint omits LES treatments")
    resumed = flow("flow-resume", **active, restart_file=path)
    accepted_rows(resumed, 1, 3, "smagorinsky", "vwis_bdf2")
    compare_flow_fields(work / "flow-direct/fields.csv", work / "flow-resume/fields.csv")

    for control, default in (("les_time", "frozen"), ("les_wall", "none")):
        flow(f"flow-change-{control}", **{**active, control: default}, restart_file=path,
             rejection="contract mismatch")
        flow(f"flow-enable-{control}", **{**frozen, control: treatments[control]}, restart_file=legacy,
             rejection="contract mismatch")
    flow("flow-disable-treatments", **frozen, restart_file=path, rejection="contract mismatch")
    flow("flow-disable-les", **native, restart_file=path, rejection="including LES controls")
    failed = work / "unpublished"
    flow("flow-rejected-step", **active, restart_file=path, checkpoint_file=failed,
         max_iterations=0, rejection="status=IterationLimit", preserve=True)
    require(not failed.exists(), "failed step published a checkpoint")


def affine_grid(path, shape, shear):
    nx, ny, nz = shape
    coordinates = [[], [], []]
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                x, y, z = i / nx, j / ny, k / nz
                for coordinate, value in zip(coordinates, (x, y + shear * x, z)):
                    coordinate.append(format(value, ".17g"))
    path.write_text(f"1\n{nx + 1} {ny + 1} {nz + 1}\n" +
                    "\n".join(" ".join(component) for component in coordinates) + "\n")


def check_wall_limiter(report, shape, shear):
    # The tilted planes are y-shear*x = 0 and 1. Distances to the
    # inlet, outlet and periodic seam are irrelevant, even in their first cells.
    nx, ny, nz = shape
    wall_distances = [min(j + .5, ny - j - .5) / (ny * math.hypot(1, shear))
                      for k in range(nz) for j in range(ny) for i in range(nx)]
    for row in report["series"]:
        fields = row["les"]
        grid_lengths = [cs2 * volume**(2/3) for cs2, volume in zip(fields["cs2"], report["volume"])]
        wall_lengths = [(.41 * d)**2 for d in wall_distances]
        require(any(a < b for a, b in zip(wall_lengths, grid_lengths))
                and any(a > b for a, b in zip(wall_lengths, grid_lengths)),
                "fixture did not exercise both sides of the limiter")
        eddy = [min(a, b) * strain for a, b, strain in
                zip(grid_lengths, wall_lengths, fields["strain_magnitude"])]
        compare(eddy, fields["eddy_viscosity"], "eddy viscosity on affine wall planes", tolerance=2e-11)


def channel_audit(work, executable, launch):
    shape, shear = (4, 6, 8), .4
    grid = work / "sheared-grid.dat"
    affine_grid(grid, shape, shear)
    seed = work / "seed.dat"
    make_channel_seed(seed, shape)
    base = dict(grid=grid, dt=.0002, viscosity=.01, steps=3, report="run.json",
                box_size=4, time_scheme="vwis_bdf2", nonlinear_solver="picard",
                vwis_zero_padded_restart=0)

    def channel(name, rejection=None, fresh=True, **options):
        return run(work, name, executable, launch,
                   {**base, **({"initial_faces": seed} if fresh else {})}, options, rejection=rejection)

    for control, value in (("les_time", "implicit"), ("les_wall", "mixing_length")):
        channel(f"channel-unused-{control}", **{control: value}, rejection="require an LES model")
        channel(f"channel-invalid-{control}", les_model="smagorinsky", **{control: "invalid"}, rejection=control)

    active = dict(les_model="smagorinsky", les_cs2=.25, les_time="implicit", les_wall="mixing_length")
    direct = channel("channel-direct", **active)
    direct_rows = accepted_rows(direct, 0, 3, "smagorinsky", "vwis_bdf2")
    check_configuration(direct, "implicit", "mixing_length")
    check_wall_limiter(direct, shape, shear)

    path = work / "channel-implicit-wall"
    channel("channel-split", **active, stop_after=1, checkpoint_file=path, box_size=3)
    resumed = channel("channel-resume", **active, fresh=False, restart_file=path)
    compare_channel_restart(direct_rows[1:], accepted_rows(resumed, 1, 3, "smagorinsky", "vwis_bdf2"))
    check_wall_limiter(resumed, shape, shear)
    channel("channel-change-wall", **{**active, "les_wall": "none"}, fresh=False,
            restart_file=path, rejection="contract mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", type=Path, required=True)
    parser.add_argument("--channel", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--mpi-exec")
    parser.add_argument("--ranks", type=int, default=1)
    args = parser.parse_args()
    if args.ranks < 1 or (args.ranks > 1 and not args.mpi_exec):
        parser.error("multiple ranks require --mpi-exec")
    launch = [args.mpi_exec, "-n", str(args.ranks)] if args.mpi_exec else []
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=args.work.resolve(), prefix="run-"))
    flow_audit(work, args.flow.resolve(), launch)
    channel_audit(work, args.channel.resolve(), launch)
    print(f"LES controls audit passed in {work}")


if __name__ == "__main__":
    main()
