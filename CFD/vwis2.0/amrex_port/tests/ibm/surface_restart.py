"""Restart stationary IBM surface observations across decompositions and backends."""

import argparse
import math
from pathlib import Path
import re
import shutil
import struct
import tempfile

from cylinder_audit import CASES, EPS_DIVERGENCE, INTEGER_COLUMNS, check, close, rows, run
from surface_flow_audit import compare_tecplot, read_frame
from surface_output_audit import FIELDS


def command(exe, ranks):
    prefix = [] if ranks == 1 else ["mpiexec", "-n", str(ranks)]
    return prefix + [str(exe.resolve()), str(CASES/"stretched_box.in"),
                     "ibm.surface="+str(CASES/"stretched_box.ucd"), "ibm.y_stretch=0"]


def velocities(path):
    """Read the one-box reference velocity directly from the accepted AMReX plot."""
    level = path/"Level_0"
    records = re.findall(r"FabOnDisk:\s+(\S+)\s+(\d+)", (level/"Cell_H").read_text())
    check(len(records) == 1, "reference plot must have exactly one FAB")
    name, offset = records[0]
    with (level/name).open("rb") as stream:
        stream.seek(int(offset))
        header = stream.readline().decode("ascii").strip()
        check(header.startswith("FAB ") and "8 7 6 5 4 3 2 1" in header and
              header.endswith("((0,0,0) (15,15,7) (0,0,0)) 6"), "reference FAB format")
        return struct.unpack("<6144d", stream.read(6144*8))


def moments(fields, donor):
    i, j, k = donor
    check(0 <= i < 16 and 0 <= j < 16, "nonperiodic donor outside domain")
    cell = i+16*j+256*(k % 8)
    u = [[field[cell+2048*d] for d in range(3)] for field in fields]
    return ([math.fsum(v[d] for v in u) for d in range(3)] +
            [math.fsum(v[d]*v[d] for v in u) for d in range(3)] +
            [math.fsum(v[d]*v[(d+1) % 3] for v in u) for d in range(3)])


def snapshot(path, n, forced, frame, fields=None):
    """Check face values and all individual, unweighted donor moments."""
    check("surface-statistics-v1" in (path/"Header").read_text(), "missing statistics contract")
    check('"SurfaceHistory" ' in (path/"Manifest").read_text(), "missing history inventory")
    lines = (path/"SurfaceHistory").read_text().splitlines()
    header = lines[0].split()
    check(len(header) == 9 and header[0] == "avwis-surface-v1" and
          list(map(float, header[1:])) == [n, n+1, max(0, n-1), n+1, n, n*.004, 12, forced],
          f"{path}: saved frame and driver steps differ")
    check(len(lines) == 13+forced, "missing or extra records")
    for record, reference in zip(lines[1:13], frame):
        values = list(map(float, record.split()))
        check(len(values) == 10, "wrong saved face width")
        for field, value in zip(["count"]+FIELDS[:9], values):
            close(value, reference[field], 3.e-8 if field == "p" else 3.e-10, field)
    sites = {}
    maximum = 0.
    for line in lines[13:]:
        data = line.split()
        point = tuple(map(int, data[:3]))
        check(len(data) == 45 and point not in sites, "invalid or duplicate site")
        values = tuple(map(float, data[18:]))
        check(all(map(math.isfinite, values)), "nonfinite moments")
        sites[point] = (tuple(map(float, data[3:18])), values)
        if fields is not None:
            check(len(fields) == n, "wrong number of independent samples")
            for j in range(3):
                donor = tuple(map(int, data[9+3*j:12+3*j]))
                for saved, expected in zip(values[9*j:9*j+9], moments(fields, donor)):
                    maximum = max(maximum, abs(saved-expected))
                    # At most four products and sums, possibly fused on device.
                    close(saved, expected, 4.e-15, f"{point}, donor {donor}", rtol=2.e-15)
    if fields is not None:
        print(f"{path.name} step={n} moment entries={27*len(sites)} max error={maximum:.3e}")
    return sites


def compare_sites(reference, observed):
    check(reference.keys() == observed.keys(), "forcing sites changed across restart")
    maximum = 0.
    for point, (geometry, expected) in reference.items():
        actual_geometry, actual = observed[point]
        check(geometry == actual_geometry, f"{point}: stencil changed across restart")
        for a, b in zip(actual, expected):
            maximum = max(maximum, abs(a-b))
            close(a, b, 3.e-9, f"{point}: accumulated donor moment")
    print(f"restart moment max error={maximum:.3e}")


def replace_history(path, lines):
    # Recompute the ordinary inventory for deliberately malformed fixtures.
    # Each of these tests must reach semantic validation, past file integrity.
    history = path/"SurfaceHistory"
    manifest = path/"Manifest"
    entries = manifest.read_text().splitlines()
    index, = [i for i, line in enumerate(entries) if line.startswith('"SurfaceHistory" ')]
    if lines is None:
        history.unlink()
        del entries[index]
    else:
        payload = ("\n".join(" ".join(line) for line in lines)+"\n").encode("ascii")
        history.write_bytes(payload)
        checksum = 14695981039346656037
        for byte in payload:
            checksum = ((checksum ^ byte)*1099511628211) % (1 << 64)
        entries[index] = f'"SurfaceHistory" {len(payload)} {checksum}'
    manifest.write_text("\n".join(entries)+"\n")


def negatives(work, target, seed, wall):
    def reject(label, restart, diagnostic, observe=True, extra=()):
        opts = ["ibm.surface_interval=1", "ibm.surface_dir=rejected"] if observe else []
        run(target + wall + opts + [f"ibm.restart={restart}", "ibm.steps=4",
            "ibm.output=failed.csv", "ibm.checkpoint=failed"] + list(extra), work, label, diagnostic)
        for name in ("rejected", "failed.csv", "failed"):
            check(not (work/name).exists(), f"{label}: published {name} after error")

    reject("disabled", seed, "incompatible format", observe=False)
    reject("controls", seed, "incompatible format", extra=["ibm.roughness_size=0.002"])
    run(target + wall + ["ibm.output=plain.csv", "ibm.steps=0", "ibm.checkpoint=plain"],
        work, "plain")
    check(not (work/"plain"/"SurfaceHistory").exists() and
          "surface-statistics-v1" not in (work/"plain"/"Header").read_text(),
          "disabled checkpoint contains statistics")
    reject("enabled", "plain", "incompatible format")

    invalid = "Invalid IBM surface history"
    for label, row, column, value, message in [
            ("damage", 0, 0, "", "integrity mismatch"),
            ("missing", 0, 0, "", "missing or unexpected surface history"),
            ("version", 0, 0, "avwis-surface-v2", invalid),
            ("negative", 0, 8, "-1", invalid),
            ("huge", 0, 7, str(2**62), invalid),
            ("face-count", 1, 0, "0", invalid),
            ("history", 0, 3, "2", invalid),
            ("timestamp", 0, 6, "0.02", "surface checkpoint step, time or output mismatch"),
            ("written", 0, 4, "4", invalid),
            ("duplicate", 0, 0, "", invalid),
            ("bad-donor", 13, 9, "65536", invalid),
            ("bad-square", 13, 21, "-1", invalid),
            ("nonfinite", 13, 18, "nan", invalid)]:
        broken = shutil.copytree(work/seed, work/label)
        lines = [line.split() for line in (broken/"SurfaceHistory").read_text().splitlines()]
        if label == "damage":
            (broken/"SurfaceHistory").unlink()
        else:
            if label == "duplicate":
                lines[14] = lines[13][:]
            else:
                lines[row][column] = value
            replace_history(broken, None if label == "missing" else lines)
        reject(label, label, message)


def compare_flow(actual, expected, split, *, same_layout):
    # The projection reports the true residual recomputed from corrected
    # fluxes. Its CG iteration count can differ with reduction order.
    print(f"same_layout={same_layout} split={split} step={actual['step']} (reference,chain) " +
          " ".join(f"{key}={expected[key]},{actual[key]}" for key in (
              "projection_iterations", "initial_divergence", "divergence",
              "wall_flux_error", "inlet_flux", "outlet_flux")))
    for row in (actual, expected):
        check(0 <= row["projection_iterations"] <= 1000, "projection iteration cap")
        check(0 <= row["divergence"] <= min(row["initial_divergence"], EPS_DIVERGENCE),
              "projection divergence exceeds tolerance or increased")
        close(row["wall_flux_error"], 0, 1.e-14, "wall flux")
        close(row["inlet_flux"], .8*4*2, 1.e-13, "inlet flux")
        close(row["outlet_flux"], row["inlet_flux"], 4*4*2*EPS_DIVERGENCE+1.e-13,
              "global mass balance")
    for key, value in actual.items():
        if not same_layout and key == "projection_iterations":
            continue
        atol = 0 if key in INTEGER_COLUMNS else 3.e-8
        if key in ("divergence", "wall_flux_error", "outlet_flux"):
            atol = 2.e-10
        close(value, expected[key], atol, key)


def audit(work, source, target, full):
    for split in (0, 2):
        wall = ["ibm.wallfunction=1", "ibm.roughness_size=0.001"] if split else []
        ref, seed, resumed = [f"{label}{split}" for label in ("ref", "seed", "resumed")]

        def simulate(cmd, label, final, box, extra, interval=1):
            run(cmd + wall + [f"ibm.output={label}.csv", f"ibm.steps={final}",
                f"ibm.max_grid_size={box}", f"ibm.surface_dir={label}-stats",
                f"ibm.surface_interval={interval}", f"ibm.checkpoint={label}"] + extra,
                work, label)
            return rows(work/(label+".csv"))

        original = simulate(source, ref, 4, 16, ["ibm.plot_interval=1", "ibm.plot_dir="+ref+"-plot"])
        before = simulate(source, seed, split, 4, [], interval=3)
        after = simulate(target, resumed, 4, 8,
                         ["ibm.restart="+seed, "ibm.surface_format=tecplot"],
                         interval=3 if split else 1)
        check(len(original) == 5 and len(before) == split+1 and len(after) == 4-split,
              "incorrect number of flow steps")
        frames = []
        for n, (actual, expected) in enumerate(zip(before+after, original)):
            check(actual["step"] == expected["step"] == n, "missing or duplicated step")
            compare_flow(actual, expected, split, same_layout=False)
            frames.append(read_frame(work/(ref+"-stats")/f"surface{n:06d}_0.csv", n, actual["forced"]))
        output = work/(resumed+"-stats")
        check({path.name for path in output.iterdir()} ==
              {f"surface{n:06d}_0.dat" for n in range(split+1, 5)}, "incorrect surface resume point")
        for n in range(split+1, 5):
            compare_tecplot(output/f"surface{n:06d}_0.dat", n, frames[n])
        fields = [velocities(work/(ref+"-plot")/f"plt{n:05d}") for n in range(1, 5)]
        forced = original[-1]["forced"]
        expected = snapshot(work/ref, 4, forced, frames[-1], fields)
        snapshot(work/seed, split, forced, frames[split], [] if not split else None)
        compare_sites(expected, snapshot(work/resumed, 4, forced, frames[-1]))
        if split:
            # Isolate restart from changes in layout, rank count and backend.
            # This control retains exact comparison of every integer column.
            prefix = simulate(source, "fixed-seed", split, 16, [])
            suffix = simulate(source, "fixed-resumed", 4, 16, ["ibm.restart=fixed-seed"])
            check(len(prefix) == split+1 and len(suffix) == 4-split, "fixed layout time levels")
            for actual, reference in zip(prefix+suffix, original):
                compare_flow(actual, reference, split, same_layout=True)
            compare_sites(expected, snapshot(work/"fixed-resumed", 4, forced, frames[-1]))
        if split and full:
            negatives(work, target, seed, wall)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True, help="uninterrupted and checkpoint writer")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--resume-exe", type=Path, help="reader, default to --exe")
    parser.add_argument("--resume-ranks", type=int, help="reader ranks, default to --ranks")
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="include malformed checkpoint tests")
    args = parser.parse_args()
    if args.resume_ranks is None:
        args.resume_ranks = args.ranks
    if min(args.ranks, args.resume_ranks) < 1:
        parser.error("rank counts must be positive")
    with tempfile.TemporaryDirectory(dir=args.work_root.resolve()) as directory:
        audit(Path(directory), command(args.exe, args.ranks),
              command(args.resume_exe or args.exe, args.resume_ranks), args.full)
    print("Stationary surface checkpoint and restart passed")
