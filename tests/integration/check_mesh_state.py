"""Independent VWiS fixtures, composite coverage and process-level failure checks."""
import json
import math
from pathlib import Path
import struct
from process_check import run_checked
import sys
import tempfile


def fixtures(directory):
    # Two length units per solver unit. Dummy columns deliberately differ.
    axes = ["9 7 5"]
    for d, n in enumerate((8, 6, 4)):
        for i in range(n+1):
            values = [999., 999., 999.]
            values[d] = 2*((1, -2, 4)[d]+(2, 3, 4)[d]*i/n)
            axes.append(" ".join(map(str, values)))
    (directory/"xyz").write_text("\n".join(axes))
    points = [(2*(1+i/4+j*k/96), -4+j, 8+2*k)
              for k in range(5) for j in range(7) for i in range(9)]
    data = [value for column in zip(*points) for value in column]
    (directory/"grid").write_text("1 9 7 5\n"+" ".join(map(str, data)))
    binary = struct.pack(f"=4i{len(data)}d", 1, 9, 7, 5, *data)
    (directory/"binary").write_bytes(binary)
    (directory/"short").write_bytes(binary[:-1])
    # At y=0 the seam residual is nonzero solely because sin(2*pi) rounds.
    wave = [(i/8, j/6+0.05*math.sin(i*math.pi/4)*math.sin(k*math.pi/2), k/4)
            for k in range(5) for j in range(7) for i in range(9)]
    (directory/"wave").write_text("1 9 7 5\n"+" ".join(str(x) for col in zip(*wave) for x in col))
    data[9*7*2+9*3+4] -= 0.6  # Reverse one interior edge.
    (directory/"fold").write_text("1 9 7 5\n"+" ".join(map(str, data)))
    (directory/"bad_axis").write_text("\n".join([*axes[:2], axes[1], *axes[3:]]))
    def single_block(name, nx, mapping):
        nodes = [mapping(i, j, k) for k in range(2) for j in range(2) for i in range(nx+1)]
        data = " ".join(str(x) for component in zip(*nodes) for x in component)
        (directory/name).write_text(f"1 {nx+1} 2 2\n"+data)

    single_block("large", 1, lambda i, j, k: ((2*i-1)*1e308, j*1e308, k*1e308))
    single_block("corner", 1, lambda i, j, k: (i+0.3*i*j*k, j, k))
    single_block("collapsed", 1, lambda i, j, k: (j+i*1e-18, j, k))
    for name, shift in (("checker", 0.), ("translated", 1e14)):
        single_block(name, 2, lambda i, j, k: (shift+i+(i==2)*0.5*(-1)**(j+k), j, k))

    # One ulp here is 1/64. Three ulps cannot be explained by rounding
    # four stored endpoint coordinates to the nearest FP64 number.
    single_block("ulp", 2, lambda i, j, k: (1.2e14+i+(i==2)*3/64*((j+k)%2), j, k))
    single_block("shifted", 2, lambda i, j, k: (1.2e14+i, j, k))
    (directory/"thin.in").write_text("avwis.n_cell=1 1 1\navwis.periodic=0 0 0\navwis.max_grid_size=2\n")
    for kind in ("grid", "binary", "xyz"):
        (directory/(kind+".in")).write_text(
            "avwis.n_cell = 8 6 4\navwis.periodic = 1 0 0\navwis.max_grid_size = 4\n"
            "avwis.velocity = 1 -2 0.5\navwis.pressure = 7\navwis.reference_length = 2\n"
            f"avwis.grid_format = {kind}\navwis.grid_file = {directory/kind}\n")


def minimum(stretch, refined):
    def volume(j, r):
        tau = 2*math.pi
        return 0.75/r**2*(1/(6*r)+stretch*(math.sin(tau*(j+1)/(6*r))-
                                          math.sin(tau*j/(6*r)))/tau)
    coarse = [volume(j, 1) for j in range(6)]
    return min(coarse + ([volume(j, 2) for j in range(2, 10)] if refined else []))


def main(tmp):
    args = sys.argv[1:]
    section = "all"
    if args[:1] == ["--only"]:
        section, args = args[1], args[2:]
        if section not in ("analytic", "files", "smr", "state", "invalid"):
            raise ValueError(section)
    flow, mesh, probe, sample, backend, ranks, *launcher = args
    fixtures(tmp)
    errors = []
    counts = dict(analytic=0, files=0, rejected=0, parents=0, rollbacks=0, special=0)
    residuals = dict(volume_error=0., area_error=0., flux_error=0., state_error=0.)

    def run(app, inputs, *overrides, reject=None):
        result = run_checked([*launcher, app, "--check", inputs, *overrides], timeout=60)
        reports = [line for line in result.stdout.splitlines() if line.startswith("AVWiS check ")]
        if reject:
            if result.returncode == 2 and not reports and "AVWiS error" in result.stdout and reject in result.stdout:
                counts["rejected"] += 1
                print(Path(app).name, "rejected", reject, flush=True)
                return
        elif result.returncode == 0 and len(reports) == 1:
            print(reports[0], flush=True)
            report = dict(item.split("=", 1) for item in reports[0].split()[2:])
            expected = dict(app=Path(app).name, backend=backend, ranks=ranks, precision="fp64")
            if all(report.get(k) == v for k, v in expected.items()):
                return report
        raise RuntimeError(f"{result.args}: exit {result.returncode}\n{result.stdout}")

    def measure(value, expected=0.):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("non-finite result")
        errors.append(abs(value-expected)/max(1., abs(expected)))

    def check(inputs, size, analytic=False, patch=False):
        args = [f"avwis.max_grid_size={size}"]
        if patch:
            args += ["avwis.refine_lo=2 1 1", "avwis.refine_hi=6 5 3"]
        refined = analytic or patch
        for app in (mesh, flow):
            result = run(app, inputs, *args)
            active = 416 if refined else 192
            expected = dict(levels=1+int(refined), cells=192, active_cells=active,
                            boxes={4: 4, 8: 1}[size], max_grid_size=size)
            if app == flow:
                # Coarse unique faces. Replace the whole covered block including
                # both boundary faces by the 8 x 8 x 4 fine block.
                faces = [192, 224, 192 if analytic else 240]
                if refined:
                    for d, width in enumerate((4, 4, 2)):
                        faces[d] += 256+256//(2*width) - (32+32//width)
                expected.update(pressure_cells=active, faces=",".join(map(str, faces)))
                for key in ("max_net_flux", "max_velocity_error", "max_pressure_error"):
                    measure(result[key])
            for key, value in expected.items():
                if str(value) != result[key]:
                    raise ValueError((key, value, result))
            measure(result["volume"], 24.)
            measure(result["min_volume"], minimum(0.35 if analytic else 0., refined))
            measure(result["max_closure"])
        fields = run(probe, inputs, *args)
        if int(fields["trials"]) != int(analytic):
            raise ValueError("trial coverage mismatch")
        measure(fields["field_error"])
        for key in residuals:
            value = float(fields[key])
            measure(value)
            residuals[key] = max(residuals[key], value)
        counts["analytic" if analytic else "files"] += 1
        for name, expected in (("parents", 32*refined), ("rollbacks", 2*analytic)):
            count = int(fields[name])
            if count != expected:
                raise ValueError((name, count, expected))
            counts[name] += count

    if section in ("all", "analytic", "smr", "state"):
        check(sample, 4, analytic=True)
        check(sample, 8, analytic=True)
    if section in ("all", "files", "smr"):
        check(tmp/"xyz.in", 4, patch=True)
    if section in ("all", "files"):
        check(tmp/"grid.in", 4)
        check(tmp/"binary.in", 8)
    for app in (mesh, flow) if section in ("all", "files", "invalid") else ():
        result = run(app, tmp/"grid.in", f"avwis.grid_file={tmp/'wave'}",
                     "avwis.reference_length=1", "avwis.periodic=1 1 1")
        measure(result["volume"], 1.)
        counts["special"] += 1
        measure(result["max_closure"])
        if app == flow:
            measure(result["max_net_flux"])
            measure(result["max_velocity_error"])
        # Only one face is warped. The prescribed diagonal adds 0.3/3
        # to the volume, the other diagonal would add 0.3/6.
        unit = ["avwis.reference_length=1", "avwis.n_cell=1 1 1", "avwis.periodic=0 0 0"]
        corner = run(app, tmp/"grid.in", *unit, f"avwis.grid_file={tmp/'corner'}")
        measure(corner["volume"], 1.1)
        counts["special"] += 1
        measure(corner["min_volume"], 1.1)
        measure(corner["max_closure"])
        if app == flow:
            for key in ("max_net_flux", "max_velocity_error", "max_pressure_error"):
                measure(corner[key])
        large = run(app, tmp/"grid.in", "avwis.n_cell=1 1 1", "avwis.reference_length=1e308",
                    f"avwis.grid_file={tmp/'large'}")
        measure(large["volume"], 2.)
        counts["special"] += 1
        shifted = run(app, tmp/"grid.in", "avwis.n_cell=2 1 1", "avwis.reference_length=1",
                      f"avwis.grid_file={tmp/'shifted'}")
        measure(shifted["volume"], 2.)
        counts["special"] += 1
        if section == "files":
            continue
        run(app, tmp/"grid.in", *unit, f"avwis.grid_file={tmp/'collapsed'}", reject="invalid metric")
        run(app, tmp/"thin.in", "avwis.length=1e-18 1 1", "avwis.shear=1", reject="invalid metric")
        for seam in ("checker", "translated", "ulp"):
            run(app, tmp/"grid.in", "avwis.n_cell=2 1 1", "avwis.reference_length=1",
                f"avwis.grid_file={tmp/seam}", reject="translation mismatch")
        run(app, tmp/"grid.in", "avwis.n_cell=2 1 1", "avwis.reference_length=3",
            f"avwis.grid_file={tmp/'ulp'}", reject="translation mismatch")
        run(app, sample, "avwis.stretch=0 1 0", reject="stretch")
        run(app, sample, "avwis.refine_hi=8 5 3", reject="interior patch")
        run(app, tmp/"xyz.in", f"avwis.grid_file={tmp/'bad_axis'}", reject="non-increasing")
        run(app, tmp/"grid.in", f"avwis.grid_file={tmp/'fold'}", reject="invalid metric")
        run(app, tmp/"grid.in", "avwis.periodic=1 1 0", reject="translation mismatch")
        run(app, tmp/"binary.in", f"avwis.grid_file={tmp/'short'}", reject="truncated")

    if max(errors) > 5e-12:
        raise ValueError(f"mesh/state error {max(errors)}")
    if section != "all":
        print(section, counts, residuals, max(errors))
        return
    tag = backend if (backend, ranks) in (("serial","1"), ("mpi","2")) else f"{backend}_{ranks}"
    values = dict(counts, **residuals, error=max(errors), complete=1)
    print("AVWiS metrics " + json.dumps({f"{tag}_{k}": v for k, v in values.items()}))


with tempfile.TemporaryDirectory() as folder:
    main(Path(folder))
