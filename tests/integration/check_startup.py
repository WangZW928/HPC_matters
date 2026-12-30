"""Exercise the actual launchers and count physical faces independently of AMReX."""
from pathlib import Path
import subprocess
import sys


def main():
    flow, mesh, inputs, backend, ranks, *launcher = sys.argv[1:]
    n = (16, 12, 8)
    cells = n[0] * n[1] * n[2]
    errors = []
    checks = 0

    def run(app, args, reject=None):
        nonlocal checks
        result = subprocess.run([*launcher, app, *args], text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=120)
        reports = [line for line in result.stdout.splitlines() if line.startswith("AVWiS check ")]
        if reject is not None:
            ok = result.returncode > 0 and not reports and "AVWiS error" in result.stdout and reject in result.stdout
        else:
            ok = result.returncode == 0 and len(reports) == 1
        if not ok:
            raise RuntimeError(f"{result.args}: exit {result.returncode}\n{result.stdout}")
        checks += 1
        if reports:
            print(reports[0], flush=True)
            return dict(field.split("=", 1) for field in reports[0].split()[2:])

    for app in (flow, mesh):
        for size, periodic, options in (
            (8, (1, 0, 1), []),
            (32, (1, 0, 1), ["avwis.max_grid_size=32"]),
            (8, (1, 0, 0), ["avwis.periodic=1 0 0"]),
            (8, (0, 1, 0), ["avwis.periodic=0 1 0"]),
            (4, (0, 0, 0), ["avwis.max_grid_size=4", "avwis.periodic=0 0 0"]),
        ):
            report = run(app, ["--check", inputs, *options])
            boxes = 1
            for length in n:
                boxes *= (length + size - 1) // size
            expected = dict(app=Path(app).name, backend=backend, precision="fp64", ranks=ranks,
                            boxes=str(boxes), n_cell="16x12x8", max_grid_size=str(size),
                            periodic="".join(map(str, periodic)))
            for key, value in expected.items():
                if report.get(key) != value:
                    raise RuntimeError(f"{key} expected {value}, got {report}")
            errors.append(abs(int(report["cells"]) - cells))
            if app == flow:
                errors.append(abs(int(report["pressure_cells"]) - cells))
                if report["centering"] != "cell,xface,yface,zface":
                    raise RuntimeError(report)
                actual = [int(x) for x in report["faces"].split(",")]
                if len(actual) != 3:
                    raise RuntimeError(report)
                for d in range(3):
                    unique = (n[d] + 1 - periodic[d]) * (cells // n[d])
                    errors.append(abs(actual[d] - unique))
            elif {"faces", "pressure_cells", "centering"}.intersection(report):
                raise RuntimeError("mesh tool reported flow state")

        for bad in ("avwis.n_cell=16 0 8", "avwis.n_cell=2 3", "avwis.periodic=2 0 1",
                    "avwis.max_grid_size=0", "avwis.max_grid_size=8.5", "avwis.steps=1"):
            run(app, ["--check", inputs, bad], reject=bad.split("=")[0])
        run(app, [inputs], reject="--check")

    if max(errors):
        raise RuntimeError(f"layout count errors: {errors}")
    label = backend if (backend, ranks) in (("serial", "1"), ("mpi", "2")) else f"{backend}_{ranks}"
    print(f"{label}_checks={checks} {label}_max_error={max(errors)}")


if __name__ == "__main__":
    main()
