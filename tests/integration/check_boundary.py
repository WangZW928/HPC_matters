"""Boundary signs, budgets, invalid combinations, and per-copy halo checks."""
import json
import math
from pathlib import Path
import sys
import tempfile

from process_check import run_checked


def main(tmp):
    flow, probe, sample, backend, ranks, *launcher = sys.argv[1:]
    errors = dict(pressure=0., flux=0., velocity=0., balance=0.)
    counts = dict(channels=0, skew=0, rejected=0, reverse=0, reductions=0, recovered=0)

    def run(app, inputs, *options, reject=None, timeout=60):
        p = run_checked([*launcher, app, "--check", inputs, *options], timeout=timeout)
        reports = [s for s in p.stdout.splitlines() if s.startswith("AVWiS check ")]
        if reject:
            if p.returncode == 2 and not reports and "AVWiS error:" in p.stdout and reject in p.stdout:
                counts["rejected"] += 1
                print("rejected", reject, flush=True)
                return
        elif p.returncode == 0 and len(reports) == 1:
            print(reports[0], flush=True)
            result = dict(s.split("=", 1) for s in reports[0].split()[2:])
            if (result["backend"], result["ranks"], result["app"], result["precision"]) == (
                    backend, ranks, Path(app).name, "fp64"):
                return result
        raise RuntimeError(f"{p.args}: exit {p.returncode}\n{p.stdout}")

    def measure(key, value, target=0.):
        value = float(value)
        if not math.isfinite(value) or (target == 0. and key != "balance" and value < 0.):
            raise ValueError(value)
        errors[key] = max(errors[key], abs(value-target)/max(1., abs(target)))

    def budget(result, correction):
        if result["ghost_width"] != "1":
            raise ValueError("unexpected stencil")
        for key, ref in (("inflow", 12.), ("outflow", 12.), ("boundary_net", 0.),
                         ("outlet_correction", correction)):
            measure("balance", result[key], ref)

    def inspect(inputs, layout, channel):
        result = run(probe, inputs, layout)
        if int(result["exterior"]) < 24 or (channel and int(result["interface"]) < 344):
            raise ValueError("missing exterior or coarse/fine copies")
        for key in errors:
            measure(key, result[key])

    config = """avwis.n_cell=8 6 4
avwis.max_grid_size=4
avwis.periodic=0 1 1
avwis.velocity=1 1 0.5
avwis.pressure=7
avwis.bc.xlo=slip
avwis.bc.xhi=pressure
avwis.bc.xhi.pressure=2
"""
    analytic = tmp/"analytic"
    analytic.write_text(config+"avwis.length=2 3 4\navwis.shear=0.5\n")
    grid = tmp/"grid"
    offsets = [0., .25, .25, .5, 1., 1.5, 1.5]
    nodes = [(i/4+offsets[j], j/2, k) for k in range(5) for j in range(7) for i in range(9)]
    grid.write_text("1 9 7 5\n"+" ".join(str(v) for col in zip(*nodes) for v in col))
    mapped = tmp/"mapped"
    mapped.write_text(config+f"avwis.grid_format=grid\navwis.grid_file={grid}\n")
    # The lower wall and its first interior face have different physical areas.
    wedge = tmp/"wedge"
    nodes = [((1.+.1*j)*i+.5*j, float(j), float(k))
             for k in range(5) for j in range(7) for i in range(9)]
    wedge.write_text("1 9 7 5\n"+" ".join(str(v) for col in zip(*nodes) for v in col))
    corner = run(probe, mapped, f"avwis.grid_file={wedge}", "avwis.periodic=0 0 1",
                 "avwis.bc.ylo=wall")
    if int(corner["exterior"]) < 4:
        raise ValueError("missing slip-wall intersection")
    measure("flux", corner["flux"])
    reverse = tmp/"reverse"
    reverse.write_text("""avwis.n_cell=8 6 4
avwis.max_grid_size=4
avwis.periodic=0 1 1
avwis.length=2 3 4
avwis.velocity=0.5 0 0
avwis.bc.xhi=inlet
avwis.bc.xhi.velocity=-1 0 0
avwis.bc.xlo=balance
""")
    for n in (4, 8):
        layout = f"avwis.max_grid_size={n}"
        budget(run(flow, sample, layout), .75)
        inspect(sample, layout, True)
        counts["channels"] += 1
        budget(run(flow, reverse, layout), 1.)
        counts["reverse"] += 1
        for case in (analytic, mapped):
            inspect(case, layout, False)
            counts["skew"] += 1

    # The target can be lost when subtracting the initial prediction.
    # Check the actual corrected flow, including the opposite orientation.
    for speed in (2**54, 2**54 + 4, 2**40):
        budget(run(flow, sample, "avwis.stretch=0 0 0", f"avwis.velocity={speed} 0 0"), 1.-speed)
        budget(run(flow, reverse, f"avwis.velocity={-speed} 0 0"), 1.-speed)
    zero = run(flow, sample, "avwis.bc.xlo.velocity=0 0 0", "avwis.velocity=0.3 0 0")
    measure("balance", zero["outlet_correction"], -.3)
    for key in ("boundary_net", "inflow", "outflow"):
        measure("balance", zero[key])

    large = tmp/"large"
    large.write_text("""avwis.n_cell=2 512 512
avwis.periodic=0 1 1
avwis.bc.xlo=inlet
avwis.bc.xlo.velocity=1.000000000014552 0 0
avwis.bc.xhi=balance
""")
    for side, boxes in ((512, 1), (64, 64)):
        # Bounds instrumentation can take several minutes on this grid.
        result = run(flow, large, f"avwis.max_grid_size={side}", timeout=240)
        if int(result["boxes"]) != boxes:
            raise ValueError(f"expected {boxes} boxes for side {side}")
        for key in ("inflow", "outflow", "outlet_correction"):
            measure("balance", result[key], 1.000000000014552)
        measure("balance", result["boundary_net"])
        counts["reductions"] += 1

    # Exercise a long chain of updates to one device accumulator. The CPU
    # matrix already tests a long sequential sum within the single large Box.
    if backend == "cuda" and ranks == "1":
        result = run(flow, large, "avwis.max_grid_size=2", "amrex.max_gpu_streams=1",
                     "avwis.bc.xlo.velocity=0 0 0", "avwis.velocity=1.000000000003638 0 0",
                     timeout=240)
        if int(result["boxes"]) != 65536:
            raise ValueError("missing single-stream GPU stress layout")
        measure("balance", result["outlet_correction"], -1.000000000003638)
        for key in ("inflow", "outflow", "boundary_net"):
            measure("balance", result[key])

    wall = tmp/"wall"
    wall.write_text("""avwis.n_cell=4 4 4
avwis.periodic=0 1 1
avwis.max_grid_size=2
avwis.bc.xlo=wall
""")
    result = run(probe, wall)
    counts["recovered"] = int(result["recovered"])
    measure("velocity", result["velocity"])
    for case, option, diagnostic in (
        (sample, "avwis.bc.zlo=wall", "periodic axis"),
        (sample, "avwis.bc.xhi=invalid", "unknown avwis.bc.xhi"),
        (sample, "avwis.bc.yhi.velocity=0 1 0", "tangential"),
        (sample, "avwis.bc.yhi.velocity=0 1e155 0", "tangential"),
        (sample, "avwis.bc.xhi=wall", "incompatible prescribed"),
        (sample, "avwis.bc.ylo=balance", "one outlet"),
        (sample, "avwis.bc.ylo=pressure", "ylo.pressure"),
        (sample, "avwis.bc.ylo=inlet", "ylo.velocity"),
        (sample, "avwis.bc.xhi.pressure=1", "unknown input"),
        (analytic, "avwis.bc.xlo=balance", "one outlet"),
        (reverse, "avwis.n_cell=1 6 4", "interior face"),
    ):
        run(flow, case, option, reject=diagnostic)
    if max(errors.values()) > 5.e-12:
        raise ValueError(errors)
    tag = backend if (backend, ranks) in (("serial", "1"), ("mpi", "2")) else f"{backend}_{ranks}"
    print("AVWiS metrics " + json.dumps({f"{tag}_{k}": v for k, v in dict(counts, **errors).items()}))


with tempfile.TemporaryDirectory() as folder:
    main(Path(folder))
