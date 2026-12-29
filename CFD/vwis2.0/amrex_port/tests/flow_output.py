"""Audit indexed CSV and distributed VTK output on a warped grid."""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

from audit_process import run_logged


CELL_COUNTS = (5, 6, 7)


def indices(extent, point_data=False):
    i0, i1, j0, j1, k0, k1 = extent
    include_high = int(point_data)
    return [
        (i, j, k)
        for k, j, i in itertools.product(
            range(k0, k1 + include_high),
            range(j0, j1 + include_high),
            range(i0, i1 + include_high),
        )
    ]


def physical_node(index):
    x, y, z = (i / n for i, n in zip(index, CELL_COUNTS))
    wall = math.sin(math.pi * y)
    sx, cx = math.sin(2 * math.pi * x), math.cos(2 * math.pi * x)
    sz, cz = math.sin(2 * math.pi * z), math.cos(2 * math.pi * z)
    return x + 0.024 * wall * cx * sz, y + 0.018 * wall * cx * sz, z + 0.020 * wall * sx * cz


def read_arrays(element):
    return {data.attrib["Name"]: list(map(float, data.text.split())) for data in element}


def check_fields(run_dir, ranks, sample_ready):
    report = json.loads((run_dir / "report.json").read_text())
    assert report["ranks"] == ranks
    vtk_dir = run_dir / "vtk"
    vtk_index = ET.parse(vtk_dir / "flow.pvts").getroot()
    assert vtk_index.attrib["type"] == "PStructuredGrid"
    layout = vtk_index.find("PStructuredGrid")
    domain = tuple(map(int, layout.attrib["WholeExtent"].split()))
    assert domain == tuple(itertools.chain.from_iterable((0, n) for n in CELL_COUNTS))
    assert layout.attrib["GhostLevel"] == "0"

    expected_metadata = {
        "step": [report["series"][-1]["step"]],
        "TimeValue": [report["accepted_time"]],
        "pressure_time": [report["accepted_pressure_time"]],
    }
    if sample_ready:
        assert report["accepted_time"] > report["accepted_pressure_time"]
        assert report["pressure_sample_time"] != report["accepted_pressure_time"]
        expected_metadata["pressure_sample_time"] = [report["pressure_sample_time"]]
    assert report["pressure_sample_ready"] == sample_ready
    assert read_arrays(layout.find("FieldData")) == expected_metadata

    with (run_dir / "fields.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == [
            "i", "j", "k", "Fx", "Fy", "Fz", "u", "v", "w", "P_half", "P_aligned", "Fy_top",
        ]
        csv_cells = {}
        for row in reader:
            index = tuple(int(row[axis]) for axis in ("i", "j", "k"))
            assert index not in csv_cells
            assert all(math.isfinite(float(value)) for value in row.values())
            csv_cells[index] = row
    assert list(csv_cells) == indices(domain)

    pieces = layout.findall("Piece")
    assert len(pieces) == report["box_count"] > 1
    assert len(pieces) == len(list(vtk_dir.glob("*.vts")))
    unique_cells = set()
    unique_nodes = {}
    expected_fields = {"velocity", "pressure"}
    if sample_ready:
        expected_fields.add("sampled_pressure")
    assert {array.attrib["Name"] for array in layout.find("PCellData")} == expected_fields
    for piece in pieces:
        extent = tuple(map(int, piece.attrib["Extent"].split()))
        grid = ET.parse(vtk_dir / piece.attrib["Source"]).getroot()
        assert grid.attrib["type"] == "StructuredGrid"
        serial = grid.find("StructuredGrid")
        assert serial.attrib["WholeExtent"] == piece.attrib["Extent"]
        assert read_arrays(serial.find("FieldData")) == expected_metadata
        payload = serial.find("Piece")
        assert payload.attrib["Extent"] == piece.attrib["Extent"]
        nodes = indices(extent, point_data=True)
        cells = indices(extent)
        xyz = read_arrays(payload.find("Points"))["Points"]
        assert len(xyz) == 3 * len(nodes)
        for offset, index in enumerate(nodes):
            point = tuple(xyz[3 * offset:3 * offset + 3])
            for actual, expected in zip(point, physical_node(index)):
                assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=5e-14), (index, point)
            assert unique_nodes.setdefault(index, point) == point

        arrays = read_arrays(payload.find("CellData"))
        assert set(arrays) == expected_fields
        assert len(arrays["velocity"]) == 3 * len(cells)
        assert all(len(arrays[key]) == len(cells) for key in expected_fields - {"velocity"})
        for offset, index in enumerate(cells):
            assert index not in unique_cells
            unique_cells.add(index)
            row = csv_cells[index]
            assert arrays["velocity"][3 * offset:3 * offset + 3] == [
                float(row[axis]) for axis in ("u", "v", "w")
            ]
            assert arrays["pressure"][offset] == float(row["P_half"])
            if sample_ready:
                assert arrays["sampled_pressure"][offset] == float(row["P_aligned"])
    assert unique_cells == set(csv_cells)
    assert set(unique_nodes) == set(indices(domain, point_data=True))


def check_multiple_slabs(exe, launcher, work):
    csv_path = work / "slabs.csv"
    command = launcher + [str(exe.resolve()), f"avwis.field_file={csv_path}"]
    status, output, timed_out = run_logged(command, work / "slabs.log", 60, cwd=work)
    assert status == 0 and not timed_out, output
    nx, ny, nz = (512, 256, 2)
    with csv_path.open(newline="") as stream:
        reader = csv.reader(stream)
        assert next(reader) == [
            "i", "j", "k", "Fx", "Fy", "Fz", "u", "v", "w", "P_accepted", "P_aligned", "Fy_top",
        ]
        for k, j, i in itertools.product(range(nz), range(ny), range(nx)):
            marker = i + nx * (j + ny * k)
            top = 2000000 + marker + nx if j == ny - 1 else 0
            expected = [
                i, j, k, 1000000 + marker, 2000000 + marker, 3000000 + marker,
                2 * marker, 2 * marker + 1, 2 * marker + 2, -marker, marker + 7, top,
            ]
            assert list(map(int, next(reader))) == expected, (i, j, k)
        assert next(reader, None) is None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--csv-exe", type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--mpi-exec")
    parser.add_argument("--ranks", type=int, default=1)
    args = parser.parse_args()
    launcher = [args.mpi_exec, "-n", str(args.ranks)] if args.mpi_exec else []
    command = launcher + [
        str(args.exe.resolve()),
        "avwis.n_cell=5 6 7",
        "avwis.max_grid_size=3",
        "avwis.steps=2",
        "avwis.dt=0.01",
        "avwis.pressure_sample_time=0.01",
        "avwis.report_file=report.json",
        "avwis.field_file=fields.csv",
        "avwis.vtk_dir=vtk",
    ]

    def run(run_dir, extra=(), expected_error=None):
        status, output, timed_out = run_logged(command + list(extra), run_dir / "run.log", 60, cwd=run_dir)
        assert not timed_out, output
        if expected_error:
            assert status != 0 and expected_error in output, output
        else:
            assert status == 0, output

    args.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="flow-output-", dir=args.work.resolve()) as scratch:
        work = Path(scratch)
        complete = work / "complete"
        complete.mkdir()
        run(complete)
        check_fields(complete, args.ranks, sample_ready=True)

        # Retry into a directory that already owns a valid dataset.
        index = complete / "vtk" / "flow.pvts"
        before = index.read_bytes()
        run(complete, expected_error="destination already exists")
        assert index.read_bytes() == before

        partial = work / "partial"
        partial.mkdir()
        run(partial, ("avwis.stop_after=1", "avwis.checkpoint_file=checkpoint"))
        check_fields(partial, args.ranks, sample_ready=False)

        overlap = work / "overlap"
        overlap.mkdir()
        run(overlap, ("avwis.report_file=vtk/result.json",),
            expected_error="overlapping general-flow input/output paths")
        assert not (overlap / "vtk").exists()
        assert not (overlap / "fields.csv").exists()

        unavailable = work / "unavailable"
        unavailable.mkdir()
        run(unavailable, ("avwis.vtk_dir=missing/vtk",),
            expected_error="cannot write general-flow output: missing/vtk")
        assert not (unavailable / "missing").exists()
        assert not (unavailable / "report.json").exists()

        if args.csv_exe:
            check_multiple_slabs(args.csv_exe, launcher, work)

    print(f"Validated general-flow CSV and structured VTK output on {args.ranks} rank(s).")


if __name__ == "__main__":
    main()
