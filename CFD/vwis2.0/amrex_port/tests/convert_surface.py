"""Exercise the surface converter CLI with AVWiS IBM geometry."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


PROJECT = Path(__file__).resolve().parents[1]
CONVERTER = PROJECT / "scripts/convert_surface.py"
CYLINDER = PROJECT / "cases/ibm/make_cylinder.py"
POINTS = [(0, 0, 0), (2, 0, 0), (0, 3, 0), (0, 0, 4)]
FACES = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]


def read_ucd(path):
    lines = [line.split() for line in path.read_text().splitlines() if not line.startswith("#")]
    point_count, face_count, *attributes = map(int, lines[0])
    assert attributes == [0, 0, 0]
    assert len(lines) == point_count + face_count + 1
    points = []
    for number, row in enumerate(lines[1:point_count + 1], 1):
        assert int(row[0]) == number
        points.append(tuple(map(float, row[1:])))
    faces = []
    for number, row in enumerate(lines[point_count + 1:], 1):
        assert row[:3] == [str(number), "1", "tri"]
        faces.append(tuple(int(index) - 1 for index in row[3:]))
    return points, faces


def write_obj(path, points, faces):
    with path.open("w") as stream:
        for x, y, z in points:
            stream.write(f"v {x} {y} {z}\n")
        for a, b, c in faces:
            stream.write(f"f {a + 1} {b + 1} {c + 1}\n")


def write_ascii_stl(path, points, faces):
    with path.open("w") as stream:
        stream.write("solid fixture\n")
        for face in faces:
            stream.write("  facet normal 0 0 0\n    outer loop\n")
            for index in face:
                x, y, z = points[index]
                stream.write(f"      vertex {x} {y} {z}\n")
            stream.write("    endloop\n  endfacet\n")
        stream.write("endsolid fixture\n")


def write_binary_stl(path, points, faces):
    with path.open("wb") as stream:
        stream.write(b"solid binary fixture".ljust(80, b" "))
        stream.write(struct.pack("<I", len(faces)))
        for a, b, c in faces:
            stream.write(struct.pack("<12fH", 0, 0, 0, *points[a], *points[b], *points[c], 0))


class ConvertSurfaceTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        self.output = self.work / "surface.ucd"

    def run_converter(self, source):
        return subprocess.run([sys.executable, "-B", str(CONVERTER), str(source), str(self.output)],
                              cwd=self.work, capture_output=True, text=True)

    def assert_triangles(self, points, faces):
        converted_points, converted_faces = read_ucd(self.output)
        self.assertEqual(len(converted_points), len(points))
        self.assertEqual([tuple(converted_points[i] for i in face) for face in converted_faces],
                         [tuple(points[i] for i in face) for face in faces])

    def test_ibm_cylinder_obj(self):
        cylinder = self.work / "cylinder.ucd"
        subprocess.run([sys.executable, "-B", str(CYLINDER), str(cylinder)], check=True)
        points, faces = read_ucd(cylinder)
        source = self.work / "cylinder.obj"
        write_obj(source, points, faces)
        result = self.run_converter(source)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(read_ucd(self.output), (points, faces))

    def test_ascii_and_binary_stl(self):
        for writer in (write_ascii_stl, write_binary_stl):
            with self.subTest(writer=writer.__name__):
                source = self.work / "tetrahedron.stl"
                writer(source, POINTS, FACES)
                result = self.run_converter(source)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assert_triangles(POINTS, FACES)
                self.output.unlink()

    def test_obj_texture_normal_and_relative_indices(self):
        source = self.work / "indices.obj"
        write_obj(source, POINTS, [])
        with source.open("a") as stream:
            stream.write("vt 0 0\nvn 1 0 0\n")
            stream.write("v 0 0 0\n# Seam duplicate at vertex 1\n")
            stream.write("f 5/1/1 3/1/1 2/1/1\nf -5//-1 -4//-1 -2//-1\n"
                         "f 2/1 3/1 4/1\nf 3 1 4\n")
        result = self.run_converter(source)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_triangles(POINTS, FACES)

    def test_invalid_topology_is_rejected_before_writing(self):
        source = self.work / "invalid.obj"
        cases = [
            (POINTS, FACES[:3], "open edge"),
            (POINTS, FACES + [FACES[0]], "duplicate or degenerate"),
            (POINTS, [(0, 0, 1)] + FACES[1:], "duplicate or degenerate"),
            (POINTS + [(1, 0, 0)], [(0, 1, 4)] + FACES[1:], "duplicate or degenerate"),
            (POINTS, [(0, 1, 2)] + FACES[1:], "inconsistent winding"),
            (POINTS + [(2, 3, 4)], FACES + [(0, 1, 4)], "non-manifold edge"),
            (POINTS + [(-2, 0, 0), (0, -3, 0), (0, 0, -4)],
             FACES + [(0, 5, 4), (0, 4, 6), (4, 5, 6), (5, 0, 6)], "non-manifold fan"),
            (POINTS, [(0, 2, 8)] + FACES[1:], "outside the declared records"),
            ([(float("nan"), 0, 0)] + POINTS[1:], FACES, "non-finite"),
        ]
        for points, faces, diagnostic in cases:
            with self.subTest(diagnostic=diagnostic):
                write_obj(source, points, faces)
                result = self.run_converter(source)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(diagnostic, result.stderr)
                self.assertFalse(self.output.exists())

    def test_invalid_stl_is_rejected_before_writing(self):
        source = self.work / "invalid.stl"
        write_binary_stl(source, [(float("inf"), 0, 0)] + POINTS[1:], FACES)
        result = self.run_converter(source)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("non-finite", result.stderr)
        self.assertFalse(self.output.exists())
        source.write_text("solid fixture\nfacet normal 0 0 0\nouter loop\nendloop\n")
        result = self.run_converter(source)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("expected vertex", result.stderr)
        self.assertFalse(self.output.exists())

    def test_existing_output_is_preserved(self):
        source = self.work / "tetrahedron.obj"
        write_obj(source, POINTS, FACES)
        self.output.write_text("previous output\n")
        result = self.run_converter(source)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already exists", result.stderr)
        self.assertEqual(self.output.read_text(), "previous output\n")
        self.assertEqual(set(self.work.iterdir()), {source, self.output})


if __name__ == "__main__":
    unittest.main()
