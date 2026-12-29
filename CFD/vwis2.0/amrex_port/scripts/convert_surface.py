#!/usr/bin/env python3
"""Convert a closed STL or triangulated OBJ surface to ASCII AVS UCD."""

from __future__ import annotations

import argparse
from fractions import Fraction
import math
import os
from pathlib import Path
import struct
import tempfile


Point = tuple[float, float, float]
Triangle = tuple[int, int, int]
STL_FACET = struct.Struct("<12fH")


def finite_values(values):
    numbers = tuple(float(value) for value in values)
    if not all(math.isfinite(number) for number in numbers):
        raise ValueError("non-finite mesh coordinate or normal")
    return numbers


def ascii_stl(source):
    with source.open(encoding="ascii") as stream:
        lines = ((line_number, line.split()) for line_number, line in enumerate(stream, 1)
                 if line.strip())
        active_solid = False
        for line_number, words in lines:
            if words[0] == "solid" and not active_solid:
                active_solid = True
                continue
            if words[0] == "endsolid" and active_solid:
                active_solid = False
                continue
            if not active_solid or len(words) != 5 or words[:2] != ["facet", "normal"]:
                raise ValueError(f"invalid ASCII STL record at line {line_number}")

            finite_values(words[2:])
            facet = []
            for record in (["outer", "loop"], ["vertex"], ["vertex"], ["vertex"],
                           ["endloop"], ["endfacet"]):
                record_line, tokens = next(lines, (line_number, []))
                if record == ["vertex"] and len(tokens) == 4 and tokens[0] == "vertex":
                    facet.append(finite_values(tokens[1:]))
                elif tokens != record or record == ["vertex"]:
                    raise ValueError(f"expected {' '.join(record)} in ASCII STL at line {record_line}")
            yield tuple(facet)
        if active_solid:
            raise ValueError("ASCII STL is missing endsolid")


def stl_triangles(source):
    with source.open("rb") as stream:
        header = stream.read(84)
        if len(header) == 84:
            count = struct.unpack_from("<I", header, 80)[0]
            if 84 + count * STL_FACET.size == os.fstat(stream.fileno()).st_size:
                for _ in range(count):
                    values = finite_values(STL_FACET.unpack(stream.read(STL_FACET.size))[:12])
                    yield values[3:6], values[6:9], values[9:12]
                return
    yield from ascii_stl(source)


def mesh_vertex(point, points, ids):
    if point not in ids:
        ids[point] = len(points)
        points.append(point)
    return ids[point]


def read_stl(source):
    points, triangles, ids = [], [], {}
    for facet in stl_triangles(source):
        triangles.append(tuple(mesh_vertex(point, points, ids) for point in facet))
    return points, triangles


def obj_index(token, count):
    index = int(token)
    if index == 0 or index < -count or index > count:
        raise ValueError(f"OBJ index {index} is outside the declared records")
    return index - 1 if index > 0 else count + index


def obj_corner(word, vertices, texcoords, normals):
    fields = word.split("/")
    if len(fields) > 3 or not fields[-1]:
        raise ValueError(f"invalid OBJ face corner '{word}'")
    if len(fields) > 1 and fields[1]:
        obj_index(fields[1], texcoords)
    if len(fields) == 3:
        obj_index(fields[2], normals)
    return vertices[obj_index(fields[0], len(vertices))]


def read_obj(source):
    points, triangles, ids = [], [], {}
    vertices = []
    texcoords = normals = 0
    with source.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            tokens = line.partition("#")[0].split()
            if not tokens:
                continue
            record, *values = tokens
            try:
                if record == "v":
                    coords = finite_values(values)
                    if len(coords) != 3 and (len(coords) != 4 or coords[3] != 1):
                        raise ValueError("OBJ vertices require x y z and optional unit weight")
                    vertices.append(mesh_vertex(coords[:3], points, ids))
                elif record == "vt":
                    if not 1 <= len(finite_values(values)) <= 3:
                        raise ValueError("invalid OBJ texture coordinate")
                    texcoords += 1
                elif record == "vn":
                    if len(finite_values(values)) != 3:
                        raise ValueError("invalid OBJ vertex normal")
                    normals += 1
                elif record == "f":
                    if len(values) != 3:
                        raise ValueError("OBJ faces must have exactly three corners")
                    triangles.append(tuple(obj_corner(word, vertices, texcoords, normals)
                                           for word in values))
                elif record not in {"o", "g", "s", "mtllib", "usemtl"}:
                    raise ValueError(f"unsupported OBJ record '{record}'")
            except ValueError as error:
                raise ValueError(f"OBJ line {line_number}: {error}") from error
    return points, triangles


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def difference(a, b):
    return tuple(x - y for x, y in zip(a, b))


def degenerate(a, b, c):
    normal = cross(difference(b, a), difference(c, a))
    if all(math.isfinite(value) for value in normal) and any(normal):
        return False

    # Fall back to exact arithmetic when squared coordinate units exceed the
    # float range or the products cancel at float precision.
    a, b, c = (tuple(Fraction(value) for value in point) for point in (a, b, c))
    return not any(cross(difference(b, a), difference(c, a)))


def validate(points: list[Point], triangles: list[Triangle]) -> set[int]:
    if not triangles or max(len(points), len(triangles)) > 2**31 - 1:
        raise ValueError("invalid IBM surface node or face count")

    faces = set()
    edges = {}
    vertex_links = [{} for _ in points]
    for number, triangle in enumerate(triangles, 1):
        a, b, c = triangle
        key = tuple(sorted(triangle))
        if key in faces or len(set(triangle)) != 3 or degenerate(points[a], points[b], points[c]):
            raise ValueError(f"duplicate or degenerate triangle {number}")
        faces.add(key)
        for vertex, first, second in ((a, b, c), (b, c, a), (c, a, b)):
            edge = (vertex, first) if vertex < first else (first, vertex)
            direction = vertex < first
            uses = edges.setdefault(edge, [])
            if len(uses) == 2:
                raise ValueError(f"non-manifold edge between vertices {edge[0] + 1} and {edge[1] + 1}")
            uses.append(direction)
            links = vertex_links[vertex]
            links.setdefault(first, []).append(second)
            links.setdefault(second, []).append(first)

    for (first, second), uses in edges.items():
        if len(uses) == 1:
            raise ValueError(f"open edge between vertices {first + 1} and {second + 1}")
        if uses[0] == uses[1]:
            raise ValueError(f"inconsistent winding across vertices {first + 1} and {second + 1}")

    used = set()
    for vertex, links in enumerate(vertex_links):
        if not links:
            continue
        used.add(vertex)
        pending = [next(iter(links))]
        seen = set(pending)
        while pending:
            for neighbor in links[pending.pop()]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    pending.append(neighbor)
        if len(seen) != len(links):
            raise ValueError(f"non-manifold fan at vertex {vertex + 1}")
    return used


def write_ucd(path, points, triangles, used):
    node_ids = {}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="ascii", newline="\n", dir=path.parent,
                                         prefix=".avwis-surface-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(f"# AVWiS IBM surface\n{len(used)} {len(triangles)} 0 0 0\n")
            for index, (x, y, z) in enumerate(points):
                if index in used:
                    node = len(node_ids) + 1
                    node_ids[index] = node
                    stream.write(f"{node} {x:.17g} {y:.17g} {z:.17g}\n")
            for number, (a, b, c) in enumerate(triangles, 1):
                stream.write(f"{number} 1 tri {node_ids[a]} {node_ids[b]} {node_ids[c]}\n")
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Coordinates retain their source units. Exactly coincident vertices are shared. "
               "The input needs consistent winding and a surface free of self-intersections.")
    parser.add_argument("input", type=Path, help="source .stl (ASCII or binary) or .obj")
    parser.add_argument("output", type=Path, help="new ASCII UCD surface file")
    args = parser.parse_args()
    readers = {".stl": read_stl, ".obj": read_obj}
    try:
        suffix = args.input.suffix.lower()
        if suffix not in readers:
            raise ValueError("input must have a .stl or .obj extension")
        points, triangles = readers[suffix](args.input)
        used = validate(points, triangles)
        write_ucd(args.output, points, triangles, used)
    except FileExistsError:
        parser.exit(1, f"{parser.prog}: output already exists: {args.output}\n")
    except (OSError, ValueError, struct.error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
