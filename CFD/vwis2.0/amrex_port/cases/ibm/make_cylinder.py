"""Write the triangulated cylinder used by the Cartesian IBM examples."""

import argparse
import math
from pathlib import Path


def write_cylinder(path: Path) -> None:
    count = 64
    radius = 0.5
    bottom = -2.0
    top = 2.5
    angles = [math.tau * i / count for i in range(count)]
    ring = [(radius * math.cos(angle), radius * math.sin(angle)) for angle in angles]
    nodes = [(x, y, z) for z in (bottom, top) for x, y in ring]
    nodes.extend(((0.0, 0.0, bottom), (0.0, 0.0, top)))

    triangles = []
    for i in range(count):
        low = i + 1
        low_next = (i + 1) % count + 1
        high = low + count
        high_next = low_next + count
        triangles.extend(((low, low_next, high_next), (low, high_next, high),
                          (2 * count + 1, low_next, low), (2 * count + 2, high, high_next)))

    with path.open("x", encoding="ascii", newline="\n") as out:
        out.write("# Cartesian immersed-boundary example\n"
                  "# Cylinder of radius 0.5 centered at (0, 0, 0.25)\n"
                  "# Triangulated sidewall and end caps\n")
        out.write(f"{len(nodes)} {len(triangles)} 0 0 0\n")
        for node, (x, y, z) in enumerate(nodes, 1):
            out.write(f"{node} {x:.17g} {y:.17g} {z:.17g}\n")
        for triangle, (a, b, c) in enumerate(triangles, 1):
            out.write(f"{triangle} 1 tri {a} {b} {c}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new AVS UCD surface file")
    write_cylinder(parser.parse_args().output)
