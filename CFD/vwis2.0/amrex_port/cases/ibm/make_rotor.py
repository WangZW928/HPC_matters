"""Make a unit-radius three-blade rotor for IBM and shaft verification."""

import argparse
import math
from pathlib import Path


def write_rotor(path: Path, pitch_deg: float = 30.0) -> None:
    """Write three closed rectangular blades on one rigid +x shaft."""
    if not math.isfinite(pitch_deg) or abs(pitch_deg) > 90:
        raise ValueError("pitch must lie in [-90, 90] degrees")
    beta = math.radians(pitch_deg)
    cb, sb = math.cos(beta), math.sin(beta)
    a, b = 0.18, 0.08  # Half-chord and half-thickness.
    root = 0.50
    tip = math.sqrt(1 - (a * cb + b * abs(sb)) ** 2)
    spans = 5
    points, faces = [], []

    def quad(i, j, k, l):
        faces.extend(((i, j, k), (i, k, l)))

    for blade in range(3):
        theta = math.tau * blade / 3
        c, s = math.cos(theta), math.sin(theta)
        for section in range(spans + 1):
            r = root + section * (tip - root) / spans
            start = len(points) + 1
            for chord, thickness in ((-a, -b), (a, -b), (a, b), (-a, b)):
                x = -sb * chord + cb * thickness
                tangent = cb * chord + sb * thickness
                points.append((x, r * c - tangent * s, r * s + tangent * c))
            if section == 0:
                quad(start, start + 3, start + 2, start + 1)
            else:
                for i in range(4):
                    j = (i + 1) % 4
                    quad(start - 4 + i, start - 4 + j, start + j, start + i)
        quad(start, start + 1, start + 2, start + 3)

    with path.open("x", encoding="ascii", newline="\n") as out:
        out.write("# Synthetic rotor for IBM verification\n"
                  "# Shaft along +x, radius 1, three disconnected closed blades\n"
                  f"# Pitch {pitch_deg:g} degrees\n")
        out.write(f"{len(points)} {len(faces)} 0 0 0\n")
        for node, (x, y, z) in enumerate(points, 1):
            out.write(f"{node} {x:.17g} {y:.17g} {z:.17g}\n")
        for face, (i, j, k) in enumerate(faces, 1):
            out.write(f"{face} 1 tri {i} {j} {k}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new AVS UCD surface file")
    parser.add_argument("--pitch-deg", type=float, default=30)
    args = parser.parse_args()
    write_rotor(args.output, args.pitch_deg)
