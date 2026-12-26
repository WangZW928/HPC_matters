"""Exact swept volumes for vertical translation of the polygonal IBM cylinder.

Use a co-moving uniform field to test the geometric conservation law (GCL).
This geometry-only experiment does not replace the IBM pressure operator.
"""
import argparse
import csv
import math
from pathlib import Path

from cylinder_audit import AMPLITUDE, H, NX, NY, RADIUS, SIDES, SPAN, polygon_mask
from load_audit import require
from mask_threshold import first_transition


def clip(poly, axis, cut, sign):
    """Keep the half-plane sign*(x[axis]-cut) >= 0."""
    if not poly:
        return []
    a = poly[-1]
    left = sign*(a[axis]-cut)
    out = []
    for b in poly:
        right = sign*(b[axis]-cut)
        if left*right < 0:
            t = left/(left-right)
            out.append((a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1])))
        if right >= 0:
            out.append(b)
        left, a = right, b
    return out


def area(poly):
    if len(poly) < 3:
        return 0.
    x, y = poly[0]
    return .5*math.fsum((a[0]-x)*(b[1]-y)-(b[0]-x)*(a[1]-y)
                        for a, b in zip(poly[1:-1], poly[2:]))


def strip(poly, low, high):
    return area(clip(clip(poly, 1, low, 1), 1, high, -1))


def columns():
    ring = [(RADIUS*math.cos(math.tau*k/SIDES), RADIUS*math.sin(math.tau*k/SIDES))
            for k in range(SIDES)]
    result = {}
    for i in range(NX):
        x = -2+i*H
        poly = clip(clip(ring, 0, x, 1), 0, x+H, -1)
        if area(poly) > 0:
            result[i] = poly
    return result


def solid_areas(polygons, position):
    occupied = {(i, j): strip(poly, -2+j*H-position, -2+(j+1)*H-position)
                for i, poly in polygons.items() for j in range(NY)}
    expected = SIDES*RADIUS**2*math.sin(math.tau/SIDES)/2
    require(abs(math.fsum(occupied.values())-expected) < 1.e-13 and
            min(occupied.values()) >= -1.e-15 and max(occupied.values()) <= H**2+1.e-15,
            "invalid area or cylinder outside the grid")
    return occupied


def swept_flux(poly, y, start, end):
    # In body coordinates the face moves from y-start to y-end. The
    # blocked part of its integrated flux is the oriented area of that strip.
    if start == end:
        return 0.
    low, high = sorted((y-start, y-end))
    return H*(end-start)-math.copysign(strip(poly, low, high), end-start)


def metrics(polygons, start, end):
    old, new = [solid_areas(polygons, shift) for shift in (start, end)]
    a, b = [polygon_mask(shift)[0] for shift in (start, end)]
    require(all(cell in old for cell in a | b), "mask outside occupied columns")
    cut_error = mask_error = jump = abs_change = 0.
    for i, poly in polygons.items():
        flux = [swept_flux(poly, -2+j*H, start, end) for j in range(NY+1)]
        for j in range(NY):
            cell = (i, j)
            change = old[cell]-new[cell]
            binary = H**2*(int(cell in a)-int(cell in b))
            net = flux[j+1]-flux[j]
            cut_error = max(cut_error, abs(change+net))
            mask_error = max(mask_error, abs(binary+net))
            jump = max(jump, abs(change))
            abs_change += abs(change)
    require(cut_error/H**2 < 1.e-12, "cut-volume GCL")
    return dict(cut_gcl=cut_error/H**2, mask_gcl=mask_error/H**2, peak_change=jump/H**2,
                cut_l1=SPAN*abs_change, mask_l1=SPAN*H**2*len(a ^ b),
                net_mask=SPAN*H**2*(len(a)-len(b)))


def verify():
    polygons = columns()
    threshold = first_transition()
    for offset in (1.e-6, 1.e-7):
        row = metrics(polygons, threshold-offset, threshold+offset)
        require(row['mask_l1'] == 2*H**2*SPAN and row['mask_gcl'] > .99
                and 0 < row['cut_l1'] <= 8*RADIUS*SPAN*offset+1.e-14,
                "missing first threshold or invalid swept change")
        yield dict(case='threshold', steps=0, offset=offset, step=0, **row)
    for steps in (64, 128, 256):
        for k in range(1, steps+1):
            start, end = (AMPLITUDE*math.sin(math.tau*j/steps) for j in (k-1, k))
            yield dict(case='cycle', steps=steps, offset=0., step=k,
                       **metrics(polygons, start, end))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    records = list(verify())
    for steps in (64, 128, 256):
        series = [row for row in records if row['steps'] == steps]
        print(steps, {key: max(abs(row[key]) for row in series)
                      for key in ('cut_gcl', 'mask_gcl', 'peak_change', 'net_mask')})
    if args.output:
        with args.output.open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
