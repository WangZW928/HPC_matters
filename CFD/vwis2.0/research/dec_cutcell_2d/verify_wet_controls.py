"""Separate pressure impulse and transport flux in the moving-cavity vortex test."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from hybrid import check
from verify_predictor import vortex_flux
from verify_wet import round_trip


CASES = ('projected', 'exact_flux', 'exact_pressure', 'both')


def substitute(slab, speed, dt, h, case):
    """Only replace the selected input after the original HHO solve."""
    flux = slab.flux
    impulse = slab.impulse
    if case in ('exact_flux', 'both'):
        flux = {}
        for k in slab.flux:
            face = slab.faces[k]
            # A compact vortex stays clear of all cut faces, where the
            # streamfunction vanishes. Only translation uses open time.
            normal = face.weights.sum()*(speed @ face.normal)
            flux[k] = dt*(normal+vortex_flux(face, h))
        balance = max(abs(dv+sum(sign*flux[k] for k, sign in sides if k >= 0))
                      for dv, sides in zip(slab.new-slab.old, slab.sides))
        check(balance/h**2 < 1.e-10, 'reference mass balance')
    if case in ('exact_pressure', 'both'):
        # Integrate -p=x^2+xy+y^2 on the same space-time patches, including
        # the moving wall. A constant datum cancels around a closed cell.
        impulse = {}
        for k, face in slab.faces.items():
            x, y = face.points.T
            impulse[k] = dt*(face.weights @ (x*x+x*y+y*y))*face.normal
        # Independently integrate the linear pressure gradient over each
        # time-averaged cell. This also checks wall orientation and sign.
        x, y = slab.centroids.T
        expected = dt*slab.volumes[:, None]*np.column_stack([2*x+y, x+2*y])
        observed = np.array([sum(sign*impulse[k] for k, sign in sides)
                             for sides in slab.sides])
        check(np.max(abs(observed-expected)) < 1.e-12, 'reference pressure impulse')
    return replace(slab, flux=flux, impulse=impulse)


def verify(exe, case, full):
    def control(slab, speed, dt, h):
        return substitute(slab, speed, dt, h, case)

    for n in ([16, 32] if full else [16]):
        for substeps in ([1, 2, 4] if full else [1]):
            rows = list(round_trip(exe, n, substeps, True, True, control=control))
            check(sum(r['entered'] for r in rows) == sum(r['retired'] for r in rows) > 0,
                  'missing wet-set changes')
            print(case, n, len(rows), rows[-1]['velocity_rms'], flush=True)
            for row in rows:
                row['case'] = case
                yield row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('--case', choices=CASES)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    cases = (args.case,) if args.case else CASES
    rows = [r for case in cases for r in verify(args.exe.resolve(), case, args.full)]
    if args.output:
        with args.output.open('x', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
