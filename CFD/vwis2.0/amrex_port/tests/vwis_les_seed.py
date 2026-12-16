#!/usr/bin/env python3
"""Build the reproducible three-dimensional LES seed on a prepared NASA grid."""

import argparse
import json
from pathlib import Path

import numpy as np

from vwis_time_series_audit import (
    audit_geometry, checksum, full_initial_fields, require, staged_flux, validate_les_seed,
)


def curl_seed(nodes, base_flux):
    potential = []
    amplitudes = (.027, .012, .016)
    for d, amplitude in enumerate(amplitudes):
        axis = 2-d
        low = np.take(nodes, range(nodes.shape[axis]-1), axis=axis)
        high = np.take(nodes, range(1, nodes.shape[axis]), axis=axis)
        x, y, z = np.moveaxis(.5*(low+high), -1, 0)
        if d == 1:
            bottom, top = nodes[:, :1, :, 1], nodes[:, -1:, :, 1]
        else:
            bottom, top = y[:, :1], y[:, -1:]
        height = top-bottom
        require(np.all(height > 0), "nonpositive wall-normal height in LES seed geometry")
        s = (y-bottom)/height
        envelope = np.sin(np.pi*s)**2 * np.exp(-((z-.75)/3.3)**2)
        edge = np.diff(nodes[..., d], axis=axis)
        value = envelope*np.cos(2*np.pi*(x+1)+d*.65)*np.cos(1.4*z+d)*amplitude*edge
        # Vanishing edge potential tangent to each physical boundary keeps
        # its original normal flux. Duplicate the span-periodic seam.
        if d != 1:
            value[:, [0, -1]] = 0
        if d != 2:
            value[[0, -1]] = 0
        if d != 0:
            value[..., -1] = value[..., 0]
        potential.append(value)
    i, j, k = potential
    curl = (np.diff(k, axis=1)-np.diff(j, axis=0),
            np.diff(i, axis=0)-np.diff(k, axis=2),
            np.diff(j, axis=2)-np.diff(i, axis=1))
    return [original + perturbation for original, perturbation in zip(base_flux, curl)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="prepared full NASA channel directory")
    parser.add_argument("--output", type=Path, required=True, help="new face flux file")
    args = parser.parse_args()
    try:
        inputs, geometry = audit_geometry(args.inputs)
        base_flux, _ = full_initial_fields(geometry.nodes, geometry.areas, inputs["outlet"])
        require(all(np.array_equal(a, b) for a, b in zip(base_flux, staged_flux(args.inputs, geometry.areas))),
                "staged flux differs from the independently regenerated seed")
        flux = curl_seed(geometry.nodes, base_flux)
        diagnostics = validate_les_seed(flux, base_flux, geometry)
        with args.output.open("x") as file:
            for component in flux:
                np.savetxt(file, component.reshape(-1, component.shape[-1]), fmt="%.17g")
        diagnostics.update(grid_sha256=inputs["grid_sha256"], base_seed_sha256=inputs["initial_faces_sha256"],
                           initial_faces_sha256=checksum(args.output), output=str(args.output))
    except (RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps(diagnostics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
