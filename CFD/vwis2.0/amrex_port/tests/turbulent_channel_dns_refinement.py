#!/usr/bin/env python3
"""Compare two completed channel resolutions on common physical support.

The manifest supplies dns_dir, coarse and fine. Each resolution lists
[report, samples] pairs in restart order. Paths are relative to the manifest.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from turbulent_channel_dns import (
    PROFILE, SCHEMA, analyze, atomic_write, check_output_paths, close, hash_file,
    profile_error, read_dns, require, strict_json,
)


def refinement(coarse, fine, dns_dir):
    coarse_report, coarse_rows = coarse
    fine_report, fine_rows = fine
    for side, report in (("coarse", coarse_report), ("fine", fine_report)):
        require(report["production_readiness"]["passed"], f"{side}: production readiness criteria failed")
        require(report["dns_comparison"]["available"], f"{side}: DNS comparison is unavailable")
    configs = [report["configuration"] for report in (coarse_report, fine_report)]
    fixed = ("lx", "lz", "stretch", "retau", "nu", "cs", "acceleration", "density", "half_height")
    require(all(close(configs[0][key], configs[1][key]) for key in fixed),
            "coarse and fine runs use different physical setups")
    grids = [[config[key] for key in ("nx", "ny", "nz")] for config in configs]
    require(all(a <= b for a, b in zip(*grids)) and grids[0] != grids[1],
            "fine case must refine at least one direction without coarsening another")
    dns_y, dns_profiles = read_dns(dns_dir)
    result = {}
    for normalization in ("drive", "measured"):
        result[normalization] = {}
        for quantity in (*PROFILE, "native_total_plus"):
            a, b = [np.array([(row["y_over_delta"], row["dy"], row["value_plus"])
                              for row in rows if row["normalization"] == normalization and
                              row["quantity"] == quantity]).T for rows in (coarse_rows, fine_rows)]
            support = (a[0] >= max(dns_y[0], b[0].min())) & (a[0] <= min(dns_y[-1], b[0].max()))
            require(support.any(), f"{quantity}: no common profile support")
            y, dy, coarse_values = a[:, support]
            fine_values = np.interp(y, b[0], b[2])
            coarse_error, fine_error = [
                profile_error(y, dy, values, dns_y, dns_profiles[quantity])
                for values in (coarse_values, fine_values)
            ]
            result[normalization][quantity] = {
                "coarse": coarse_error, "fine": fine_error,
                "relative_l2_change": fine_error["dy_weighted_relative_l2"]-coarse_error["dy_weighted_relative_l2"],
                "support": {"y_over_delta": y.tolist(), "physical_dy": dy.tolist(),
                            "coarse": coarse_values.tolist(), "fine": fine_values.tolist(),
                            "dns": np.interp(y, dns_y, dns_profiles[quantity]).tolist()},
            }
    return {
        "schema_version": SCHEMA, "passed": True,
        "comparison_grid": "coarse physical wall distances on the common DNS/fine support, weighted by coarse dy",
        "interpolation": "piecewise linear for fine LES and DNS, no extrapolation",
        "coarse": {"grid": grids[0], "segments": coarse_report["segments"],
                   "statistics": coarse_report["statistics"], "dns_agreement": coarse_report["dns_agreement"]},
        "fine": {"grid": grids[1], "segments": fine_report["segments"],
                 "statistics": fine_report["statistics"], "dns_agreement": fine_report["dns_agreement"]},
        "dns_reference": fine_report["dns_reference"],
        "common_support_errors": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = strict_json(args.manifest.read_text(encoding="utf-8"))
        require(type(manifest["schema_version"]) is int and manifest["schema_version"] == SCHEMA,
                "unsupported refinement manifest schema")
        base = args.manifest.parent
        dns_dir = base/manifest["dns_dir"]
        chains = []
        for label in ("coarse", "fine"):
            entries = manifest[label]
            require(isinstance(entries, list) and entries and all(
                isinstance(pair, list) and len(pair) == 2 and all(isinstance(path, str) for path in pair)
                for pair in entries
            ), f"{label}: supply one or more [report, samples] pairs")
            chains.append([(base/report, base/samples) for report, samples in entries])
        inputs = [args.manifest, *(path for chain in chains for pair in chain for path in pair)]
        inputs.extend(path for path in dns_dir.glob("LM_Channel_0180_*.dat"))
        check_output_paths(inputs, [args.output])
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"Channel refinement rejected configuration: {error}", file=sys.stderr)
        return 1
    try:
        coarse, fine = [analyze(chain, dns_dir) for chain in chains]
        report = refinement(coarse, fine, dns_dir)
        report["manifest_sha256"] = hash_file(args.manifest)
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"Channel refinement rejected data: {error}", file=sys.stderr)
        report = {"schema_version": SCHEMA, "passed": False, "error": str(error)}
    try:
        atomic_write(args.output, lambda f: f.write(json.dumps(report, indent=2, allow_nan=False)+"\n"))
    except (OSError, ValueError) as error:
        print(f"Could not write channel refinement audit: {error}", file=sys.stderr)
        return 1
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
