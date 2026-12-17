#!/usr/bin/env python3
"""Plot SHA-verified turbulent-channel profiles against the original Lee–Moser points."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from turbulent_channel_dns import (DNS_FILES, DNS_RETAU, SCHEMA, check_output_paths, hash_file,
                                    read_dns, require, strict_json)


PROFILE_PANELS = {
    "U_plus": r"$U^+$",
    "u_rms_plus": r"$u_{\mathrm{rms}}^+$",
    "v_rms_plus": r"$v_{\mathrm{rms}}^+$",
    "w_rms_plus": r"$w_{\mathrm{rms}}^+$",
    "minus_uv_plus": r"$-\langle u'v'\rangle^+$",
}
TKE_LABEL = r"Resolved $k^+$"
STRESS_LABEL = r"$\tau_{\mathrm{total}}^+$"
FIGURE_SIZE = (9.0, 5.8)
NEAR_WALL_Y_MAX = 50.0
LES = [
    {"color": "#006BA4", "marker": "o", "linestyle": "-", "markerfacecolor": "#006BA4"},
    {"color": "#A74504", "marker": "s", "linestyle": "--", "markerfacecolor": "none"},
]
COMPONENTS = {
    "viscous_plus": ("LES molecular", "#40454C", "-."),
    "sgs_plus": ("LES SGS", "#526F3E", ":"),
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.65,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "grid.color": "#D7DBE1",
    "grid.linewidth": 0.45,
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def wall_coordinate_reynolds(label, report, normalization):
    setup = report["configuration"]
    half, viscosity = setup["half_height"], setup["nu"]
    stress = (setup["acceleration"]*half if normalization == "drive"
              else report["statistics"]["wall_shear_mean"])
    require(all(math.isfinite(v) and v > 0 for v in (half, viscosity, stress)),
            f"{label}: invalid wall-coordinate scale")
    friction = math.sqrt(stress)
    if normalization == "measured":
        require(math.isclose(friction, report["statistics"]["u_tau_measured"], rel_tol=2e-11),
                f"{label}: inconsistent measured friction velocity")
    reynolds = friction*half/viscosity
    require(math.isfinite(reynolds) and reynolds > 0, f"{label}: invalid wall-coordinate Reynolds number")
    return reynolds


def dns_wall_coordinates(directory, y_over_delta):
    # The tabulated wall coordinate retains the DNS reference scale and
    # precision. The physical coordinate was verified by read_dns.
    name, expected_hash, _ = DNS_FILES[0]
    raw = (directory/name).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected_hash, f"{name}: DNS SHA256 mismatch")
    y_plus = np.loadtxt(io.BytesIO(raw), comments="%", usecols=1)
    require(y_plus.shape == y_over_delta.shape and np.isfinite(y_plus).all()
            and (y_plus >= 0).all() and (np.diff(y_plus) > 0).all()
            and np.allclose(y_plus, DNS_RETAU*y_over_delta, atol=5e-4, rtol=0),
            f"{name}: inconsistent DNS wall coordinates")
    return y_plus


def load_case(label, report_path, table_path, normalization, near_wall=False):
    report = strict_json(report_path.read_text(encoding="utf-8"))
    require(report["schema_version"] == SCHEMA and report["dns_comparison"]["available"] is True,
            f"{label}: a completed DNS comparison is required")
    require(report["dns_reference"]["profiles"] == {name: digest for name, digest, _ in DNS_FILES},
            f"{label}: DNS pin in report disagrees with the current reference")
    table_contract = report["profile_table"]
    require(hash_file(table_path) == table_contract["sha256"], f"{label}: profile table SHA256 mismatch")
    reynolds = wall_coordinate_reynolds(label, report, normalization) if near_wall else None
    arrays = {}
    num_rows = 0
    with table_path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            num_rows += 1
            if row["normalization"] == normalization:
                x = float(row["y_over_delta"])
                value = float(row["value_plus"])
                block_sd = float(row["block_sd_plus"]) if row["block_sd_plus"] else math.nan
                require(math.isfinite(x) and 0 <= x <= 1 and math.isfinite(value)
                        and (math.isnan(block_sd) or math.isfinite(block_sd) and block_sd >= 0),
                        f"{label}: invalid value in profile table")
                if near_wall:
                    wall_x = float(row["y_plus"])
                    require(math.isfinite(wall_x) and wall_x >= 0
                            and math.isclose(wall_x, x*reynolds, rel_tol=2e-11, abs_tol=2e-11),
                            f"{label}: inconsistent {normalization} y_plus for {row['quantity']}")
                    x = wall_x
                arrays.setdefault(row["quantity"], []).append((x, value, block_sd))
    require(num_rows == table_contract["rows"], f"{label}: incomplete profile table")
    for field, values in arrays.items():
        data = np.asarray(values).T
        require((np.diff(data[0]) > 0).all(), f"{label}: duplicated or unordered {field} coordinates")
        arrays[field] = data
    return label, report, arrays


def select_panels(cases):
    show_tke = any(report.get("method") == "native_vwis_implicit" for _, report, _ in cases)
    panels = dict(PROFILE_PANELS)
    if show_tke:
        panels["k_plus"] = TKE_LABEL
    else:
        panels["native_total_plus"] = STRESS_LABEL

    for label, _, data in cases:
        required = panels if show_tke else (*panels, *COMPONENTS, "drive_linear_plus")
        for field in required:
            require(field in data, f"{label}: missing {field} profile")
        if show_tke:
            y, k, _ = data["k_plus"]
            rms = [data[field] for field in ("u_rms_plus", "v_rms_plus", "w_rms_plus")]
            require(all(np.array_equal(y, component[0]) for component in rms),
                    f"{label}: resolved TKE and RMS coordinates differ")
            expected_k = 0.5 * sum(component[1]**2 for component in rms)
            require(np.allclose(k, expected_k, atol=2e-11, rtol=2e-11),
                    f"{label}: resolved TKE disagrees with the three RMS profiles")
    return panels


def describe_cases(cases):
    descriptions = []
    for label, report, _ in cases:
        config = report["configuration"]
        sampling = report["sampling"]
        grid = " × ".join(str(config[d]) for d in ("nx", "ny", "nz"))
        retau = report["statistics"]["re_tau_measured"]
        measured = f"{retau:.1f}" if retau is not None else "undefined"
        if any(segment["backend"] == "synthetic" for segment in report["segments"]):
            status = "manufactured test data"
        elif report["production_readiness"]["passed"]:
            status = "production criteria met"
        else:
            status = "diagnostic window" if report["guard"]["passed"] else "run guard failed"
        descriptions.append(f"{label}: {grid} cells, measured Re_tau {measured}, "
                            f"averaged over {sampling['sample_outer_times']:.4g} outer time units "
                            f"({len(sampling['blocks'])} blocks), {status}.")
    return descriptions


def figure_caption(cases, panels, normalization, near_wall=False):
    norm = "the imposed drive" if normalization == "drive" else "the mean wall shear"
    note = f"LES wall units use the friction velocity from {norm}."
    has_spread = any((displayed_profile(data[field], near_wall)[2] > 0).any()
                     for _, _, data in cases for field in panels)
    figure_note = note
    if near_wall:
        les_scale = "drive-based" if normalization == "drive" else "measured"
        figure_note = f"LES uses {les_scale} wall units. DNS uses tabulated y⁺."
    if has_spread:
        figure_note += (" Shading shows ±1 block SD." if near_wall
                        else " Shading gives ±1 block SD where available.")
    caption = [
        f"Plane-channel LES profiles compared with Lee–Moser DNS (JFM 774, 2015, Re_tau = {DNS_RETAU:.3f}).",
    ]
    if near_wall:
        caption += [
            f"Near-wall view over 0 ≤ y+ ≤ {NEAR_WALL_Y_MAX:g}. {note} "
            "Each LES uses its own validated CSV y+ coordinates. DNS uses its tabulated y+.",
            "Markers retain the original sample locations. The line U+ = y+ shows the viscous-sublayer "
            "relation over 0 ≤ y+ ≤ 5. The visible RMS panels use separate ordinate ranges.",
            "The audit's statistical errors compare profiles on the common physical y/delta support.",
        ]
    else:
        caption += [
            f"Wall distance is scaled by the channel half-height. {note} DNS uses its reference friction velocity.",
            "Markers show the original profile locations. The DNS points end before the centerline.",
        ]
    if has_spread:
        caption.append("Shading gives one standard deviation across each case's equal-duration blocks.")
    if "k_plus" in panels:
        caption.append("Resolved LES k+ is half the sum of the three squared RMS velocities in wall units. "
                       "The DNS markers in that panel show the reference k+.")
    else:
        caption.append(f"The molecular, SGS and drive curves in the total-shear panel are for {cases[0][0]}.")
    descriptions = describe_cases(cases)
    return figure_note, " ".join([*caption, *descriptions]), descriptions


def displayed_profile(data, near_wall):
    return data[:, data[0] <= NEAR_WALL_Y_MAX] if near_wall else data


def write_figure(cases, dns, x_dns, panels, normalization, figure_note, output, dpi, near_wall=False):
    if near_wall:
        for label, _, data in cases:
            for field in panels:
                require((data[field][0] <= NEAR_WALL_Y_MAX).any(),
                        f"{label}: no {field} samples with y_plus at most {NEAR_WALL_Y_MAX:g}")
    x_limit = NEAR_WALL_Y_MAX if near_wall else 1
    ticks = np.linspace(0, x_limit, 6 if near_wall else 5)
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=FIGURE_SIZE, sharex=True)
        fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.16, hspace=0.34, wspace=0.40)

        for axis, (field, ylabel) in zip(axes.flat, panels.items()):
            axis.set_xlim(0, x_limit)
            axis.set_xticks(ticks)
            axis.set_ylabel(ylabel)
            axis.grid(axis="y", zorder=0)
            axis.axhline(0, color="#999999", linewidth=0.55, zorder=1)
            dns_label = rf"Lee–Moser DNS ($Re_{{\tau}}={DNS_RETAU:.3f}$)"
            x_ref, y_ref = displayed_profile(np.vstack((x_dns, dns[field])), near_wall)
            handles = axis.plot(x_ref, y_ref, label=dns_label, color="#262626", linestyle="none",
                                marker=".", markersize=2.4, zorder=5)
            for i, (label, _, data) in enumerate(cases):
                x, y, sd = displayed_profile(data[field], near_wall)
                if (sd > 0).any():
                    axis.fill_between(x, y-sd, y+sd, color=LES[i]["color"], alpha=0.12,
                                      linewidth=0, zorder=2)
                handles += axis.plot(x, y, label=label, **LES[i], linewidth=1.25,
                                     markersize=3.2, markeredgewidth=0.65, zorder=4+i)
            if field == "U_plus":
                if near_wall:
                    reference, = axis.plot([0, 5], [0, 5], linestyle=":", color="#525B65", linewidth=1.15,
                                          label=r"Viscous sublayer $U^+=y^+$", zorder=6)
                    axis.legend(handles=[reference], loc="lower right", frameon=False, fontsize=7.5)
                fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.982),
                           ncol=len(handles), frameon=False, handlelength=2.2, columnspacing=1.8)
            if field == "native_total_plus":
                datum = cases[0][2]
                terms = []
                for key, (component, color, linestyle) in COMPONENTS.items():
                    terms += axis.plot(*displayed_profile(datum[key], near_wall)[:2], label=component, color=color,
                                       linestyle=linestyle, linewidth=0.95, zorder=3)
                force_label = (r"$1-y/\delta$" if normalization == "drive" and not near_wall
                               else "Imposed drive (LES 1)")
                terms += axis.plot(*displayed_profile(datum["drive_linear_plus"], near_wall)[:2],
                                   label=force_label, color="#272727",
                                   linewidth=0.9, linestyle=(0, (5, 3)), zorder=3)
                axis.legend(handles=terms, loc="best", frameon=False, fontsize=7.5, handlelength=2.6)
        if not near_wall:
            rms_axes = (axes[0, 1], axes[0, 2], axes[1, 0])
            lower = min(0, *(axis.get_ylim()[0] for axis in rms_axes))
            upper = max(axis.get_ylim()[1] for axis in rms_axes)
            for axis in rms_axes:
                axis.set_ylim(lower, upper)
        for axis in axes[1]:
            axis.set_xlabel(r"Wall distance $y^+$" if near_wall else r"Wall distance $y/\delta$")

        fig.text(0.09, 0.045, figure_note, fontsize=8.1, va="bottom", color="#293039")
        fig.savefig(output.with_suffix(".pdf"),
                    metadata={"Title": "Plane-channel LES profiles versus Lee–Moser DNS",
                              "CreationDate": None, "ModDate": None})
        fig.savefig(output.with_suffix(".png"), dpi=dpi)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=3, action="append", required=True, metavar=("LABEL", "REPORT", "CSV"))
    parser.add_argument("--dns-dir", required=True, type=Path)
    parser.add_argument("--normalization", choices=("drive", "measured"), default="drive")
    parser.add_argument("--near-wall", action="store_true", help="show the original points at 0 <= y+ <= 50")
    parser.add_argument("--output", required=True, type=Path, help="output prefix for PDF, PNG and manifest")
    parser.add_argument("--dpi", default=300, type=int)
    args = parser.parse_args()
    try:
        require(1 <= len(args.case) <= 2 and args.dpi > 0, "choose one or two cases and a positive DPI")
        require(len({case[0] for case in args.case}) == len(args.case), "case labels must be unique")
        raw_cases = [(label, Path(report), Path(csv_path)) for label, report, csv_path in args.case]
        inputs = [path for _, report, table in raw_cases for path in (report, table)]
        inputs.extend(args.dns_dir/name for name, _, _ in DNS_FILES)
        destinations = [args.output.with_suffix(suffix) for suffix in (".pdf", ".png", ".json")]
        check_output_paths(inputs, destinations)
        cases = [load_case(*case, args.normalization, near_wall=args.near_wall) for case in raw_cases]
        y_dns, dns = read_dns(args.dns_dir)
        x_dns = dns_wall_coordinates(args.dns_dir, y_dns) if args.near_wall else y_dns
        panels = select_panels(cases)
        figure_note, caption, case_annotations = figure_caption(cases, panels, args.normalization, args.near_wall)
        write_figure(cases, dns, x_dns, panels, args.normalization, figure_note, args.output, args.dpi, args.near_wall)
        manifest = {
            "cases": [{"label": label, "audit": str(report), "audit_sha256": hash_file(report),
                       "profiles_csv": str(table), "profiles_csv_sha256": hash_file(table)}
                      for label, report, table in raw_cases],
            "rendered_case_annotations": [figure_note],
            "case_annotations": case_annotations,
            "caption": caption,
            "panel_quantities": list(panels),
            "dns_reference": cases[0][1]["dns_reference"],
            "normalization": args.normalization,
            "near_wall": args.near_wall,
            "horizontal_coordinate": "y_plus" if args.near_wall else "y_over_delta",
            "horizontal_limits": [0, NEAR_WALL_Y_MAX if args.near_wall else 1],
            "audit_comparison_support": "Common physical y_over_delta support",
            "uncertainty": "Profile SD among equal-duration blocks, scaled with a run-wide friction velocity",
            "interpolation": "Actual DNS and LES positions. LES lines connect adjacent rows.",
            "size_inches": list(FIGURE_SIZE),
            "png_dpi": args.dpi,
            "matplotlib": mpl.__version__,
            "outputs": {suffix: hash_file(args.output.with_suffix(suffix)) for suffix in (".pdf", ".png")},
        }
        if args.near_wall:
            manifest["wall_coordinate_re_tau"] = {
                "dns": DNS_RETAU,
                "les": {label: wall_coordinate_reynolds(label, report, args.normalization)
                        for label, report, _ in cases},
            }
            manifest["viscous_sublayer_reference"] = {"relation": "U_plus = y_plus", "y_plus_limits": [0, 5]}
        args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        print(f"Channel figure rejected input: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
