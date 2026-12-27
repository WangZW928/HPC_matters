"""Plot the matched zero-external-torque shaft starts in rotor_vwis_study."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

from rotor_feedback import close, require
from rotor_torque_study import WIDTHS


def read(files):
    values = {}
    for path in files:
        record = json.loads(path.read_text())
        width = record["width"]
        require(record["status"] == "PASS" and record["steps"] == 144 and width in WIDTHS,
                f"{path}: unexpected shaft audit")
        for case in record["results"]:
            if case["external"] != 0.:
                continue
            key = width, case["source"]
            require(key not in values, f"{path}: duplicate {key}")
            pair = [case[rule]["omega"] for rule in ("endpoint", "trapezoidal")]
            require(all(map(math.isfinite, pair)), f"{path}: nonfinite speed")
            close(pair[1]-pair[0], case["omega_change"], "speed difference", 1.e-14)
            values[key] = pair + [case["omega_change"]]
    require(set(values) == {(w, s) for w in WIDTHS for s in ("surface", "reaction")},
            "missing grid or shaft load")
    return values


def plot(values, output, font):
    font_manager.fontManager.addfont(str(font))
    family = font_manager.FontProperties(fname=str(font)).get_name()
    ink = "#172f42"
    style = {"font.family": family, "font.size": 11, "text.color": ink, "axes.labelcolor": ink,
             "axes.edgecolor": "#8294a1", "axes.spines.right": False, "axes.spines.top": False,
             "xtick.color": ink, "ytick.color": ink, "legend.frameon": False}
    with mpl.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
        fig.subplots_adjust(left=.085, bottom=.16, right=.98, top=.76, wspace=.27)
        for ax, column, factor, title, unit, digits in (
                (axes[0], 1, 1., "a    取前后两步流体矩的平均值", "末角速度", 4),
                (axes[1], 2, 1.e4, "b    与只取当前步力矩的差值", r"末角速度变化（$\times 10^{-4}$）", 2)):
            ax.set_title(title, loc="left", pad=12, fontsize=13, weight="bold")
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dae3e9", linewidth=.7)
            ax.axhline(0, color="#738697", lw=.9)
            for source, label, color, offset, hatch in (
                    ("surface", "表面力矩反馈", "#00649b", -.19, ""),
                    ("reaction", "离散反力矩反馈", "#a44016", .19, "///")):
                heights = [factor*values[w, source][column] for w in WIDTHS]
                pos = [i+offset for i in range(len(WIDTHS))]
                ax.bar(pos, heights, .34, color=color, edgecolor="white", linewidth=.5,
                       label=label, hatch=hatch)
                for x, y in zip(pos, heights):
                    ax.annotate(f"{y:.{digits}f}", (x, y), xytext=(0, 4 if y >= 0 else -4),
                                textcoords="offset points", ha="center",
                                va="bottom" if y >= 0 else "top", color=color, fontsize=9.2)
            ax.margins(y=.18)
            ax.set_xticks(range(len(WIDTHS)))
            ax.set_xticklabels(WIDTHS)
            ax.set(xlabel="沿轴向的网格数", ylabel=unit)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, columnspacing=3)
        fig.savefig(output, dpi=200, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs=3, help="audited starts JSON for each grid")
    parser.add_argument("--font", type=Path, required=True, help="CJK font file")
    parser.add_argument("--output", type=Path, required=True, help="output figure and sibling .csv")
    args = parser.parse_args()
    values = read(args.inputs)
    with args.output.with_suffix(".csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("nx", "source", "endpoint", "trapezoidal", "difference"))
        for key, data in sorted(values.items()):
            writer.writerow((*key, *data))
    plot(values, args.output, args.font)


if __name__ == "__main__":
    main()
