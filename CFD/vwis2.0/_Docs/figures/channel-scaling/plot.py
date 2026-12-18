#!/usr/bin/env python3
"""Redraw the MAC scaling comparison from the measured runs beside this script."""
import csv
from pathlib import Path
from statistics import median

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
STYLES = {
    "baseline": ("Single GPU", "o", "#152E44"),
    "local": ("Local MPI", "o", "#215D96"),
    "shared": ("Shared host", "D", "#006858"),
    "mixed": ("Shared + TCP", "D", "#006858"),
    "hybrid": ("Shared + UCX", "p", "#875200"),
    "tcp": ("TCP", "^", "#A84417"),
    "ucx": ("UCX", "s", "#693C91"),
}
INK, MUTED = "#152E44", "#456079"


def render(rows):
    data = {}
    for row in rows:
        key = (int(row["gpus"]), int(row["nodes"]), row["path"])
        samples = [float(row[f"run_{i}_ms"]) for i in range(1, 4)]
        data.setdefault(key, {})[row["case"]] = samples

    keys = sorted(data, key=lambda x: (x[0], x[1], list(STYLES).index(x[2])))
    count = len(keys)
    fig = plt.figure(figsize=(12.5, 3.05 + .365 * count), facecolor="white")
    height = fig.get_figheight()
    bottom, top = 1.02 / height, 1 - 1.73 / height

    def row_y(i):
        return top - (i + .5) * (top - bottom) / count

    def label(x, y, value, size=11, color=INK, weight="normal", align="left"):
        fig.text(x, y, value, fontsize=size, color=color, weight=weight, ha=align, va="center")

    label(.036, 1 - .29 / height, "Time per step across A100 layouts", 21, weight="bold")
    label(.036, 1 - .67 / height,
          "MAC channel   /   FP64   /   32 steps per run   /   Lower values are faster", 12, MUTED)
    for x, name in ((.036, "GPUs"), (.098, "Nodes"), (.168, "Path")):
        label(x, top + .23 / height, name, 11, MUTED, "bold")

    for i, (gpus, nodes, path) in enumerate(keys):
        if i and keys[i - 1][0] != gpus:
            y = .5 * (row_y(i - 1) + row_y(i))
            fig.add_artist(Line2D([.035, .965], [y, y], transform=fig.transFigure,
                                  color="#D3DEE7", lw=.9, zorder=0))
        if i == 0 or keys[i - 1][0] != gpus:
            label(.052, row_y(i), str(gpus), 12, weight="bold", align="center")
        label(.119, row_y(i), str(nodes), align="center")
        description, _, color = STYLES[path]
        label(.168, row_y(i), description, 11, color)

    panels = [("strong", .302, "Strong scaling", "512 × 96 × 288 total"),
              ("weak", .656, "Weak scaling", "512 × 12 × 288 per GPU")]
    for case, left, title, grid in panels:
        label(left, top + .50 / height, title, 14, weight="bold")
        label(left, top + .23 / height, grid, 10.5, MUTED)
        label(left + .307, top + .23 / height, "ms", 11, MUTED, "bold", "right")
        ax = fig.add_axes([left, bottom, .244, top - bottom], facecolor="none")
        ax.set_xscale("log", base=2)
        ticks = [2, 4, 8, 16, 32, 64, 128]
        ax.set_xticks(ticks, labels=[str(tick) for tick in ticks])
        ax.set_xlim(1.7, 165)
        ax.set_ylim(count - .5, -.5)
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0, colors=MUTED, labelsize=10, pad=6)
        for edge in ax.spines.values():
            edge.set_visible(False)
        ax.grid(axis="x", color="#E1E9EF", lw=.8)
        baseline = median(data[(1, 1, "baseline")][case])
        ax.axvline(baseline, color=MUTED, lw=1, ls=(0, (3, 3)))
        for i, key in enumerate(keys):
            values = data[key][case]
            mid = median(values)
            _, marker, color = STYLES[key[2]]
            ax.plot([min(values), max(values)], [i, i], color=color, lw=1.8,
                    marker="|", markersize=8, markeredgewidth=1.2, zorder=3)
            ax.scatter(mid, i, marker=marker, color=color, s=46, zorder=4)
            label(left + .307, row_y(i), f"{mid:.2f}", 11, weight="bold", align="right")

    label(.036, .37 / height, "Median and min–max of 3 runs after 1 warm-up.   "
          "Dashed line = single GPU.   Horizontal scales use log₂ milliseconds.", 10.5, MUTED)
    fig.savefig(HERE / "timing.png", dpi=160, facecolor="white", metadata={"Title": "MAC channel scaling"})
    plt.close(fig)


if __name__ == "__main__":
    with (HERE / "timing.csv").open(encoding="utf-8") as stream, mpl.rc_context({"font.family": "DejaVu Sans"}):
        render(csv.DictReader(stream))
