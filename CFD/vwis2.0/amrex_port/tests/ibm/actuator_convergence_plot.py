"""Plot the NREL line grid comparison from the exported CSV tables only."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager
import matplotlib.pyplot as plt

from actuator_audit import check


COLORS = ("#5B6D79", "#0078AC", "#008366", "#C04E00")
MARKERS = ("o", "s", "^", "D")


def plot(root, font, output):
    def table(name):
        with (root / (name+".csv")).open() as stream:
            return list(csv.DictReader(stream))

    summary, stations, profiles, changes = map(table, ("summary", "stations", "profiles", "changes"))
    sizes = [row["n"] for row in summary]
    check(3 <= len(sizes) <= 4 and len(set(sizes)) == len(sizes), "expected three or four grids")
    font_manager.fontManager.addfont(str(font))
    ink = "#152F40"
    mpl.rcParams.update({"font.family": font_manager.FontProperties(fname=str(font)).get_name(),
                         "font.size": 10, "text.color": ink, "axes.labelcolor": ink, "axes.titlepad": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#91A0A9",
                         "xtick.color": ink, "ytick.color": ink, "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.5))
    fig.subplots_adjust(left=.085, right=.97, bottom=.12, top=.83, hspace=.54, wspace=.23)
    a, b, c, d = axes.flat
    for ax in axes.flat:
        ax.grid(axis="y", color="#DCE4E9", lw=.75, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
    row = summary[0]
    fig.text(.085, .951, "叶尖环带的网格加密试验", fontsize=17, weight="bold")
    fig.text(.97, .952, f"致动线     /     第 {row['turns']} 圈末     /     每圈 {row['steps_per_turn']} 步"
             f"     /     样条尺度 {float(row['width_m']):g} m", fontsize=10.5, ha="right")
    a.set_title("a   每个截面的正 Q 峰值", loc="left")
    b.set_title("b   峰值所在方位的径向剖面", loc="left")
    c.set_title("c   峰的径向半高全宽", loc="left")
    d.set_title("d   相邻网格的相对差异", loc="left")

    for i, n in enumerate(sizes):
        def series(rows, key):
            return np.array([float(r[key]) for r in rows if r["n"] == n])
        style = dict(c=COLORS[i], lw=1.6, marker=MARKERS[i], markersize=3.8, markerfacecolor="white")
        x = series(stations, "x_D")
        a.plot(x, series(stations, "q_peak"), **style, markevery=2, label=f"每直径 {n} 格")
        c.plot(x, series(stations, "q_peak_width_D")*126., **style, markevery=2)
        b.plot(series(profiles, "r_R"), series(profiles, "q"), **style, markevery=4)
    fig.legend(*a.get_legend_handles_labels(), frameon=False, ncol=len(sizes), loc="upper left",
               bbox_to_anchor=(.075, .94), columnspacing=2.0)
    for ax in (a, c):
        ax.set(xlabel=r"下游距离  $x/D$", xticks=[.125, .25, .375, .5])
        ax.set_ylim(bottom=0)
    a.set_ylabel(r"$Q_+ D^2 / U_\infty^2$")
    b.set(xlabel=r"径向位置  $r/R$", ylabel=r"$Q D^2 / U_\infty^2$", xticks=np.arange(.85, 1.16, .05))
    b.axhline(0., color="#79909B", lw=.7)
    c.set_ylabel("半高全宽 (m)")

    labels = ("Q 场", r"$\omega_\theta$ 场", "正 Q 面积积分")
    for i, metric in enumerate(("q", "omega_theta", "q_pos_area")):
        values = [float(row["l2_relative"] or "nan") for row in changes if row["metric"] == metric]
        d.plot(np.arange(len(values)), np.array(values)*100., marker=MARKERS[i+1],
               c=COLORS[i+1], lw=1.7, label=labels[i])
    d.axhline(5., color=COLORS[0], ls="--", lw=1., label="5% 限值")
    d.set_xticks(range(len(sizes)-1), [f"{m} → {n}" for m, n in zip(sizes, sizes[1:])])
    d.set_ylim(0., 1.3*d.get_ylim()[1])
    d.set(ylabel=r"相对 $L_2$ 差 (%)", xlabel="每直径格数")
    d.legend(frameon=False, ncol=2, fontsize=9, loc="upper center", columnspacing=1.2)
    fig.text(.085, .025, "图 b 取 x/D = "+profiles[0]["x_D"]+
             "，各档分别沿最强峰所在方位取样。图 d 在相同物理位置比较，分母取细网格的范数。", fontsize=10)
    fig.savefig(output, dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--font", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("provide a new output path")
    plot(args.data, args.font, args.out)


if __name__ == "__main__":
    main()
