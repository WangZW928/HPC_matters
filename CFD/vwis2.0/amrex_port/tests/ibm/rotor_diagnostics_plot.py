"""Plot verified cylinder and three-blade histories for the IBM/FSI study."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

import rotor_torque_study as rotor
import spinup_audit as cylinder
from rotor_implicit import check_shaft

INK = "#172f42"
BLUE = "#00649b"
RED = "#a44016"
GREEN = "#00745f"
WIDTHS = (32, 64, 96)


def load(spinup, shaft, rotor_width):
    data, inputs = {}, []
    for width in WIDTHS:
        for order in (0, 1):
            name = spinup / f"spin-{width}-160-{order}-1.5-1-1.log"
            rows = cylinder.read(name)
            cylinder.audit(rows, steps=160)
            data[width, order] = rows
            inputs.append(str(name))
    for mode in ("surface", "reaction"):
        for value in ("-0.03", "0", "0.03"):
            name = shaft / f"{mode}-{rotor_width}-144-{value}.csv"
            rows = rotor.read(name, rotor_width, 144)
            check_shaft(rows, rotor.MODES[mode], hold=40, dt=.0025, applied_torque=float(value))
            data[mode, value] = rows
            inputs.append(str(name))
    return data, inputs


def draw(data, output, font, rotor_width):
    if font:
        font_manager.fontManager.addfont(str(font))
    family = font_manager.FontProperties(fname=str(font)).get_name() if font else "sans-serif"
    style = {"font.family": family, "font.size": 10.5, "text.color": INK,
             "axes.labelcolor": INK, "axes.labelpad": 5, "xtick.color": INK,
             "ytick.color": INK, "axes.edgecolor": "#81929e", "axes.spines.top": False,
             "axes.spines.right": False, "axes.linewidth": .8, "lines.linewidth": 1.9,
             "legend.fontsize": 9, "legend.frameon": False, "savefig.facecolor": "white"}
    with mpl.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.7))
        fig.subplots_adjust(left=.085, right=.97, top=.93, bottom=.087, wspace=.27, hspace=.5)
        titles = ("a    圆柱起转，96 格，二次重构", "b    圆柱末步剪切矩误差，t = 0.25",
                  f"c    三叶片，{rotor_width} 格，表面力矩反馈",
                  f"d    三叶片，{rotor_width} 格，离散反力矩反馈")
        for ax, title in zip(axes.flat, titles):
            ax.set_title(title, loc="left", color=INK, fontsize=13, weight="bold", pad=11)
            ax.grid(axis="y", color="#dfe5e8", lw=.72)
            ax.set_axisbelow(True)
            ax.tick_params(length=3, pad=4)
        left, right = axes[0]
        rows = data[96, 1]
        for key, label, color, ls, mark in (
                ("exact", "无界流解析矩", INK, "-", None),
                ("sampled_exact", "解析速度取矩", GREEN, "--", "s"),
                ("body_viscous", "计算速度取矩", RED, "-", "o")):
            left.plot([r["t"] for r in rows], [r[key] for r in rows],
                      label=label, color=color, ls=ls, marker=mark, ms=4, markevery=(15, 16))
        left.set(xlabel="时间", ylabel="黏性矩", xlim=(0, .255), ylim=(-.55, .02))
        left.legend(loc="lower left")

        for order, scheme, color in ((0, "线性", BLUE), (1, "二次", RED)):
            for key, field, ls in (("body_viscous", "计算速度", "-"),
                                   ("sampled_exact", "解析速度", "--")):
                last = [data[width, order][-1] for width in WIDTHS]
                errors = [100 * abs(r[key] / r["exact"] - 1) for r in last]
                right.plot(WIDTHS, errors, color=color, ls=ls, marker="s" if order else "o", ms=6,
                           markerfacecolor="white" if ls == "--" else color,
                           label=scheme + " · " + field)
        right.set(xlabel="横向格数", ylabel="相对误差（%）", xticks=WIDTHS,
                  xlim=(26, 102), ylim=(0, 70))
        right.legend(loc="upper center", ncol=2, columnspacing=1.5)

        for ax, mode in zip(axes[1], ("surface", "reaction")):
            ax.axvspan(0, .1, color="#edf1f3", lw=0)
            ax.axvline(.1, color="#758a95", ls=":", lw=1.1)
            ax.text(.05, .079, "锁轴", ha="center", color="#405668", fontsize=10)
            for value, label, color, ls, marker in (
                    ("0.03", "+0.03", BLUE, "-", "^"), ("0", "0", INK, "--", "o"),
                    ("-0.03", "−0.03", RED, "-.", "v")):
                rows = data[mode, value]
                ax.plot([r["time"] for r in rows], [r["rotor_omega"] for r in rows], color=color,
                        ls=ls, marker=marker, markevery=(54, 18), ms=5, label=label)
            ax.set(xlabel="时间", ylabel="角速度", xlim=(0, .367), ylim=(-.006, .16),
                   xticks=(0, .1, .2, .3, .36), yticks=(0, .03, .06, .09, .12, .15))
            ax.legend(loc="upper center", bbox_to_anchor=(.136, 1.), title="恒定外矩",
                      title_fontsize=9, handlelength=2.4, handletextpad=.4)
        for ax in axes.flat:
            lo, hi = ax.get_ylim()
            if any(min(line.get_ydata()) < lo or max(line.get_ydata()) > hi
                   for line in ax.lines if line.get_transform() == ax.transData):
                raise ValueError("Data outside axis limits")
        fig.savefig(output, dpi=200, transparent=False)
        plt.close(fig)
    return dict(matplotlib=mpl.__version__, font=family, dpi=200, inches=[11.2, 7.7])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spinup", required=True, type=Path)
    parser.add_argument("--shaft", required=True, type=Path)
    parser.add_argument("--width", type=int, choices=rotor.WIDTHS, default=72)
    parser.add_argument("--font", type=Path, help="CJK font file")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data, inputs = load(args.spinup, args.shaft, args.width)
    metadata = draw(data, args.output, args.font, args.width)
    metadata.update(inputs=inputs, output=str(args.output), steps=[160, 144], width=args.width,
                    transformation="Raw time series and absolute relative error at the last cylinder step.")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
