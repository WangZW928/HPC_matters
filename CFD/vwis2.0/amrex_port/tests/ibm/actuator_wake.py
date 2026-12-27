"""Extract wake planes and disk averages from the three actuator examples.

Input files are named <model>-<fixed|free>-<nx>.csv. The corresponding
plot directory has the same stem. See cases/actuator/README.md.
"""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

from actuator_audit import MODELS, check, close, history
from regular_translation_restart import field


LABELS = {"line": "致动线", "surface": "致动面", "disk": "致动盘"}
STYLES = {"line": ("#00618b", "-"), "surface": ("#b54512", "--"), "disk": ("#00764f", "-.")}
END = 180


def extract(root, model, mode, nx):
    ny = nx*2//3
    stem = f"{model}-{mode}-{nx}"
    rows = history(root / (stem+".csv"))
    check([r["step"] for r in rows] == list(range(END+1)), stem+" steps")
    close(rows[-1]["time"], 3.6, stem+" time")
    check(max(r["divergence"] for r in rows) <= 1.e-9, stem+" projection")
    if mode == "fixed":
        check(all(r["omega"] == 3 for r in rows), stem+" speed")
    else:
        for old, new in zip(rows, rows[1:]):
            held = new["step"] <= 5
            q = 0 if held else old["torque"]
            mid = (old["omega"]+new["omega"])/2
            close(new["torque_used"], q, "torque")
            close(new["generator_power"], 0 if held else 0.025*mid**2, "damping")
            close(0.5*(new["omega"]**2-old["omega"]**2),
                  0.02*(q*mid-new["generator_power"]), "shaft balance")

    h = 4.8/nx
    x = (np.arange(nx)+0.5)*h-1.4
    y = (np.arange(ny)+0.5)*h-1.6
    z = y.copy()
    path = root / stem / f"plt{END:05d}" / "Level_0"
    data = field(path, "Cell", grid=(nx, ny, ny), cell_components=7)
    u = data[0]
    # Two adjacent planes straddling z=0. Both grids have cell faces at x=1.
    section = u[ny//2-1:ny//2+1].mean(axis=0)
    mask = z[:, None]**2+y[None, :]**2 <= 1
    profile = u[mask].mean(axis=0)
    wake = np.interp(1., x, profile)
    check(0 < wake < 1, stem+" downstream velocity")
    r = rows[-1]
    ax, ay, az = data[4:]
    close(ax.sum()*h**3, -r["thrust"], stem+" thrust")
    close(((y[None, :, None]*az-z[:, None, None]*ay).sum())*h**3, -r["torque"], stem+" torque")
    close((data[:3]*data[4:]).sum()*h**3, r["fluid_power"], stem+" work")
    summary = (model, mode, nx, r["time"], r["omega"], r["ct"], r["cp"], wake,
               int(mask.sum()), max(r["divergence"] for r in rows))
    return summary, x, y, section, profile, rows


def plot(records, output, font):
    font_manager.fontManager.addfont(str(font))
    family = font_manager.FontProperties(fname=str(font)).get_name()
    ink = "#192d3c"
    style = {"font.family": family, "font.size": 10, "text.color": ink,
             "axes.labelcolor": ink, "axes.edgecolor": ink, "axes.unicode_minus": False,
             "xtick.color": ink, "ytick.color": ink}
    planes = np.array([records[m][3] for m in MODELS])
    with mpl.rc_context(style):
        fig = plt.figure(figsize=(12, 6.9), facecolor="white")
        grid = fig.add_gridspec(2, 3, left=0.065, right=0.985, bottom=0.105, top=0.885,
                                wspace=0.26, hspace=0.66, height_ratios=[1.22, 1])
        norm = mpl.colors.TwoSlopeNorm(vcenter=1., vmin=np.floor(10*planes.min())/10,
                                      vmax=np.ceil(10*planes.max())/10)
        for i, model in enumerate(MODELS):
            ax = fig.add_subplot(grid[0, i])
            image = ax.imshow(records[model][3], extent=(-1.4, 3.4, -1.6, 1.6), origin="lower",
                              cmap="RdBu_r", interpolation="nearest", norm=norm)
            ax.plot([0, 0], [-1, 1], "--", color=ink, lw=1.)
            ax.set(xticks=[-1, 0, 1, 2, 3], yticks=[-1, 0, 1], xlabel=r"$x/R$")
            if i == 0:
                ax.set_ylabel(r"$y/R$")
            ax.set_title(LABELS[model], loc="left", weight="bold", pad=6, fontsize=13)
        bar = fig.colorbar(image, cax=fig.add_axes([0.336, 0.445, 0.36, 0.017]), orientation="horizontal")
        bar.ax.tick_params(labelsize=9)
        fig.text(0.312, 0.453, r"轴向速度  $u/U_\infty$", ha="right", va="center")
        fig.text(0.72, 0.453, "虚线标出风轮位置", va="center", color=ink)
        for i, (title, xlabel, key) in enumerate([
                ("扫掠圆内平均轴向速度", r"$x/R$", None), ("推力系数", r"$tU_\infty/R$", "ct"),
                ("功率系数", r"$tU_\infty/R$", "cp")]):
            ax = fig.add_subplot(grid[1, i])
            for model in MODELS:
                _, x, _, _, profile, rows = records[model]
                color, line = STYLES[model]
                if key:
                    x = [r["time"] for r in rows]
                    profile = [r[key] for r in rows]
                ax.plot(x, profile, label=LABELS[model], color=color, ls=line, lw=1.8)
            ax.set_title(title, loc="left", weight="bold", fontsize=11)
            ax.set_xlabel(xlabel)
            if i == 0:
                ax.set_ylabel(r"$\langle u\rangle/U_\infty$")
                ax.axvline(0., color=ink, ls=":", lw=0.8)
                ax.legend(frameon=False, fontsize=9, loc="lower left")
            else:
                ax.set_ylim(bottom=0)
            ax.grid(axis="y", color="#d8e0e4", lw=0.7)
            ax.set_axisbelow(True)
            for edge in ("top", "right"):
                ax.spines[edge].set_visible(False)
        fig.text(0.065, 0.951, "定速风轮的近尾流", weight="bold", fontsize=16)
        fig.text(0.985, 0.951, r"$\Omega R/U_\infty=3$     $tU_\infty/R=3.6$     $z/R=0$     72 × 48 × 48",
                 ha="right", fontsize=11)
        fig.savefig(output, dpi=180)
        plt.close(fig)


def write(path, header, rows):
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse", type=Path, required=True)
    parser.add_argument("--fine", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    args = parser.parse_args()
    records = {}
    summaries = []
    for model in MODELS:
        for mode in ("fixed", "free"):
            summaries.append(extract(args.coarse, model, mode, 36)[0])
        records[model] = extract(args.fine, model, "fixed", 72)
        summaries.append(records[model][0])
    args.out.mkdir(exist_ok=False)
    write(args.out/"actuator.csv",
          ["model", "mode", "nx", "time", "omega", "ct", "cp", "mean_u_x1", "cells", "max_divergence"],
          summaries)
    write(args.out/"actuator-plane.csv", ["x", "y", *MODELS],
          ((x, y, *(records[m][3][j, i] for m in MODELS))
           for j, y in enumerate(records["line"][2]) for i, x in enumerate(records["line"][1])))
    write(args.out/"actuator-profile.csv", ["x", *MODELS],
          ((x, *(records[m][4][i] for m in MODELS)) for i, x in enumerate(records["line"][1])))
    write(args.out/"actuator-history.csv", ["model", "time", "ct", "cp"],
          ((m, r["time"], r["ct"], r["cp"]) for m in MODELS for r in records[m][5]))
    plot(records, args.out/"actuator.png", args.font)


if __name__ == "__main__":
    main()
