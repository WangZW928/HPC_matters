"""Compare NREL rotor turns with the design-point BEM and ALM literature."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

from actuator_audit import check, close, history, MODELS
from actuator_bem import PUBLISHED, NREL_CASE, audit
from regular_translation_restart import field


# Selvatici and Stevens (2025), Table 2. Only compare these with a line at D/h = 32.
LINE_32 = {0: (0.5767, 0.8337), 1: (0.5443, 0.8181)}
STYLES = {"line": ("致动线", "#00669c", "o", "-"),
          "surface": ("致动面", "#bf4a00", "s", "--"),
          "disk": ("致动盘", "#087b61", "^", "-.")}
PARAMETERS = ("cells_per_diameter", "tip", "width_m", "wide", "steps_per_turn", "coupling")


def save(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect(directories, out, count=5):
    groups = {}
    for directory in directories:
        with (directory/"turns.csv").open() as stream:
            for row in csv.DictReader(stream):
                for key in row.keys()-{"model", "coupling"}:
                    row[key] = float(row[key]) if key in ("ct", "cp", "width_m", "max_divergence") else int(row[key])
                case = tuple(row[k] for k in PARAMETERS)
                runs = groups.setdefault(case, {})
                model = row["model"]
                path, turns = runs.setdefault(model, (directory, []))
                check(path == directory and row["turn"] == len(turns)+1, f"duplicate or missing turn in {directory}")
                turns.append(row)

    all_turns, last, candidates = [], [], {}
    for case in sorted(groups):
        n, tip, width, wide, per_turn, coupling = case
        runs = groups[case]
        check(set(runs) == set(MODELS), f"missing model for {case}")
        for model in MODELS:
            path, turns = runs[model]
            raw = history(path/(model+".csv"))
            check(len(turns) == count and len(raw) == count*per_turn+1, f"incomplete run {path}")
            check(raw[0]["n_points"] == {"line": 51, "surface": 255, "disk": 1088}[model],
                  f"unexpected quadrature in {path}")
            for turn, row in enumerate(turns):
                start = turn*per_turn
                segment = raw[start:start+per_turn+1]
                close(segment[-1]["angle"], (turn+1)*math.tau, "angle")
                close(max(r["divergence"] for r in segment), row["max_divergence"], "projection")
                check(row["max_divergence"] <= 1.e-9, f"projection tolerance in {path}")
                for k in ("cp", "ct"):
                    values = [r[k] for r in segment]
                    avg = (math.fsum(values[1:-1]) + (values[0]+values[-1])/2) / per_turn
                    close(avg, row[k], "turn mean")
            all_turns.extend(turns)
            final = turns[-1].copy()
            for i, k in enumerate(("cp", "ct")):
                value = final[k]
                final[k+"_change"] = value-turns[-2][k]
                final[k+"_vs_matching_bem_pct"] = 100*(value/PUBLISHED[tip][i]-1)
                final[k+"_vs_tip_bem_pct"] = 100*(value/PUBLISHED[1][i]-1)
                final[k+"_vs_line32_pct"] = (100*(value/LINE_32[tip][i]-1)
                                             if model == "line" and n == 32 else "")
            last.append(final)
        if tip and not wide and coupling == "predict_correct" and math.isclose(width, 126/n):
            candidates.setdefault(n, {})[per_turn] = runs
    # Never change time step along a mesh-refinement curve.
    check(candidates, "no corrected, compact runs with width h")
    common = set.intersection(*(set(v) for v in candidates.values()))
    check(common, "supply a common steps-per-turn value across all grids")
    steps = max(common)
    save(out/("turns.csv" if count == 5 else "extended.csv"), all_turns)
    save(out/("fifth.csv" if count == 5 else "tenth.csv"), last)
    return {n: v[steps] for n, v in candidates.items()}


def loads(sweep, out, extended):
    grids = sorted(sweep)
    finest = grids[-1]
    trace = sweep[finest]
    if extended:
        check(set(extended) == {finest}, "extended runs must match the finest grid")
        trace = extended[finest]
        for model in MODELS:
            for a, b in zip(sweep[finest][model][1], trace[model][1]):
                check(all(a[k] == b[k] for k in PARAMETERS), "extended controls differ")
                for k in ("ct", "cp"):
                    close(a[k], b[k], "repeated turn "+k, 1.e-7)
    times = range(1, len(trace["line"][1])+1)
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.6))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.15, top=0.79, hspace=0.31, wspace=0.23)
    fig.text(0.055, 0.94, "NREL 5 MW 风轮   |   叶尖修正后的载荷", size=16, weight="bold")
    for i, k in enumerate(("cp", "ct")):
        left, right = axes[i]
        for model, (label, color, marker, style) in STYLES.items():
            # In uniform inflow the curves nearly coincide. Keep the smaller
            # blue marker visible through the two larger hollow markers.
            fmt = dict(color=color, marker=marker, ls=style, lw=1.6, ms={"line": 4, "surface": 7, "disk": 10}[model],
                       mfc=color if model == "line" else "none", mew=1.2, label=label)
            left.plot(times, [row[k] for row in trace[model][1]], **fmt)
            right.plot(grids, [sweep[n][model][1][-1][k] for n in grids], **fmt)
        for axis in (left, right):
            axis.axhline(PUBLISHED[1][i], color="#4b5060", lw=1.4, ls=":", label="文献 BEM")
            axis.grid(axis="y", lw=0.55, color="#d8e0e5")
            axis.margins(y=0.15, x=0.1)
        if 32 in grids:
            right.plot(32, LINE_32[1][i], marker="D", color="#62288c", ms=7,
                       mfc="white", ls="none", mew=1.5, label="文献致动线")
        left.set_xticks(times)
        right.set_xticks(grids)
        left.set_ylabel(("功率系数  $C_P$", "推力系数  $C_T$")[i])
        right.set_ylabel(("$C_P$", "$C_T$")[i])
    axes[0, 0].set_title(f"每圈平均值   ·   直径方向 {finest} 格", loc="left", pad=9)
    steps = trace["line"][1][0]["steps_per_turn"]
    axes[0, 1].set_title(f"第五圈平均值   ·   每圈 {steps} 步，核宽等于格距", loc="left", pad=9)
    axes[1, 0].set_xlabel("圈数")
    axes[1, 1].set_xlabel("每个直径的网格数  $D/h$")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), loc="upper left", bbox_to_anchor=(0.045, 0.927),
               frameon=False, handlelength=2.5)
    fig.text(0.055, 0.025, "来流 8 m/s，转速 9.1552 rpm。文献值取自 Selvatici 与 Stevens（2025）第 2 节及表 2。", size=9)
    fig.savefig(out/"coefficients.png", dpi=190)
    plt.close(fig)


def wakes(n, runs, out):
    # Linear interpolation between the two cells straddling x/D = 1 and z = 0.
    y = (np.arange(3*n)+0.5)/n-1.5
    radius = np.hypot(y[:, None], y[None, :])
    mask = radius <= 0.5
    rows, slices, profiles = [], [], []
    for model in MODELS:
        path, turns = runs[model]
        step = 5*turns[-1]["steps_per_turn"]
        level = path/(model+"-fields")/f"plt{step:05d}"/"Level_0"
        velocity = field(level, "Cell", grid=(4*n, 3*n, 3*n), cell_components=7)[:3]/8
        j = 5*n//2
        plane, v, w = 0.5*(velocity[:, :, :, j-1]+velocity[:, :, :, j])
        tangent = (y[None, :]*w-y[:, None]*v)/radius
        for r in range(n):
            annulus = (r/n <= radius) & (radius < (r+1)/n)
            profiles.append(dict(model=model, x_over_d=1, r_min_over_d=r/n, r_max_over_d=(r+1)/n,
                                 area_samples=int(annulus.sum()), u_over_inlet=plane[annulus].mean(),
                                 tangential_over_inlet=tangent[annulus].mean()))
        rows.append(dict(model=model, cells_per_diameter=n, step=step, x_over_d=1,
                         area_samples=int(mask.sum()), mean_u_over_inlet=plane[mask].mean(),
                         mean_tangential_over_inlet=tangent[mask].mean()))
        k = 3*n//2
        slices.append(0.5*(velocity[0, k-1]+velocity[0, k]))
    save(out/"wake.csv", rows)
    save(out/"wake-profile.csv", profiles)
    low, high = np.min(slices), np.max(slices)
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(12, 4.6))
    fig.subplots_adjust(left=0.065, right=0.978, bottom=0.30, top=0.83, wspace=0.12)
    for ax, model, data in zip(axes, MODELS, slices):
        img = ax.imshow(data, extent=(-1.5, 2.5, -1.5, 1.5), origin="lower", interpolation="nearest",
                        cmap="viridis", vmin=low, vmax=high)
        ax.plot([0, 0], [-0.5, 0.5], color="white", lw=1.0, ls="--")
        ax.set_title(STYLES[model][0])
        ax.set_xlabel("$x/D$")
    axes[0].set_ylabel("$y/D$")
    cax = fig.add_axes([0.29, 0.13, 0.42, 0.036])
    fig.colorbar(img, cax=cax, orientation="horizontal")
    fig.text(0.266, 0.14, "$u/U_\\infty$", ha="right")
    fig.text(0.052, 0.92, f"第五圈结束时的轴向速度   |   轴心剖面，直径方向 {n} 格", size=15, weight="bold")
    fig.text(0.052, 0.018, "白色虚线标记转盘位置。来流从左向右，三个剖面使用同一色标，保留原网格分辨率。", size=9)
    fig.savefig(out/"wake.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="directories with turns.csv and histories")
    p.add_argument("--extended", type=Path, nargs="+", help="ten-turn repeat at the finest mesh")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--font", type=Path, required=True, help="CJK font file")
    p.add_argument("--wake-grid", type=int, help="even D/h with final plotfiles for all three models")
    args = p.parse_args()
    args.out.mkdir(parents=True)
    audit(NREL_CASE, args.out/"bem")
    sweep = collect(args.runs, args.out)
    extended = collect(args.extended, args.out, 10) if args.extended else None
    font_manager.fontManager.addfont(str(args.font))
    font = font_manager.FontProperties(fname=str(args.font)).get_name()
    with mpl.rc_context({"font.family": font, "font.size": 10.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#788391", "axes.unicode_minus": False,
                         "text.color": "#172639", "axes.labelcolor": "#172639", "figure.facecolor": "white"}):
        loads(sweep, args.out, extended)
        if args.wake_grid:
            check(args.wake_grid % 2 == 0 and args.wake_grid in sweep, "expected even D/h in the sweep")
            wakes(args.wake_grid, sweep[args.wake_grid], args.out)


if __name__ == "__main__":
    main()
