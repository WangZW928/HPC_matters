"""Reproduce the oscillating-cylinder figure from the archived CSV files."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


NX, NY = 48, 32
X_EDGES = np.linspace(-2, 4, NX + 1)
Y_EDGES = np.linspace(-2, 2, NY + 1)
SLICE_Z = 0.1875
SNAPSHOT = 16
DIAMETER, INLET_SPEED, PERIOD = 1.0, 1.0, 0.32
AMPLITUDE = 0.18
REGULAR, NEAR_WALL, SOLID = "#f8fafc", "#b8d9e9", "#adb3bf"
BLUE, INK = "#155a78", "#1d2937"


def read_data(raw):
    plane = np.genfromtxt(str(raw / "plane.csv"), delimiter=",", names=True)
    fields = {"x", "y", "z", "u", "v", "w", "ib_tag"}
    if plane.shape != (NY * NX,) or not fields.issubset(plane.dtype.names or ()):
        raise ValueError("plane.csv must contain the 48 × 32 center-plane records.")
    plane = plane.reshape(NY, NX)
    x = (X_EDGES[:-1] + X_EDGES[1:]) / 2
    y = (Y_EDGES[:-1] + Y_EDGES[1:]) / 2
    if not (np.allclose(plane["x"], x[None, :], rtol=0, atol=1e-12)
            and np.allclose(plane["y"], y[:, None], rtol=0, atol=1e-12)
            and np.allclose(plane["z"], SLICE_Z, rtol=0, atol=1e-12)):
        raise ValueError("plane.csv coordinates must be ordered by j, then i, at k=1.")
    if not np.isin(plane["ib_tag"], (0, 1, 3)).all():
        raise ValueError("plane.csv contains an invalid cell tag.")
    fluid = plane["ib_tag"] != 3
    if not fluid.any() or not all(np.isfinite(plane[key][fluid]).all() for key in ("u", "v", "w")):
        raise ValueError("plane.csv must contain finite fluid velocities.")

    history = np.genfromtxt(str(raw / "oscillating_cylinder.csv"), delimiter=",", names=True)
    fields = {"step", "time", "position_x", "position_y", "newly_covered", "newly_revealed"}
    if (history.shape != (65,) or not fields.issubset(history.dtype.names or ())
            or not np.array_equal(history["step"], np.arange(65))):
        raise ValueError("oscillating_cylinder.csv must contain steps 0 through 64.")
    if not np.allclose(history["time"], np.linspace(0, PERIOD, 65), rtol=0, atol=1e-12):
        raise ValueError("The history must span the 0.32 period at the reported time step.")
    if not all(np.isfinite(history[key]).all() for key in ("position_x", "position_y")):
        raise ValueError("The motion history contains a non-finite position.")
    for key in ("newly_covered", "newly_revealed"):
        counts = history[key]
        if not (np.isfinite(counts).all() and (counts >= 0).all()
                and np.array_equal(counts, np.floor(counts))):
            raise ValueError("Invalid cell transition counts in the motion history.")
    return plane, history


def cylinder_outline(snapshot):
    # Match cases/ibm/make_cylinder.py, starting at angle zero.
    angles = 2 * np.pi * np.arange(65) / 64
    return (snapshot["position_x"] / DIAMETER + 0.5 * np.cos(angles),
            snapshot["position_y"] / DIAMETER + 0.5 * np.sin(angles))


def make_figure(plane, history):
    fig = plt.figure(figsize=(10.7, 6.7), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.55), height_ratios=(1, 0.58))
    cells = fig.add_subplot(grid[0, 0])
    flow = fig.add_subplot(grid[0, 1])
    motion = fig.add_subplot(grid[1, :])
    fig.suptitle("Oscillating immersed cylinder", size=16, weight="semibold")

    x_edges, y_edges = X_EDGES / DIAMETER, Y_EDGES / DIAMETER
    snapshot = history[SNAPSHOT]
    cx, cy = snapshot["position_x"] / DIAMETER, snapshot["position_y"] / DIAMETER
    outline = cylinder_outline(snapshot)
    tags = plane["ib_tag"]

    categories = ListedColormap([REGULAR, NEAR_WALL, SOLID])
    cells.pcolormesh(x_edges, y_edges, tags, shading="flat", cmap=categories,
                     norm=BoundaryNorm([-0.5, 0.5, 2, 3.5], categories.N),
                     edgecolors="#cdd5df", linewidth=0.34)
    near = tags == 1
    cells.scatter(plane["x"][near] / DIAMETER, plane["y"][near] / DIAMETER,
                  s=11, color=BLUE, linewidths=0, zorder=3)
    cells.plot(*outline, color="black", linewidth=1.65, zorder=4)
    cells.set(xlim=(cx - 1, cx + 1), ylim=(cy - 1, cy + 1))
    cells.set_title("a  Near-wall cell tags", loc="left")
    cells.legend(handles=[
        Patch(facecolor=REGULAR, edgecolor="#a2aab5", label="Regular fluid"),
        Patch(facecolor=SOLID, edgecolor="#737b88", label="Solid cells"),
        Line2D([], [], marker="o", markersize=5, linestyle="none", color=BLUE,
               label="Near-wall fluid"),
        Line2D([], [], color="black", linewidth=1.65, label="64-sided surface"),
    ], loc="upper center", ncol=2, fontsize=8.5, framealpha=1, edgecolor="#d4dae2")

    speed = np.ma.sqrt(sum(np.ma.array(plane[key], mask=tags == 3) ** 2
                           for key in ("u", "v", "w"))) / INLET_SPEED
    cmap = plt.get_cmap("cividis", 256)
    cmap.set_bad(SOLID)
    raster = flow.pcolormesh(x_edges, y_edges, speed, shading="flat", cmap=cmap, vmin=0,
                            vmax=speed.max())
    flow.plot(*outline, color="black", linewidth=0.9)
    flow.set(xlim=(x_edges[0], x_edges[-1]), ylim=(y_edges[0], y_edges[-1]))
    flow.set_title("b  Fluid speed", loc="left")
    flow.set_title("Step {}  ·  $z/D={:g}$".format(SNAPSHOT, SLICE_Z / DIAMETER),
                   loc="right", size=9)
    fig.colorbar(raster, ax=flow, fraction=0.047, pad=0.035, label=r"$|\mathbf{u}|/U$")

    for axes in (cells, flow):
        axes.set_aspect("equal")
        axes.set(xlabel="$x/D$", ylabel="$y/D$")

    phase = history["time"] / PERIOD
    position = history["position_y"] / DIAMETER
    motion.axhline(0, color="#d0d7df", linewidth=0.8)
    motion.axvline(phase[SNAPSHOT], color="#9c5b20", linestyle="--", linewidth=0.9)
    motion.plot(phase, position, color=BLUE, linewidth=1.25, marker="o",
                markersize=2.5)
    motion.scatter(phase[SNAPSHOT], position[SNAPSHOT], color="#9c5b20", s=38,
                   edgecolors="white", linewidths=0.7, zorder=3)
    motion.annotate("Step {}".format(SNAPSHOT), (phase[SNAPSHOT], position[SNAPSHOT]),
                    xytext=(9, -14), textcoords="offset points", va="top", fontsize=9)
    covered = int(history["newly_covered"].sum())
    revealed = int(history["newly_revealed"].sum())
    motion.text(0.98, 0.92, "Cell transitions over one cycle\n{:d} covered  ·  {:d} revealed".format(
                covered, revealed), ha="right", va="top", transform=motion.transAxes, fontsize=9)
    lower = min(position.min(), -AMPLITUDE / DIAMETER)
    upper = max(position.max(), AMPLITUDE / DIAMETER)
    motion.set(xlim=(0, 1), ylim=(lower - 0.04, upper + 0.04),
               xticks=np.linspace(0, 1, 5), yticks=(-0.18, 0, 0.18),
               xlabel="Phase $t/T$", ylabel="Cylinder position $y/D$")
    motion.set_title("c  Cylinder motion", loc="left")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path, help="directory with the archived CSV files")
    parser.add_argument("--out", required=True, type=Path, help="new PNG path")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".png" or args.out.exists() or args.out.is_symlink():
        parser.error("--out must be a new PNG path")
    plane, history = read_data(args.raw)
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 12, "axes.titleweight": "semibold",
                         "axes.labelcolor": INK, "axes.edgecolor": "#677586",
                         "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.facecolor": "white", "legend.facecolor": "white",
                         "text.usetex": False, "savefig.transparent": False}):
        fig = make_figure(plane, history)
        try:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=str(args.out.parent)) as temporary:
                fig.savefig(temporary, format="png", facecolor="white", dpi=180)
                temporary.flush()
                # Publish the completed image without replacing an existing destination.
                os.link(temporary.name, str(args.out))
        finally:
            plt.close(fig)


if __name__ == "__main__":
    main()
