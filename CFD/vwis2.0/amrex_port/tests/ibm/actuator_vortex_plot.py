"""Make comparable cylindrical maps and orthogonal views of measured actuator fields."""

import math

import numpy as np

from actuator_audit import check


def plot_maps(out, panels, maps, rows):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    titles = {"line": "致动线", "surface": "致动面", "disk": "叶素盘"}
    columns = min(2, len(panels))
    height = math.ceil(len(panels)/columns)
    fig, axes = plt.subplots(height, columns, figsize=(11.2, 2.3*height+1.85), squeeze=False)
    fig.subplots_adjust(left=.085, right=.875, bottom=.98/(2.3*height+1.85),
                        top=1-1.07/(2.3*height+1.85), wspace=.19, hspace=.43)
    vmax = max(maps[k]["peak"].max() for k in panels)
    check(vmax > 0., "no positive Q in these panels")
    norm = mpl.colors.PowerNorm(gamma=.5, vmin=0., vmax=vmax)
    for i, ax in enumerate(axes.flat):
        if i >= len(panels):
            ax.axis("off")
            continue
        key = panels[i]
        row = rows[key]
        state = maps[key]
        x = state["x"]
        h = .5*(x[1]-x[0])
        image = ax.imshow(state["peak"].T, extent=(x[0]-h, x[-1]+h, -180.5, 179.5),
                          origin="lower", norm=norm, cmap="magma", interpolation="nearest", aspect="auto")
        scheme = "MC" if row["advection"] == "mc" else "一阶迎风"
        label = f"{key}    {titles[row['model']]}   ·   {row['cells_per_diameter']} 格   ·   {scheme}"
        ax.set_title(label, loc="left", fontsize=11, pad=5)
        ax.set_xticks(np.arange(0, .751, .125))
        ax.set_yticks([-180, -90, 0, 90, 180])
        ax.set_xlim(0., .75)
        if i % columns == 0:
            ax.set_ylabel("方位角 (°)")
        if i >= len(panels)-columns:
            ax.set_xlabel("下游距离  x/D")
    bar = fig.colorbar(image, cax=fig.add_axes([.913, .21, .014, .52]))
    bar.set_ticks(np.linspace(0, math.sqrt(vmax), 6)**2)
    bar.ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.3g"))
    bar.ax.set_title(r"$Q_+ D^2/U_\infty^2$", fontsize=11, pad=10)
    fig.text(.085, .95, "叶尖环带沿圆周展开", fontsize=17, weight="bold", va="center")
    fig.text(.89, .95, "NREL 5 MW     /     8 m/s     /     9.1552 rpm", ha="right", va="center", fontsize=10)
    fig.text(.085, .028, "每个方位取 0.85 ≤ r/R ≤ 1.15 内正 Q 的最大值。各图共用平方根色标，轴向保留原网格采样。", fontsize=10)
    fig.savefig(out / "annulus.png", dpi=180)
    plt.close(fig)


def plot_sections(out, label, coords, cells, level, time_scale):
    """An isosurface of the full Q field and two independent views through z=0."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from skimage.measure import marching_cubes

    x, y, z = coords
    h = x[1]-x[0]
    ix = np.flatnonzero((x >= 0) & (x < .75))
    iy = np.flatnonzero(np.abs(y) < .7)
    iz = np.flatnonzero(np.abs(z) < .7)
    q = cells[10][np.ix_(iz, iy, ix)]*time_scale**2
    check(q.min() < level < q.max(), "Q isosurface outside available data")
    vertices, faces, _, _ = marching_cubes(q, level=level, spacing=(h, h, h), allow_degenerate=False)
    xyz = vertices[:, ::-1]+[x[ix[0]], y[iy[0]], z[iz[0]]]
    triangles = xyz[faces]
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1.e-20)
    light = np.abs(normals @ np.array([-.36, -.48, .80]))[:, None]
    colors = np.array([.045, .21, .33])+light*np.array([.20, .50, .48])
    fig = plt.figure(figsize=(11.8, 5.6))
    ax = fig.add_axes([.015, .132, .48, .78], projection="3d", proj_type="ortho")
    ax.add_collection3d(Poly3DCollection(triangles, facecolors=colors, edgecolors="none",
                                       antialiased=False, linewidths=0.))
    ax.set(xlim=(0., .75), ylim=(-.7, .7), zlim=(-.7, .7), xlabel="x/D", ylabel="y/D", zlabel="z/D")
    ax.set_xticks([0, .25, .5, .75])
    ax.set_yticks([-.5, 0, .5])
    ax.set_zticks([-.5, 0, .5])
    ax.set_box_aspect((.75, 1.4, 1.4))
    ax.view_init(elev=20, azim=-61)
    ax.tick_params(pad=0, labelsize=9)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("#edf3f6")
    # Linear interpolation between the two cell centres bracketing z=0.
    upper = np.searchsorted(z, 0.)
    weight = -z[upper-1]/(z[upper]-z[upper-1])
    iy = np.flatnonzero((y >= .31) & (y <= .69))
    for index, (component, factor, title, units) in enumerate((
            (10, time_scale**2, "速度梯度的 Q 判据", r"$QD^2/U_\infty^2$"),
            (9, time_scale, "切向涡量", r"$\omega_\theta D/U_\infty$"))):
        section = ((1-weight)*cells[component, upper-1]+weight*cells[component, upper])[np.ix_(iy, ix)]*factor
        ax = fig.add_axes([.535, .56-.405*index, .37, .285])
        limit = np.max(np.abs(section))
        image = ax.imshow(section, origin="lower", interpolation="nearest", cmap="RdBu_r",
                          vmin=-limit, vmax=limit, aspect="auto",
                          extent=(x[ix[0]]-h/2, x[ix[-1]]+h/2, y[iy[0]]-h/2, y[iy[-1]]+h/2))
        ax.set_title(title+"     "+units, loc="left", fontsize=11, pad=6)
        ax.set_ylabel("y/D")
        ax.set_xticks([0., .125, .25, .375, .5, .625, .75])
        if component == 10 and section.min() < level < section.max():
            ax.contour(x[ix], y[iy], section, levels=[level], colors=["#163753"], linewidths=.8)
        if index:
            ax.set_xlabel("下游距离  x/D")
        fig.colorbar(image, cax=fig.add_axes([.92, .56-.405*index, .012, .285]))
    fig.text(.05, .93, f"{label}    近尾流的三维涡结构", fontsize=16, weight="bold")
    fig.text(.535, .93, "穿过转轴的截面     z/D = 0，y > 0", fontsize=12)
    fig.text(.05, .035, r"左图等值面和右上图等值线取 $QD^2/U_\infty^2$ = "+f"{level:g}，曲面明暗表示光照。右侧截面的红、蓝分别表示正、负值。", fontsize=10)
    fig.savefig(out / "vortices.png", dpi=180)
    plt.close(fig)
