# 顶盖驱动方腔 · Re = 100

[算例目录](../README.md) · [计算结果](../../_Docs/07_算例与计算结果.md#顶盖驱动方腔) · [数值摘要](raw/summary.json) · [作图记录](raw/figure_manifest.json)

上壁以单位速度向右运动，腔内流体从静止起步。到无量纲时间 $tU_{\rm lid}/L=10$，顶盖下方形成向右的高速带，回流经过腔体中心向左运动。图中为历史 CPU 单进程计算的终态。

![顶盖向右运动，在方腔内形成顺时针主涡和下角的小回流。颜色为单元中心速度大小，白线为流线。](figures/velocity_streamlines.png)

*颜色直接取自 32 × 32 个单元，积分流线时才对速度插值。* [原始场](raw/final_field.csv) · [矢量图](figures/velocity_streamlines.svg)

## 设置与离散

单位立方体划分为 32 × 32 × 1 个单元，仅 z 周期，因此流动等效为二维。上壁速度为 $(1,0,0)$，左右壁和底壁静止，无滑移。运动黏度为 0.01。用显式 Euler 预测和 MAC 压力投影推进 2,000 步，步长为 0.005。

1. 移动壁外的虚单元速度取 $2\boldsymbol u_{\rm wall}-\boldsymbol u_{\rm in}$。切向面通量按相同关系乘以面积，壁面法向通量严格为零。
2. 对流项使用中心插值速度和积分面通量，黏性项使用各向三点差分。预测后更新面通量。
3. 压力修正取齐次 Neumann 边界并去除均值。投影后检查散度、壁面通量和顶盖速度。

## 从流线到数值检查

![竖直中线上的水平速度与水平中线上的竖直速度。标记为相邻两列或两行单元中心值的线性插值。](figures/centerlines.png)

*两条中心线均位于单元中心之间，取相邻两列或两行的线性插值。下表中代表单元的速度直接取自包含中心点的单元。* [中心线 CSV](raw/centerlines.csv) · [矢量图](figures/centerlines.svg)

| 检查项 | 记录值 |
| --- | ---: |
| 全程最大的投影后绝对散度 | $4.6853\times10^{-12}$ |
| 全程最大净质量通量绝对值、顶盖速度重建误差 | 均为 0 |
| 末步代表单元的 $(u,v)$ | $(−0.10397,\,0.02219)$ |
| 末步动能 | 0.0183211 |
| 末步对流 CFL、显式扩散数 | 0.189135、0.2049 |

![投影后的散度约为十的负十二次方，动能和中心附近速度在时间约为 4 后变化减缓。](figures/time_history.png)

*对数轴上的零质量通量仅为显示而取 $10^{-30}$，原始值仍为零。* [逐步记录](raw/history.csv) · [矢量图](figures/time_history.svg)

动能趋平说明该时间段的变化减缓。本例未检验稳态残差，也未做网格或时间加密以及 Ghia 数据对照。旧版累积修正场 `P` 约在 −1748 到 2416 之间，压力尺度尚未核实，保留在 CSV 中，不用于物理压强判断。

**薄层分盒会影响投影。** 在这组 AMReX 26.04 历史试验中，`max_grid_size=16` 时首步投影后散度约为 6.55，改为 8 后约为 $1.20\times10^{-12}$。归档结果固定用 16 个盒，每盒至多 8 × 8 × 1 个单元，散度保护阈值为 $10^{-8}$。不能据此推断任意分盒、MPI 或 CUDA 都能复现此结果。

## 在远程计算节点复核

按[构建说明](../../_Docs/04_编译与运行.md)准备启用测试的 CPU 版本。[当前自动检查](../../amrex_port/tests/lid_driven_cavity.cmake)使用 [8 × 8 × 1、8 步输入](../../amrex_port/inputs/p10_lid_cavity_sanity.in)，检查文件结构与基本诊断。

~~~bash
ctest --test-dir "${AVWIS_BUILD:?}" -R '^avwis_lid_driven_cavity_sanity$' \
  --no-tests=error --output-on-failure
~~~

要按归档物理参数重新计算，可用当前 `avwis` 的 `case_lid_cavity`，在新目录中运行。对照上表时先检查首步散度及输出格式。该命令采用现行接口，图和表来自旧版输出。

~~~bash
set -eu
out=$(mktemp -d "${AVWIS_RUN_ROOT:?}/lid.XXXXXXXX")
mkdir "$out/raw"
(
  cd "$out"
  "${AVWIS_BUILD:?}/avwis" "${AVWIS_SOURCE:?}/inputs/p10_lid_cavity_sanity.in" \
    "avwis.n_cell=32 32 1" avwis.max_grid_size=8 avwis.run_steps=2000 \
    avwis.metadata_file=raw/summary.json avwis.field_file=raw/final_field.csv \
    avwis.centerline_file=raw/centerlines.csv avwis.history_file=raw/history.csv
)
cp "$AVWIS_SOURCE/../run_cases/lid_driven_cavity/plot_results.py" "$out/"
MPLBACKEND=Agg MPLCONFIGDIR="$out/mpl" python3 -B "$out/plot_results.py"
~~~

[绘图脚本](plot_results.py)需要 Matplotlib 和 NumPy。历史环境为 AMReX 26.04、GNU C++ 13.3.0、CMake 3.28.3、Matplotlib 3.11.1、NumPy 2.5.1。[旧输入](inputs.in)和[旧脚本](run.sh)对应早期 `vwis.*` 接口。旧脚本会清理同目录已有输出，请仅作追溯。完整环境和旧命令见[原版运行记录](https://github.com/WangZW928/HPC_matters/blob/a3a1d388cf14a8609ec9518f509ebc3672d4b995/CFD/vwis2.0/run_cases/lid_driven_cavity/README.md)。
