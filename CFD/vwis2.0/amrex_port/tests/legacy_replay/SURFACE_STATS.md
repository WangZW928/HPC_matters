# 静止三角面上的压力、剪切与雷诺应力复演

[独立统计器](../../src/ibm/AVWiSIBSurfaceStats.H)接收固定三角面、各进程负责的强制点、每个强制点对应的三个供值单元及插值权重。每条记录给定本步的三个速度和压力样本。测试用已知样本核对统计量，不需要启动完整流场求解器。

## 原版计算与输出

原版 `vwis2.0/main.C` 在启动时调用 `IBMInterpolationAdvanced(tistart)`。每个时间步结束后，`UData::Average` 累加单元速度、速度平方与交叉乘积，随后调用 `IBMWrite`。在所核查版本中，`IBMWrite` 遇到 `d_changefsi == 0` 会直接返回，静止体默认不会逐步生成 `surface%06d_%1d.dat`。下述对照检验的是插值与统计公式，不代表原版默认运行已输出这些静止体数据。

记 $I$ 为三点插值，$N$ 为当前计算前已接受的时间层数。瞬时压力取 $I(p)$。静止壁的相对速度为 $I(\mathbf u)$，瞬时剪切为该速度给出的 $u_*^2$。平均剪切先对速度历史求平均，再代入相同的壁面公式。无滑移条件下 $u_*^2=\nu |\mathbf u_t|/s_c$。壁函数路径分别核查光滑壁和粗糙壁。

雷诺应力需要各供值单元的一阶、二阶矩。原版先插值矩，再计算协方差

$$
\overline u_i=\frac{I(\sum_t u_i)}{N},\qquad
R_{ij}=\frac{I(\sum_t u_i u_j)}{N}-\overline u_i\,\overline u_j.
$$

若先插值瞬时速度再求乘积，会引入不同供值单元之间的交叉项。原版 `ContravariantReynoldsStress` 用两条局部逆变基向量 $\mathbf a,\mathbf b$ 投影，返回 $\mathbf a^\mathsf{T}R\mathbf b/(|\mathbf a||\mathbf b|)$。三列依次为 UV、VW、WU。

原插值函数直接使用 $N=ti-1$。复演选择 $ti=3$，预先提供两个历史时间层。统计器按实际接受次数计数。`trial()` 计算本步值，只有 `accept_trial()` 会增加历史。拒绝或失败后重试仍使用上一次接受的历史。没有历史时 `history_steps=0`，平均剪切与雷诺应力以零占位。

## 面元归并与适用范围

- `SurfaceFrame.faces` 先全局累加每个三角形的样本值与样本数，再按全局样本数求均值。剪切为零的点仍提供压力。每个三角形另存几何面积与样本数，零样本处的零值表示缺测。
- `SurfaceFrame.native_writer` 仅在显式要求复演时计算。原版 `WriteOutput1` 筛去进程内平均剪切绝对值不超过 $10^{-10}$ 的面元，再对留下的进程均值求和。原版也归并了计数，但写文件前没有除以该计数。同一个三角形被多个进程分担时，这个结果可能随网格划分改变。
- 原输出按 Tecplot FEBLOCK 顺序写出节点坐标和速度，随后是面元压力、瞬时和平均剪切、UV、VW、WU、三分量相对速度及从 1 开始的三角形连接关系。原版复演只核对数值。独立输出接口在原有 15 列后附加面积、样本数和历史步数。统计器目前未接入应用、运动体或联合重启。

## 在计算节点复演

使用与当前程序配套的原版源码目录。下例的 `SOURCE_ROOT` 下应同时存在 `amrex_port/` 和 `vwis2.0/`，`BUILD` 指向已开启测试的构建目录。`WORK` 应为尚不存在的目录。MPI 构建可加 `--ranks 4`。

~~~bash
cmake --build "$BUILD" --target avwis_ibm_surface_stats --parallel 4
python3 -B "$SOURCE_ROOT/amrex_port/tests/legacy_replay/surface_stats_replay.py" \
    --source "$SOURCE_ROOT" --work "$WORK" --exe "$BUILD/avwis_ibm_surface_stats"
~~~

[脚本](surface_stats_replay.py)从 `WallFunctions.C` 与 `ImmersedBoundary.C` 提取无滑移、壁函数、逆变应力、速度与压力插值、历史量计算代码段。测试驱动为这些片段提供固定单元和人工构造的历史量。12 组样本各核对 9 列，绝对误差限为 $2\times10^{-12}$。`audit.json` 记录代码段位置、文件摘要和每一列的最大绝对误差。`samples.csv` 保留逐样本对照。分块不变性、零剪切处的压力和回滚由 [SurfaceStatsTest.cpp](../ibm/SurfaceStatsTest.cpp) 单独检查。

## 已接受步的面元输出

所有进程在同一物理步调用 `SurfaceStatistics::write_accepted(path, step, time, format)`，仅 I/O 进程写文件。调用前须完成 `accept_trial()`，且没有待定的试步。一次接受只允许写一次，可以选择 `SurfaceFormat::csv` 或 `SurfaceFormat::tecplot`。输出的是全局均值，原版逐进程均值之和仅供数值对照。若有后续试步被拒绝，待写数据仍来自最近一次接受的状态。

CSV 每个三角形占一行，面编号和顶点编号从 1 开始，x、y、z 为面心坐标。Tecplot 文件按 FEBLOCK 写入，前六列为节点坐标与静止壁面速度，后十二列为面元数据。两种格式均保留无样本三角形，读取压力时先检查 `count`。值为零表示该面没有强制点，剪切应力为零且 `count>0` 的面仍有有效压力。

目标目录应已存在并允许创建硬链接。I/O 进程先写入同一目录的暂存文件，关闭后再把完整文件链接到目标路径，已有文件不会被覆盖。写入失败后可更换路径重试。后续输出要求物理步号和时间严格递增。

[输出审计](../ibm/surface_output_audit.py)在临时目录中交叉核对三步的两种输出，检查标量、历史量、几何面积、连接关系、重复写入和失败恢复。

~~~bash
cmake --build "$BUILD" --target avwis_ibm_surface_output --parallel 4
python3 -B "$SOURCE_ROOT/amrex_port/tests/ibm/surface_output_audit.py" \
    --exe "$BUILD/avwis_ibm_surface_output" --work-root "$BUILD"
~~~
