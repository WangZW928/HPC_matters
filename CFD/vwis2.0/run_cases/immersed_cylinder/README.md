# 静止与横向振荡的浸入圆柱

[算例数据](../README.md) · [输入和运行](../../amrex_port/cases/ibm/README.md) · [方法和跨后端验证](../../_Docs/09_浸入边界法.md) · [如何理解载荷](../../_Docs/07_算例与计算结果.md#静止与振荡圆柱)

![第 16 步圆柱附近的流体与固体分类、全截面的无量纲流体速率，以及一个周期内的圆柱中心位置。](figures/cycle.png)

圆柱在第 16 步到达最高点，中心位于 $y/D=0.18$。图 a 放大柱面附近，黑线表示正 64 边形的轮廓，灰色表示中心落入固体的单元，蓝点为近壁流体中心。图 b 使用同一时刻、同一高度的完整流体截面。每个色块对应一个网格单元，颜色表示三分量速度模长除以来流速度，灰色固体未参与色标。图 c 以点标出全部 65 个时刻的规定运动。标注的覆盖和露出次数统计整个三维域，同一单元可能多次变化。

## 保留的数据

| 文件 | 取样范围 | 可以复查什么 |
| --- | --- | --- |
| [static_cylinder.csv](raw/static_cylinder.csv) | 初始化及 12 步 | 固体分类、静止升力对称性和启动压力 |
| [oscillating_cylinder.csv](raw/oscillating_cylinder.csv) | 初始化及 64 步，$T=0.32$ | 位置、壁速、分类变化、投影、压力和黏性载荷及力矩 |
| [plane.csv](raw/plane.csv) | 第 16 步，$t=0.08$，`k=1`，$z/D=0.1875$ | 48 × 32 个中心的坐标、`u,v,w,p,ib_tag,div`，先按 y 再按 x 排列 |
| [figure_manifest.json](raw/figure_manifest.json) | 出图环境与 SHA-256 | 图片、两个脚本和三份数据的来源及摘要 |

数据来自锁定的 AMReX 26.04，三维双精度 CPU 单进程。振荡工况开启和关闭绘图得到的逐步 CSV 逐字节相同。截面中 50 个固体单元、36 个近壁流体单元和 1,450 个普通流体单元与独立多边形判定一致。原始表保留启动脉冲，适用于功能复查。一个周期不足以计算稳定的统计升阻力。

## 从已有数据重新作图

在远程计算节点使用 Python 3、NumPy 与 Matplotlib。先按[构建指南](../../_Docs/04_编译与运行.md#在远程计算节点运行)准备目录变量。`--out` 指向新的 PNG 文件。

~~~bash
example="$AVWIS_SOURCE/../run_cases/immersed_cylinder"
work=$(mktemp -d "$AVWIS_RUN_ROOT/ibm-figure.XXXXXXXX")
python3 -B "$example/plot.py" --raw "$example/raw" --out "$work/cycle.png"
~~~

[绘图脚本](plot.py)按原网格着色，不对流场做平滑、插值或时间平均。截面与步号固定用于这组输入，改变网格或运动时需同步更新检查条件。

## 从 Plotfile 重新取样

按[圆柱命令](../../amrex_port/cases/ibm/README.md#在计算节点运行圆柱)生成 `out` 目录中的振荡轨迹及 `cycle/plt00016`。在启用 IBM 的 CPU 构建中，[截面工具](../../amrex_port/applications/ibm/extract_plane.cpp)随求解器一起编译和安装。请使用单进程运行。工具从 Plotfile 读取网格尺寸，默认取 `k=1` 并写入 `plane.csv`。要取其他层，可在路径后加上层号和输出名，例如 `avwis_extract_plane cycle/plt00016 2 plane2.csv`。输出文件须不存在。

~~~bash
example="$AVWIS_SOURCE/../run_cases/immersed_cylinder"
work=$(mktemp -d "$AVWIS_RUN_ROOT/ibm-slice.XXXXXXXX")
cd "$work"
"$AVWIS_BUILD/avwis_extract_plane" "$out/cycle/plt00016"
cp "$out/oscillating_cylinder.csv" .
python3 -B "$example/plot.py" --raw "$work" --out "$work/cycle.png"
~~~

## 启动冲击与单元切换

![前 24 步及第六周期横向压力载荷和投影前最大散度的相邻步绝对差。启动峰值发生在单元切换之前，第六周期的多个峰值与切换相邻。](figures/transitions.png)

本图使用每周期 256 步的六周期轨迹，与上方每周期 64 步的功能算例分开。横轴为相邻差的末步编号，左右两列分别放大启动时段和最后一个完整周期。每行共用以 10 为底的对数纵轴。两端至少有一步发生单元覆盖或露出时用橙色三角形标记，其余用蓝色圆点。左图保留了第零步到第一步的变化。右图中，横向压力和投影前最大散度的跳变常出现在同一组切换附近。[五周期统计与振幅对照](../../_Docs/verification/浸入边界载荷加密.md#固液单元切换与横向压力载荷)给出统计区间及限制。

[逐步数据](raw/transitions.csv)保留原始结果中作图所需的六列，含初始化和全部 1,536 步。[出图记录](raw/transitions_manifest.json)列出来源、取样范围和文件摘要。在本目录执行以下命令，输出路径需尚未使用。

~~~bash
python3 -B plot_transitions.py raw/transitions.csv /tmp/avwis-transitions.png
~~~
