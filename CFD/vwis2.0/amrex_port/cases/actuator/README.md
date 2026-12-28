# 用致动线、致动面和致动盘计算风轮

[程序索引](../../README.md) · [近尾流与转轴验证](../../../_Docs/verification/三种致动模型与转轴反馈.md) · [有厚度的叶片 IBM](../ibm/README.md#三叶片转子)

要用公开叶片数据比较三个模型，先跑 [NREL 5 MW 风轮](nrel5mw/README.md)。三个模型共用 17 个不等宽叶素和 8 组翼型极线，可选叶尖修正和转轴反馈。[载荷与文献对照](../../../_Docs/verification/NREL五兆瓦风轮与叶尖修正.md)分开列出叶素动量计算和三维流场结果。

要检查安装和输出，选下表中的一个短算例。三份输入都用单位密度、半径 1、来流速度 1、初始角速度 3。计算域和时间步相同。**这三个短算例的内置升阻系数、盘系数和三列附表都是演示数据。**

| 想看什么 | 输入 | 载荷如何进入流场 |
| --- | --- | --- |
| 三片叶片转动和展向载荷 | [line.in](line.in) | 致动线。每片叶片沿展向取 8 个叶素中点，共 24 点 |
| 有限弦长对力分布和流场的影响 | [surface.in](surface.in) | 致动面。沿每个叶素的弦向取 5 点，平均采样速度后算升阻力，再将力等分到弦上，共 120 点 |
| 整个扫掠盘的推力与旋流 | [disk.in](disk.in) | 致动盘。轮毂以外按面积等分为 8 环、24 个方位，共 192 点。盘上没有单片叶片的位置 |

## 在计算节点运行

按[远程构建指南](../../../_Docs/04_编译与运行.md#在远程计算节点运行)设置 `AVWIS_SOURCE`、`AVWIS_BUILD`、`AVWIS_RUN_ROOT` 和 `AMReX_DIR`。源目录指向 `amrex_port`。在三维双精度 CPU、MPI 或 CUDA 构建中打开 `AVWIS_BUILD_IBM=ON`，可关闭 `BUILD_TESTING`。无需生成三角面文件。

~~~bash
cmake --build "$AVWIS_BUILD" --parallel 4 --target avwis_actuator_flow
exe="$AVWIS_BUILD/avwis_actuator_flow"
cases="$AVWIS_SOURCE/cases/actuator"
work=$(mktemp -d "$AVWIS_RUN_ROOT/actuator.XXXXXXXX")
cd "$work" || exit 1
for model in line surface disk; do
    "$exe" "$cases/$model.in"
    tail -n 1 "$model.csv"
done
~~~

每个 CSV 有一行表头和第 0 至 12 步的记录。最后一行的 `ct` 应依次约为 0.7250、0.7243 和 0.6927。相对路径从工作目录解析。所有输出路径都要新建、互不包含、父目录已存在。重跑可换工作目录或覆盖 `actuator.output` 的参数值。MPI 构建可用 `mpiexec -n 4 "$exe" "$cases/line.in"`，多卡时每个本地进程分配一张不同的 GPU。

## 让流体驱动转轴

下例沿用上节变量。以指定角速度转过前 5 步，从第 6 步开始由气动力矩、惯量和发电机阻尼决定转速。第 60 步写检查点，再换分块续算至第 180 步。两段使用相同的截面表和翼型极线。

~~~bash
set -- "actuator.sections=$cases/sections.dat" "actuator.polar=$cases/polar.dat" \
    actuator.inertia=1 actuator.generator_damping=0.025 actuator.hold_steps=5
"$exe" "$cases/surface.in" "$@" actuator.steps=60 actuator.checkpoint=step60 \
    actuator.output=first.csv actuator.plot_interval=60 actuator.plot_dir=first
"$exe" "$cases/surface.in" "$@" actuator.steps=180 actuator.restart=step60 \
    actuator.max_grid_size=12 actuator.output=rest.csv actuator.plot_interval=60 actuator.plot_dir=rest
tail -n 1 rest.csv
~~~

`steps` 是终止步号。续算从第 61 步追加到新文件，不重复检查点行。可以改变分块、进程数、后端和输出路径。检查点保存已接受的速度、压力、各向面通量、步号、转角及角速度。重新读取时会核对网格、时间步、模型、转轴参数和表内数值。直接改表再用原文件名也会被拒绝。

盘面用常数 `disk_ct`、`disk_cq` 时，轴矩随流场变化。要让转速反过来影响盘面载荷，可用[叶素盘](nrel5mw/README.md#让转轴受力加速)或按局部尖速比查 [disk_curve.dat](disk_curve.dat)。

~~~bash
"$exe" "$cases/disk.in" "actuator.disk_curve=$cases/disk_curve.dat" \
    actuator.inertia=1 actuator.generator_damping=0.025 actuator.hold_steps=5 \
    actuator.steps=180 actuator.output=controlled.csv
~~~

## 输入参数

下表省略 `actuator.` 前缀。算例里的数值优先于程序默认值。命令行可覆盖输入文件。同一份输入只选一种模型。使用 `ibm.*` 参数或混用其他模型的专用参数会报错。

| 参数 | 取值与作用 |
| --- | --- |
| `model`、`output` | 必填。模型为 `line`、`surface` 或 `disk`，输出为新的 CSV 文件名 |
| `n_cell`、`prob_lo`、`prob_hi`、`max_grid_size` | 三个方向的单元数、域下界、域上界和每个网格块的最大边长。只支持均匀笛卡尔单层网格。x 低端给来流，高端给零压，y 两侧滑移，z 周期 |
| `inlet_velocity`、`viscosity` | 正的轴向来流速度、非负运动黏度。算例分别为 1 和 0.01 |
| `steps`、`dt`、`projection_tolerance`、`projection_max_iterations` | 最终步号、正时间步、投影散度容差和迭代上限。示例步长 0.02，容差 1e−9，迭代上限默认 1000 |
| `pressure_solver` | 默认 `cg`。选 `tensor` 须用启用了 cuBLAS 直接解的 CUDA 构建、一个进程和一个覆盖全域的网格块。`max_grid_size` 至少取三个方向单元数的最大值。续算时保持求解器不变 |
| `center`、`radius`、`hub_radius`、`radial` | 三分量轴心坐标、叶尖半径、轮毂半径和径向采样数。轮毂不加力。扫掠范围距所有边界至少两个样条尺度，致动面还要留出弦长投影 |
| `kernel_width` | 默认 0，沿各方向用当地格距。正数指定统一的物理长度，须至少等于最大格距。三次样条的支撑半宽是该长度的两倍 |
| `coupling` | 默认 `explicit`，用步初载荷推进一次。选 `predict_correct` 时，预测一次步末流场和轴状态，按两个位置分别分配力，取网格力和轴矩的首尾平均量从原状态重新推进。每步求解两次 |
| `angle`、`omega` | 初始角度和角速度，单位为弧度和弧度每单位时间。轴沿 +x，首片叶片零相位指向 +y，正向朝 +z 旋转。盘面采样点固定 |
| `inertia`、`generator_damping`、`applied_torque`、`hold_steps` | 惯量为零时定速，后三项须为零。正惯量时可指定非负线性阻尼、沿 +x 的有符号外矩和非负保持步数。保持期间不施加阻尼和外矩 |
| `scale` | 所有气动力和转轴气动力矩同时乘以此非负数。默认 1，置 0 可做无载荷对照 |
| `blades`、`pitch_deg` | 线、面和用叶素计算的盘。默认三片、桨距 10° |
| `chord`、`sections`、`polar` | 线和面共用一张极线时使用。默认弦长 0.15，`sections` 替代常弦长，不能同时指定 `chord`。`polar` 替代内置解析极线 |
| `elements`、`airfoils` | [非均匀叶素和多组翼型](nrel5mw/README.md#几何与翼型数据)成对给出。按表内的径向宽度、弦长和翼型积分。不能再用 `radial`、`chord`、`sections`、`polar` 或盘系数 |
| `tip_ratios` | 仅用于指定转速并给出叶素与翼型表的工况。按[速度比](nrel5mw/README.md#检查叶尖修正)修正升阻力计算中的速度，流体做功仍用原采样速度 |
| `tip_curve` | [多档叶尖速比表](nrel5mw/README.md#让转轴受力加速)，适用于有叶素表的定速或受力转轴。与 `tip_ratios` 互斥，不外推 |
| `subdivisions` | 每个表列叶素的径向积分点数，正整数，默认 1。弦向点数和方位数不变 |
| `advection` | 默认 `upwind`。全流体笛卡尔推进可选 `mc` 限幅重构，两种格式的检查点须各自续算 |
| `chordwise` | 面的弦向点数，至少 2，默认 5 |
| `azimuthal`、`disk_ct`、`disk_cq`、`disk_curve` | 盘的方位数、推力与转矩系数，默认 24、0.8、0.06。选用曲线时不能再给常数系数 |
| `checkpoint`、`restart` | 最终步的新检查点目录、要读取的已有检查点目录 |
| `plot_interval`、`plot_dir` | 同时指定正间隔和新目录。输出初始步、间隔步及末步的 AMReX plotfile，续算时略过起始检查点。含 `u v w p ax ay az`，后三项是该行状态算出的流体加速度源 |
| `plot_start` | 默认 0。忽略该步号以前的场输出，间隔仍按绝对步号计算。取 `steps` 时仅写末步，逐步载荷照常记录 |
| `plot_vortex` | 默认为 0。设为 1 并开启场输出后，追加 `omega_x omega_y omega_z`（s⁻¹）和 `Q`（s⁻²）。见[叶尖涡示例](nrel5mw/README.md#观察叶尖涡) |

时间步需满足来流与显式黏性的初始稳定性检查。线和面每步的叶尖行程还须不超过较小的横向网格间距，面按含半弦长的包络半径检查。转轴加速后也会检查。局部流速与载荷可能继续增长，计算前还要做步长敏感性试验。

## 替换三列表格

用空格分列，允许空行和 `#` 注释，不带文字表头。首列严格递增，其余列按首列分段线性插值。所有数值须有限。

- [sections.dat](sections.dat) 各列为物理半径、大于零的弦长和扭角（度）。半径覆盖轮毂到叶尖，桨距与扭角相加。
- [polar.dat](polar.dat) 各列为攻角（度）、升力系数和非负阻力系数。攻角至少覆盖 −180° 到 180°。所有截面共用一张极线。
- [disk_curve.dat](disk_curve.dat) 各列为有符号局部叶尖速比、非负推力系数和有符号转矩系数。局部速比用盘面平均轴速的绝对值作分母。超出表格范围取最近端点。盘面平均轴速为零时载荷为零。

## 读取结果

压力投影的 `iterations` 记录已接受步的求解次数。用 CG 时记录迭代数，用张量积直接解时为 1，初始散度已在容差内时为 0。两条路径都用校正后的面通量检查散度，超过 `projection_tolerance` 就中止。直接解不使用 CG 的迭代上限。带实体边界、非均匀系数或多块的算例请用 CG。

`step,time,angle,omega,n_points` 给出已接受的时间层、转轴状态和采样数。`thrust,force_y,force_z,torque` 是流体作用在转子上的力和轴矩。`power` 是该时刻的转矩乘角速度，`fluid_power` 是给流体的力与流场速度做内积后求和。两者之间还有相对运动和阻力耗散，不能直接当成一对相反数。

`ct,cp,tsr` 用入口速度和完整扫掠圆归一化。输入的盘系数用盘面速度和扣除轮毂的环形面积，和 CSV 的系数定义不同。`torque_used,generator_power,applied_power` 记录刚完成的这一步实际采用的气动转矩、中点阻尼功率和外矩功率。定速或保持时三项为零。最后四列给投影迭代数、最大散度、入口和出口体积流量。公式和复算命令见[验证记录](../../../_Docs/verification/三种致动模型与转轴反馈.md)。
