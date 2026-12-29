# 浸入圆柱与三叶片转子

[程序索引](../../README.md) · [算法与验证记录](../../../_Docs/09_浸入边界法.md) · [结果解读](../../../_Docs/07_算例与计算结果.md#静止与振荡圆柱)

[三叶片转子](#三叶片转子)可按给定转速旋转，也可由流体转矩驱动。圆柱算例用同一份闭合三角面分别运行[静止圆柱](static_cylinder.in)和[横向振荡圆柱](oscillating_cylinder.in)。前者检查对称性与边界通量。后者在一个周期内让固体反复覆盖和露出网格单元，检查动边界、压力投影和力矩的配合。

## 在计算节点运行圆柱

先按[远程构建指南](../../../_Docs/04_编译与运行.md#在远程计算节点运行)设置 `AVWIS_SOURCE`、`AVWIS_BUILD`、`AVWIS_RUN_ROOT` 和 `AMReX_DIR`，完成 CMake 配置。选择三维、双精度 CPU、MPI 或 CUDA 构建。`AVWIS_BUILD_IBM=ON` 是默认选项。单独构建应用无需 EB 或 `BUILD_TESTING`。

~~~bash
cmake --build "$AVWIS_BUILD" --parallel 4 --target avwis_ibm_flow
case_dir="$AVWIS_SOURCE/cases/ibm"
exe="$AVWIS_BUILD/avwis_ibm_flow"
out=$(mktemp -d "$AVWIS_RUN_ROOT/ibm-cylinder.XXXXXXXX")
cd "$out" || exit 1
"$exe" --help
python3 -B "$case_dir/make_cylinder.py" cylinder.ucd
"$exe" "$case_dir/static_cylinder.in"
"$exe" "$case_dir/oscillating_cylinder.in" ibm.plot_interval=16 ibm.plot_dir=cycle
tail -n 1 static_cylinder.csv
tail -n 1 oscillating_cylinder.csv
~~~

相对路径以运行目录为准。程序在计算前检查所有物体的输出路径。CSV、绘图、面元统计和检查点须使用新路径，父目录要已存在。即使通过符号链接指定，也不能让这些路径相同、互相包含或与输入表面和重启目录重叠。重跑时换新目录即可。

MPI 构建可在分配的资源内给命令加 `mpirun -n 3`。CUDA 多进程要求每个本地进程绑定一张不同的可见卡。先核实调度器的设备映射，再选择进程数。

## 固定正交拉伸网格上的静止长方体

[长方体输入](stretched_box.in)在 `16 × 16 × 8` 个单元上推进两步，用来检查拉伸网格上的单元标记、投影和表面载荷。算例采用[闭合三角面](stretched_box.ucd)，长方体沿 x、y、z 的边长分别为 0.96、1.44 和 0.96。CSV 中的润湿面积应为 7.3728，阻力系数的参考面积取迎风面积 1.3824。

在分配的计算节点沿用上节的 `case_dir` 和 `exe`，可用同一份输入比较三种网格。

~~~bash
work=$(mktemp -d "$AVWIS_RUN_ROOT/ibm-stretch.XXXXXXXX")
cd "$work" || exit 1
for stretch in 0.35 0 -0.35; do
    "$exe" "$case_dir/stretched_box.in" "ibm.surface=$case_dir/stretched_box.ucd" \
        "ibm.y_stretch=$stretch" "ibm.output=box-$stretch.csv"
done
~~~

`ibm.y_stretch` 的值 $s$ 须满足 $-1<s<1$。省略该参数或取零时，程序沿用均匀网格。非零时，x、z 方向等距，y 方向的节点坐标按下式给定。

$$
y_j=y_{\min}+L_y\left(t_j+\frac{s}{2\pi}\sin(2\pi t_j)\right),\qquad t_j=\frac{j}{N_y}.
$$

$s>0$ 时网格在域中心加密，$s<0$ 时在两端加密。程序按相邻节点的中点判断单元中心是否处在实体内。上述三种网格的 `solid` 应依次为 128、96、64。三种网格的入口流量均为 6.4，静止固壁的 `wall_flux_error` 应为零。`divergence` 取各流体单元净流出量除以当地体积后的最大绝对值。显式预测的时间步需要按最小物理网格间距复核。

载荷按三角面求积。每个求积点用物理单元宽度沿法向的投影确定两个采样距离，再按真实单元中心位置插值。程序支持 `linear_fit` 和 `quadratic` 两种切向剪切估计。采样点需要有效的同侧流体供值点，遇到越界、被实体遮挡或跨越半个周期的模板会报错。

非零拉伸目前仅支持单个静止闭合体，要求实体内部有单元中心，流体与压力出口连通，z 向长度小于一个周期减去一个网格间距。原有圆柱的端盖跨越整个 z 周期，不能直接用于这一路径。运行时只写 CSV。多体、薄片、运动体、FSI、壁函数、`mirror_remap`、`legacy_faces`、绘图和重启尚未接入。两步算例用于核对离散与输入行为，物理阻力还需要网格和时间步收敛检查。

## 按原版约定复算静止圆柱

新建运行目录并生成圆柱。两组都采用原版近壁模板、普通流体压力方程和网格面积分。第一组从与 VWiS 一致的均匀来流启动，第二组在第 0 步额外投影。默认配置仍在普通流体与近壁流体上共同求压。

~~~bash
case_dir="$AVWIS_SOURCE/cases/ibm"
exe="$AVWIS_BUILD/avwis_ibm_flow"
work=$(mktemp -d "$AVWIS_RUN_ROOT/ibm-regular.XXXXXXXX")
cd "$work" || exit 1
python3 -B "$case_dir/make_cylinder.py" cylinder.ucd
for mode in uniform projected; do
    "$exe" "$case_dir/static_cylinder.in" ibm.steps=4 ibm.output="$mode.csv" \
        ibm.load_scheme=legacy_faces ibm.projection_scheme=legacy_regular \
        ibm.regular_start="$mode"
done
~~~

`legacy_regular` 使用等间距立方单元和单个闭合体，须显式选择 `legacy_faces`。除下节的受力平移外，只支持静止体。薄体、转动、镜像点壁函数、两个增量模式和镜像重映射均不支持。所有普通流体须连到出口，入口和出口不能受阻。更换投影或启动选项须重新计算。

在均匀初场上追加原版 Crank–Nicolson 动量预测时，可用下列命令。默认动量预测仍为显式。详细的[适用范围、检查点、残差容差与逐步对照](../../../_Docs/verification/静止圆柱原版动量.md)列出了这两种动量预测的差异。

~~~bash
"$exe" "$case_dir/static_cylinder.in" ibm.steps=4 ibm.output=cn.csv \
    ibm.projection_scheme=legacy_regular ibm.regular_start=uniform \
    ibm.load_scheme=legacy_faces ibm.momentum_scheme=legacy_cn
~~~

`regular_projected` 表示该行是否做过投影。均匀启动的第 0 行保留实际初始散度。此模式的 `divergence` 只统计普通流体。`wall_flux_error` 仍测量固体交界网格面的最大绝对通量。原版 `-imm 1` 和 `-imm 2` 初始化在强制层与固体间留下非零通量，这些面不参加普通流体压力投影。不要用此模式的散度判断该处是否无穿透。其他字段见[投影说明](../../tests/legacy_replay/REGULAR_PROJECTION.md)，三组差值见[移植记录](../../../_Docs/verification/IBM与FSI移植记录.md#近壁插值和启动方式对整段流场的影响)。

在上述 CN 命令末尾增加 `ibm.legacy_imm=2` 或 `ibm.legacy_imm=3`，可以切换到原版的出口补偿或强迫面通量清零。省略该参数时保持模式 1。模式 2 和 3 要求均匀启动、静止单体、固定标记且不逐步刷新。不同模式的检查点不能互换。模式 2 如产生与压力方程不相容的净流量，本步将被拒绝。模式 3 保留强迫点速度，清零与强迫点相邻的所有面通量。三种方法的压力和载荷有明显差别，详见[原场对照](../../../_Docs/verification/静止圆柱原版动量.md#三种界面处理的原场对照)。

静止体还可显式开启 `ibm.regular_refresh=1`，每步从已接受的速度更新近壁插值。此项仅供[控制试验](../../../_Docs/verification/浸入边界载荷加密.md#在同一初场上重算强迫点)。它要求上述 CN 组合，禁止 FSI。原版静止体只在初始化时做一次插值，默认值 0 保留该行为。两种配置的检查点不能互换。

需要检查居中圆柱的横向力时，可在上述均匀启动的 CN 命令末尾增加 `ibm.regular_symmetry=1`。该选项调整启动出口角点和黏性应力中双侧受阻的横向差分，限于静止单体与模式 1。可以与 `ibm.regular_refresh=1` 同用。默认值 0 保留原版差分。改变设置后要从头计算。居中和偏心结果见[对称差分验证](../../../_Docs/verification/浸入边界载荷加密.md#静止圆柱的可选对称差分)。

### 静止圆柱的 LES 和面应力

在上述均匀启动的 CN 命令末尾增加 `ibm.regular_les=1` 可用常系数 Smagorinsky 模型。再加 `ibm.regular_wall=integral` 或 `ibm.regular_wall=power`，分别启用积分型或幂律型光滑壁模型。两者都按网格面修正动量方程。省略 `ibm.regular_wall` 时只计算涡黏度。换模型要从头计算。

本组要求正黏度、模式 1、单个静止闭合体，保持刷新、对称修正和 `ibm.wallfunction` 关闭。壁面应力模型还要求强迫点与 x、y 外边界保持至少两格距离。续算需保留检查点中的 `Friction`。核对方法和逐时刻差值见[壁面应力进入动量方程后的结果](../../../_Docs/verification/浸入边界壁函数.md#壁面应力进入动量方程后的结果)。

## 单元标记不变时的受力平移

以下算例沿来流方向运动。它从零位移和零速度的均匀初场开始，使用原版压力区域和动量方程。在计算节点创建新目录并沿用上文的 `case_dir` 和 `exe`。

~~~bash
work=$(mktemp -d "$AVWIS_RUN_ROOT/ibm-moving.XXXXXXXX")
cd "$work" || exit 1
python3 -B "$case_dir/make_cylinder.py" cylinder.ucd
"$exe" "$case_dir/static_cylinder.in" ibm.steps=4 ibm.output=moving.csv \
    ibm.fsi=1 "ibm.dgf=1 0 0" ibm.red_vel=2 ibm.damp=0.1 ibm.mu_s=0.01 \
    ibm.str=24 ibm.str_tol=1e-9 ibm.relaxation=0.7 ibm.aitken=1 \
    ibm.load_scheme=legacy_faces ibm.legacy_force_scaling=1 \
    ibm.projection_scheme=legacy_regular ibm.momentum_scheme=legacy_cn \
    ibm.regular_translation=moving_wall
~~~

`moving_wall` 每次试算都按候选位置和壁速重建近壁速度及面通量。弱耦合设 `ibm.str=1`。若任意单元在普通流体、强制层或实体之间改变类别，程序会拒绝试步。可用位移范围取决于网格和表面的相对位置。大幅运动或跨单元时，使用下节的默认投影路径。

`ibm.regular_translation=native_replay` 仅供[原版弱耦合对照](../../tests/legacy_replay/REGULAR_PROJECTION.md#translating-cylinder-with-a-fixed-mask)，要求 `ibm.str=1`。初始化以后只更新几何搜索，流体不再接收新的壁速。程序给出警告，CSV 中 `regular_native_replay=1`。两种模式均逐步更新结构历史，检查点不能互换。

从 VWiS 的弱耦合圆柱接续计算时，先按[联合导入说明](../../tests/legacy_replay/JOINT_RESTART.md)核对原版文件并补采缺失的结构和载荷历史。原版观测组对应 `native_replay`。对[补上结构历史和壁速反馈的对照组](../../../_Docs/verification/受力圆柱原版时序.md#原生第-2-步导入)，可用 `moving_wall` 从第 2 步接续。两者均限单圆柱、固定标签和弱耦合。普通 PETSc 输入和 `DATA_FSI` 表不能直接传给 `ibm.restart`。

## 受力平移与重启

[受力圆柱](fsi_cylinder.in)沿 y 轴运动。以下命令在新目录中先算一步，换分块续算到第 3 步，再做一次连续计算。

~~~bash
case_dir="$AVWIS_SOURCE/cases/ibm"
exe="$AVWIS_BUILD/avwis_ibm_flow"
work=$(mktemp -d "$AVWIS_RUN_ROOT/ibm-fsi.XXXXXXXX")
cd "$work" || exit 1
python3 -B "$case_dir/make_cylinder.py" cylinder.ucd
"$exe" "$case_dir/fsi_cylinder.in" ibm.steps=1 ibm.output=a.csv ibm.checkpoint=step1
"$exe" "$case_dir/fsi_cylinder.in" ibm.restart=step1 ibm.max_grid_size=8 ibm.output=b.csv
"$exe" "$case_dir/fsi_cylinder.in"
~~~

`ibm.steps` 指最终绝对步号。`a.csv` 含第 0、1 步，`b.csv` 从第 2 步开始。检查点只在最后一个已接受步写出。输出文件和检查点目录须使用新路径。续算时保持物理参数、时间步、表面和求解选项相同，允许改变分块。若重启参数不匹配，或 `ibm.steps` 不大于保存的步号，程序会在创建 CSV 和绘图目录前退出。修正输入后可沿用这次未创建的路径。完整检查见 [fsi_audit.py](../../tests/ibm/fsi_audit.py)。

- `ibm.fsi=1` 时，`dgf` 控制 x、y、z 三轴。初始位移相对 UCD 参考面，初始速度在禁用方向须为零。弹簧项取 `red_vel` 的平方，阻尼项系数为 `2*damp*red_vel`，`mu_s` 乘以总积分力。若需按原版的平移受力约定换算，设置 `ibm.legacy_force_scaling=1`。
- `ibm.rfsi=1` 时，`rotdir=0/1/2` 分别选 x、y、z，`moment_center` 给出固定轴心，`initial_angle` 用弧度，`initial_omega` 为有符号角速度。`applied_moment` 给出三分量外力矩。沿用[原版转动方程](../../src/ibm/AVWiSIBStructure.H)，`damp` 只作用于 x 轴。此模式和 `rotor_omega` 转轴输入互斥。
- `ibm.str=1` 用上次接受的载荷做一次弱耦合。`ibm.str>1` 限定同一物理步的强耦合子迭代次数。`relaxation` 为固定权重或 Aitken 初值，`aitken=1` 开启动态松弛。达到上限仍未收敛时，错误信息会给出迭代差、平移方程余量和容差。拒绝步不写入 CSV。
- 平移默认采用 `ibm.structure_solve=checked23`。先做原版 23 次更新，代回方程后若余量超过舍入误差范围，直接解二元线性方程。`direct` 每次都直接解。两种方式都要核对方程。
- 默认 `ibm.fsi_startup=projected` 保留初始化时积分的总力。仅在 `fluid` 投影的弱耦合平移中，可用 `viscous_only` 评估[启动压力冲量](../../../_Docs/verification/IBM与FSI移植记录.md#弱耦合第一步用了哪一次力)。它只让结构第一步取初始黏性力，原流场、CSV 中的原始载荷及后续总力取法不变。改变启动选项或平移求解方式需从头算。多体时按物体设置，例如 `ibm.rear.structure_solve=direct`。

读 CSV 时先看 `fsi_iterations`、`fsi_angle` 和 `fsi_omega`，它们分别是迭代次数、转角和角速度。第 0 行为初始化。`fsi_residual` 是所有活动刚体松弛前迭代差的最大绝对值，各体记录相同。平移另有每个刚体自己的 `fsi_q_residual_*` 和 `fsi_v_residual_*`，分别为按 `2Δt/3` 缩放的[位移和速度方程残差](../../../_Docs/verification/IBM与FSI移植记录.md#强耦合退出时还要检查哪些方程)。强耦合要求三类最大绝对值均不超过 `ibm.str_tol`。弱耦合不以外层迭代差拒绝步。

### 用离散反力驱动平移振子

默认 `ibm.fsi_force=surface` 使用积分载荷。若要单独检查动量传递，给单体平移算例加 `ibm.mirror_remap=1 ibm.interface_reaction=1`。这时 CSV 同时记录表面力和离散反力，结构仍用表面力。把 `ibm.fsi_force` 设为 `reaction` 后，程序自动记录反力并用它驱动平移。两次计算可以用同一份圆柱网格。

~~~bash
case_dir="$AVWIS_SOURCE/cases/ibm"
exe="$AVWIS_BUILD/avwis_ibm_flow"
work=$(mktemp -d "$AVWIS_RUN_ROOT/ibm-reaction.XXXXXXXX")
cd "$work" || exit 1
python3 -B "$case_dir/make_cylinder.py" cylinder.ucd
for force in surface reaction; do
    "$exe" "$case_dir/fsi_cylinder.in" ibm.steps=5 ibm.mirror_remap=1 \
        ibm.open_sweep=1 "ibm.initial_displacement=0 0.0245 0" \
        ibm.interface_reaction=1 ibm.fsi_force="$force" ibm.output="$force.csv"
done
~~~

第 3 步应有 8 个单元重新露出。先对照两份文件的 `velocity_y` 和 `fsi_v_residual_y`。`reaction_force_y` 是该步流体对物体的平均反力。`pressure_force_y`、`viscous_force_y`、`Cd`、`Cl` 和力矩仍按表面载荷输出。其余 `reaction_*_[xyz]` 是流体冲量，`reaction_boundary_*` 单列外边界贡献。

第 0 步 `reaction_recorded=0`，反力各列填零。此时结构以初投影后的表面力起步。弱耦合用上一步接受的力，强耦合按当前试步的反力校正。续算时可以开关观测，必须保持原有的反馈选择。反力反馈限单个闭合刚体、正黏度、均匀笛卡尔网格和 `ibm.fsi=1`，使用 `projected` 启动和未按旧版面积缩放的 `triangles` 载荷。`open_sweep` 可选。旋转、多体、薄片和壁函数均不支持此模式。

要复算壁面外推，在上面两次调用中都加 `ibm.wall_extrapolation=1`，换新目录保存结果。此选项同样要求 `mirror_remap=1` 和无转动的单个闭合物体。它用壁面与反向流体邻点外推黏性差分的固侧值，平流仍用实际壁速。可以单独启用，续算时不能改变。

[反力与功的核算](../../../_Docs/verification/平移反力与结构反馈.md)给出误差和适用范围。固定轴旋转另用[转子反力矩](#比较表面力矩与离散反力矩)。

### 原版平移载荷的换算

开启 `legacy_force_scaling` 后，按每个方向分别数近壁流体与普通流体的相邻面。将正负两侧的面积之和除以 2，得到 CSV 中的 `fsi_area_x`、`fsi_area_y`、`fsi_area_z`。面积超过 $10^{-6}$ 的分量用 $2F_d/A_d$ 驱动结构，其他分量保持积分力。沿周期方向贯穿的圆柱没有端面贡献，因此 z 向面积为零。受力和力矩的原始输出、升阻力系数的参考面积以及转动方程均不改变。

这些面积随候选姿态重算。重启时用重建的单元标记核对已保存的面积。它们代表近壁层外侧的网格面，不能用 UCD 表面的几何投影面积替代。该选项只复现载荷换算约定。原版与当前驱动的积分位置和流体离散仍有差异。

## 串列双圆柱

[串列算例](tandem.in)在同一流场里放两个直径为 1 的圆柱。上游圆柱固定在 $x=-1.25$，下游圆柱在 $x=1.25$ 处沿 y 轴做受力振动。两者使用同一份 UCD 和不同的初始偏移。以下命令在远程计算节点运行。

~~~bash
case_dir="$AVWIS_SOURCE/cases/ibm"
work=$(mktemp -d "$AVWIS_RUN_ROOT/tandem.XXXXXXXX")
cd "$work" || exit 1
python3 -B "$case_dir/make_cylinder.py" cylinder.ucd
"$AVWIS_BUILD/avwis_ibm_flow" "$case_dir/tandem.in"
~~~

`ibm.bodies = front rear` 声明物体顺序。每个名称只能使用字母、数字和下划线，且不得重名。例如，后体的平移方向写作 `ibm.rear.dgf = 0 1 0`。若只给两个数，报错会指向 `ibm.rear.dgf`。同一物体只能选择受力平移或绕固定轴转动。

| 范围 | 输入和结果 |
| --- | --- |
| 整个流场 | `ibm.n_cell`、时间步、黏度、投影、剪切格式、子迭代上限和容差等仍放在 `ibm` 下。所有刚体经过同一次流场求解，全体残差取最大值 |
| 单个物体 | 以 `ibm.rear.` 为例，分别指定 `surface`、`output`、`moment_center`、`reference_area` 及该体的运动或结构参数。`offset` 同时平移参考三角面和力矩中心，结构位移在此基础上叠加 |
| 逐体记录 | `front.csv` 与 `rear.csv` 分别给出位姿、力、力矩和系数。两份文件中的 `Cd` 和 `Cl` 各用本体的 `reference_area`，只有启用 FSI 的物体才写结构列。单元数、散度、入口和出口通量是共用流场的统计量，不能逐体相加 |
| 续算 | `ibm.checkpoint` 保存所有物体和流体。重启时须保持物体名称、次序和几何一致。允许改变分块和并行后端 |

目前要求实体和强制层能够分别辨认。重叠或共用近壁单元会导致试步拒绝。载荷采样点还需避开其他物体的内部。程序不求碰撞和接触力。[串列检查](../../tests/ibm/tandem_audit.py)验证输入次序、重启与下游受力方程。[跨后端续算](../../tests/ibm/backend_restart.py)用 `--cpu`、`--mpi`、`--cuda` 指定三个可执行文件，另给 `--work-root` 指定已有的临时目录。

## 三叶片转子

[转子算例](rotor.in)用三片封闭的矩形叶片检查旋转边界和转轴响应。每片弦长 0.36，厚度 0.16，根部距轴 0.50，最外顶点距轴 1，默认安装角 30°。来流沿 +x。初始方位角 0.07 rad，按右手定则计正。叶片共用一根刚性转轴。这里没有轮毂、机舱、塔架和结构变形。

这里采用浸入边界法直接表示有厚度的叶片。求解器按刚体运动施加壁速，从流场求压力矩和黏性矩。需要用叶素或盘系数给流场加力时，另用[致动线、致动面和致动盘](../actuator/README.md)的三个算例。与仓库原版的对应关系见[风力机模型](../../../_Docs/风力机开发计划.md#风力机用哪种模型)。

沿用上节的构建目录。三条命令依次计算给定角速度、带初速的转矩反馈、从静止锁轴到 `t=0.10` 后起转。

~~~bash
case_dir="$AVWIS_SOURCE/cases/ibm"
exe="$AVWIS_BUILD/avwis_ibm_flow"
out=$(mktemp -d "$AVWIS_RUN_ROOT/ibm-rotor.XXXXXXXX")
cd "$out"
python3 -B "$case_dir/make_rotor.py" rotor.ucd
"$exe" "$case_dir/rotor.in"
"$exe" "$case_dir/rotor.in" ibm.output=feedback.csv \
  ibm.rotor_inertia=0.2 ibm.generator_damping=0.02
"$exe" "$case_dir/rotor.in" ibm.output=start.csv ibm.steps=36 \
  ibm.rotor_omega=0 ibm.rotor_inertia=0.2 ibm.generator_damping=0.02 \
  ibm.rotor_hold_steps=10
~~~

| `ibm.` 参数 | 含义 |
| --- | --- |
| `moment_center`、`reference_area` | 对 x 轴转子，给出轴心和扫掠面积 $\pi R^2$。半径取顶点至轴线的最大距离。输入面积的相对误差须在 $10^{-6}$ 内 |
| `rotor_omega`、`rotor_angle` | 指定角速度即启用旋转，零值也有效。角速度用 rad/时间单位，初始转角用 rad，默认转角为零。不可同时平移或使用 `stationary_increment` |
| `rotor_kinematics` | 默认 `analytic`，每步累加角度，用瞬时角速度设置壁速。`indexed` 和 `vwis` 都按绝对步号算转角，前者用瞬时壁速，后者用原版节点中心差分壁速。两者都限单个定速转子，可绕任一坐标轴，要求 `rotor_angle=0`，不能给转动惯量 |
| `rotor_step_offset` | 仅用于 `indexed` 或 `vwis`，非负整数，默认 0。只给计算转角的步号加偏移，时间和 CSV 步号照常从零开始 |
| `rotor_inertia` | 省略时保持给定转速。指定正转动惯量时，流体转矩反馈给转轴。密度取 1，惯量和阻尼须与流体单位一致 |
| `generator_damping` | 需同时指定转动惯量。非负线性阻尼，默认零。仅模拟转轴上的阻力矩 |
| `shaft_applied_torque` | 作用于独立 x 轴的常量力矩，正值沿 +x，默认零。仅用于有正惯量的单个转子。保持初速结束后生效 |
| `rotor_hold_steps` | 有惯量时先按初速运行的步数，默认 1，最小 1。设为 $m$ 时，第 $m+1$ 步首次更新转速。第 0 步投影载荷不反馈 |
| `rotor_reaction` | 默认 0。设为 1 时记录正时间步的流体角动量、各项角冲量和离散反力矩，不改变载荷来源 |
| `rotor_shear_stages` | 设为 1 时记录四个阶段绕当前轴的黏性矩，默认 0。要求单个闭合定轴转子、均匀直角网格、三角面载荷和标准投影 |
| `shaft_torque` | 默认 `surface`。选 `reaction` 时须指定正惯量，程序自动记录反力矩，不能同时显式设置 `rotor_reaction=0` |
| `shaft_iterations` | 有惯量的单体 x 轴转子每步最多试算几次。默认 1，直接使用上一步的流体转矩。取 2 或更大值时，在本步内迭代 |
| `shaft_quadrature` | 默认 `endpoint`。在同一步内迭代时，`endpoint` 用当前试步流体矩，`trapezoidal` 用前一接受步和当前试步流体矩的平均值。后者要求 `shaft_iterations` 至少为 2 |
| `shaft_tolerance`、`shaft_relaxation` | 只在迭代时指定。前者为绝对力矩容差，默认 $10^{-9}$，须为有限正数。后者为松弛系数，默认 0.5，取值 $(0,1]$ |
| `shaft_aitken` | 默认 0。设为 1 时要求 `shaft_iterations` 至少为 2，`shaft_relaxation` 为初始权重，取值 $[0.1,1]$。与结构振子的 `ibm.aitken` 分别设置 |

x 轴转子的叶尖每步弧长须满足 $R|\Delta\theta|\le\min(\Delta y,\Delta z)$。扫掠圆盘在 y、z 两侧均须留出至少一格，并给两层载荷采样留出流体空间。替换叶片时，可使用同一转轴上的多个互不相交的闭合 UCD 表面。当前不支持转子跨越周期接缝。

x 轴转子 CSV 追加 `rotor_angle`、`rotor_omega`、`torque_x` 和 `aero_power`。其中 $Q$ 是流体对转轴的压力与黏性转矩之和，气动功率为 $Q\omega$。`torque_used` 和 `generator_power` 分别是该步实际使用的流体转矩和按中点转速计算的阻尼耗功。保持初速时两者均记零。`tsr`、`Ct`、`Cp` 分别为 $\omega R/U$、$F_x/(\tfrac12 AU^2)$、$Q\omega/(\tfrac12 AU^3)$。`velocity_*` 记录轴心平移速度，因此为零。

### 厚叶片的叶尖涡

使用上文的几何文件，带初速锁轴四步，再让压力矩、黏性矩和阻尼共同改变转速。使用新目录接收 AMReX 场和 NumPy 计算结果。

~~~bash
"$exe" "$case_dir/rotor.in" ibm.output=wake.csv ibm.steps=120 ibm.dt=0.01 \
    "ibm.n_cell=54 48 48" ibm.max_grid_size=64 ibm.rotor_hold_steps=4 \
    ibm.rotor_inertia=0.2 ibm.generator_damping=0.02 ibm.plot_dir=wake ibm.plot_interval=60
python3 -B "$AVWIS_SOURCE/tests/ibm/rotor_vortex.py" --plot wake/plt00120 --out tip120
~~~

只在中心和六个相邻格都属于普通流体时计算中心差分。x、y 边界最外层略过，z 方向跨周期缝。`tip120/fields.npz` 保存物理格心坐标、有效掩码、涡量和 Q。无效处为 NaN，数组下标顺序为 z、y、x。`summary.json` 给出以原点为轴心、单位半径的[叶尖环带统计](../../../_Docs/verification/叶尖涡与变转速反馈.md#有厚度的叶片)。

### 按 VWiS 的定速节点运动计算

在已生成 `rotor.ucd` 的目录中运行。算例文件带有初相位，须显式覆盖。下面从原版逻辑步 7 的位置开始，写到物理步 12。

~~~bash
"$exe" "$case_dir/rotor.in" ibm.output=vwis.csv \
  ibm.rotor_kinematics=vwis ibm.rotor_angle=0 ibm.rotor_step_offset=7
~~~

第 $n$ 步的转角为 $\omega\Delta t(n+7)$。CSV 的 `rotor_omega` 是给定轴速，`rotor_wall_omega` 是由节点中心差分得到的等效壁面角速度 $\sin(\omega\Delta t)/\Delta t$。叶片求积和流体边界用后者。绕 x 轴时，`aero_power`、`tsr`、`Cp` 仍按给定轴速计算。续算需保留原模式、原偏移和给定轴速。不要把已算步数再加进偏移。[定速对照](../../../_Docs/verification/VWiS风轮运动与转轴时序.md#定速旋转)列出与原版的对应范围。

若需单独检查壁速的影响，将 `vwis` 换为 `indexed`，其余物理参数保持一致，并另给输出文件名。两次计算在同一步使用相同转角。`indexed` 的 `rotor_wall_omega` 和 `rotor_omega` 相等。若叶根恰经过单元中心，直接与默认累加角度的算例比较，可能受舍入误差引起的分类变化影响。

`ibm.shaft_applied_torque` 非零时，另写 `shaft_applied_torque` 与 `shaft_applied_power`。保持初速时均为零。释放后，外矩正负按轴向约定，功率正负由外矩和中点角速度的乘积决定。外矩不计入流体转矩、`aero_power` 或 `Cp`。续算时要保留外矩的值。设为零和省略该项使用相同的历史格式。原版结构转动路径 `ibm.rfsi=1` 仍用 `ibm.applied_moment`。

打开 `ibm.rotor_shear_stages=1` 后，`rotor_shear_predicted`、`rotor_shear_mirrored`、`rotor_shear_provisional`、`rotor_shear_projected` 依次为预测、镜像插值、临时面通量重构、投影后重构的黏性矩。最后一列应与同轴 `viscous_moment_*` 一致。第 0 行记录初始化，累计功从第 1 步开始算。每次试步都增加取样和归约，只有接受步写入 CSV。续算时可单独开关这项诊断。

短测 `ctest --test-dir "$AVWIS_BUILD" -R '^avwis_ibm_rotor$' --no-tests=error --output-on-failure` 检查镜像起转、载荷方向和轴系功。完整试验另用下列命令，输出一整圈和八组起转历史。复核已有结果时省略 `--exe`。

~~~bash
python3 -B "$AVWIS_SOURCE/tests/ibm/rotor_study.py" \
  --exe "$exe" --work "$out/study"
~~~

[风力机开发计划](../../../_Docs/风力机开发计划.md)列出起转对照、尚未通过的物理验收和下一步工作。

### 改变载荷采样距离

在均匀直角网格上，闭合非薄体使用 `ibm.load_scheme=triangles` 时可指定 `ibm.load_offset`。它给出第一个采样点到壁面的距离，单位为沿面法向的投影格宽。第二点再向外移一个投影格宽。取值范围为 $[1,2]$，默认 1.5。多体共用此值，薄体、拉伸网格或 `legacy_faces` 需省略此参数。不能把采样点放到其他物体里，或让连线穿壁。

在已有 `rotor.ucd` 的目录下执行以下命令。给定转速时，三次运行的速度、压力和离散反力矩应一致。对照各自的 `pressure_moment_x`、`viscous_moment_x` 和 `torque_x` 可判断表面力矩受采样位置的影响。

~~~bash
for c in 1 1.5 2
do
  "$exe" "$case_dir/rotor.in" "ibm.output=offset-$c.csv" \
    "ibm.load_offset=$c" ibm.rotor_reaction=1
done
~~~

用表面力矩驱动时，改变采样位置也会改变后续运动和流场。比较同一流场的逐片载荷，可用[已有检查点复算](../../../_Docs/verification/转子采样距离与转轴松弛.md#复算)。

### 比较表面力矩与离散反力矩

沿用上面的工作目录和 `rotor.ucd`。下列两次计算从静止保持到 `t=0.10`，再用不同力矩起转。两次都输出两种力矩，便于在同一条轨迹上比较。

~~~bash
for source in surface reaction
do
  "$exe" "$case_dir/rotor.in" "ibm.output=$source.csv" \
    ibm.steps=144 ibm.dt=0.0025 ibm.rotor_hold_steps=40 \
    ibm.rotor_omega=0 ibm.rotor_inertia=0.2 ibm.generator_damping=0.02 \
    ibm.rotor_reaction=1 "ibm.shaft_torque=$source"
done
~~~

反力矩观测与转轴强耦合均限均匀直角网格上的单个闭合非薄壁刚体。轴心固定，沿 x 轴旋转，表面载荷采用三角面积分。面通量可用默认方法或 `ibm.persistent_increment=1`。多体列表、结构振子、壁函数、拉伸网格、镜像重映射和原版常规单元投影均不在适用范围内。

- `torque_x`、`aero_power`、`Cp` 始终按表面应力计算。`rotor_reaction_torque` 是刚结束这一步的离散平均反力矩。第 0 步 `rotor_reaction_recorded=0`，新增各列为零。
- `rotor_reaction_constraint` 为面约束对流体的角冲量。后缀 `_wall`、`_opened`、`_persistent` 对应当前固壁面、本步新开的流体面和两步均连通的流体面。三项相加应等于总量。
- `torque_used` 与 `shaft_applied_torque` 之和乘本步转角增量，再扣除 `generator_power` 乘步长，结果应等于转轴动能增量。没有外矩列时按零计算。
- 重启可增减纯观测列。启用反力矩反馈时，联合检查点保存最后接受的反力矩，续算必须保持反馈来源不变。面通量方法、迭代上限、容差、松弛方式、初始权重和载荷采样距离也须保持一致。

### 在同一步内迭代转轴和流场

在生成过 `rotor.ucd` 的工作目录里运行。下面从静止保持到 $t=0.10$，用反力矩驱动转轴至 $t=0.12$。将 `ibm.shaft_torque` 改为 `surface`，同时更换输出文件名，即可对照表面力矩反馈。

~~~bash
"$exe" "$case_dir/rotor.in" ibm.output=coupled.csv \
  ibm.rotor_omega=0 ibm.rotor_inertia=0.2 ibm.generator_damping=0.02 \
  ibm.steps=48 ibm.dt=0.0025 ibm.rotor_hold_steps=40 \
  ibm.persistent_increment=1 ibm.rotor_reaction=1 ibm.shaft_torque=reaction \
  ibm.shaft_iterations=64 ibm.shaft_tolerance=1.e-9 ibm.shaft_relaxation=0.65
~~~

释放后先以上一步流体力矩估计当前转速和转角。每次试算均从上一步已接受的流场出发。`shaft_iterations` 输出本步实际试算次数，`shaft_residual` 输出目标流体力矩与 `torque_used` 的绝对差。程序在松弛前判断收敛，锁轴阶段两列均为零。耗尽试算次数时，程序报告残差并退出，CSV 和流场图只保留已接受的步，终点检查点不会写出。

给上面的命令追加 `ibm.shaft_quadrature=trapezoidal`，并更换输出文件名。释放后，新增列 `shaft_previous_torque` 保存上一步接受的流体矩，`shaft_torque_target` 保存它与本步接受矩的平均值。保持期两列均为零。恒定外矩单独计入一次。续算要保留取矩方式。若选 `reaction`，平均的是相邻两个时间步内的平均反力矩。详见[转轴功和时间步](../../../_Docs/verification/VWiS风轮运动与转轴时序.md#受力起转)。

要启用 Aitken 松弛，在上面的命令中加 `ibm.shaft_aitken=1` 并换一个输出文件名。每个物理步都从 0.65 开始，后续权重限制在 $[0.1,1.2]$。新增的 `shaft_weight` 是产生接受试步时所用的最后一个权重。保持初速或第一次试算即收敛时，该列为零。[转轴对照](../../../_Docs/verification/转子采样距离与转轴松弛.md)分别核对两种力矩反馈。

例如在上面的命令中追加 `ibm.shaft_applied_torque=-0.03 ibm.rotor_shear_stages=1`。第 41 步起，转轴同时承受当步迭代的流体转矩、沿 −x 的恒定外矩和线性阻尼。外矩不会随转向反号。[旋转剪切与外加轴矩](../../../_Docs/verification/旋转剪切与外加轴矩.md#复算)给出带外矩的接续计算与功的核对方法。

[转轴强耦合与面约束分解](../../../_Docs/verification/转轴强耦合与面约束分解.md)给出独立求根、整圈轴功和步长对照。

[逐项定义与试验结果](../../../_Docs/verification/转子角冲量与轴功.md)给出两种转矩的差异。反力矩可用于检查离散守恒，当前加密试验尚未给出可信的风轮功率。

## 绕其他坐标轴规定转速

`ibm.rotor_omega` 与 `ibm.rotdir=0/1/2` 组合，分别绕通过 `moment_center` 的 x、y、z 轴按右手规则转动。省略 `rotdir` 时沿用 x 轴。网格、来流和几何文件的坐标系保持不变，换轴时需检查扫掠半径和边界距离。原版 VWiS 两组轴心的区别见[节点转动复演](../../tests/legacy_replay/ROTATION_REPLAY.md)。

绕 y、z 轴规定转速时，`reference_area` 取正值，供世界坐标系下的阻力与升力系数使用。CSV 在常规载荷列后追加 `rotor_angle`、`rotor_omega` 和 `torque_y` 或 `torque_z`。这两种模式不计算风机专用的尖速比、推力系数和功率系数，也不接受转子惯量、发电机阻尼或锁轴步数。需要由力矩解出角速度时，使用[结构转动](#受力平移与重启)的 `ibm.rfsi=1`。

[换轴检查](../../tests/ibm/prescribed_axis_audit.py)比较非轴对称几何在初始角和预先旋转 UCD 下的受力。更换分块可以续算，更换转轴或中心需要重新启动。

## 圆柱输入和几何

自备物面时，可用安装目录下的 `bin/avwis_convert_surface model.stl body.ucd`，然后指定 `ibm.surface=body.ucd`。也可以在源码目录运行 `python3 scripts/convert_surface.py model.obj body.ucd`。转换器需要 Python 3.9 或更新版本，接受 ASCII 或二进制 STL 和三角面 OBJ。它保留坐标单位和三角形绕序，检查闭合性与相邻面方向，拒绝覆盖已有文件。转换前请检查自交、外法向和尺度。

[生成器](make_cylinder.py)输出 130 个顶点、256 个三角形，横截面为外接半径 0.5 的正 64 边形。两个端盖在 `z = -2` 和 `z = 2.5`，计算域只截取中间 0.5 的跨度。端盖不参与这两个算例的载荷积分。

| `ibm.` 参数 | 本例取值 | 约定 |
| --- | --- | --- |
| `surface`、`output` | `cylinder.ucd`、各自的 CSV | ASCII AVS UCD 三角面，闭合且无自交。输入与输出使用不同文件 |
| `prob_lo`、`prob_hi` | `-2 -2 0`、`4 2 0.5` | x 低端均匀来流，高端零压力。y 两侧滑移，z 周期 |
| `n_cell`、`max_grid_size` | `48 32 4`、`16` | 三方向步长均为 0.125。改变分盒不改变物理分辨率 |
| `inlet_velocity`、`viscosity` | `1`、`0.01` | 单位密度，按来流与直径定义的雷诺数为 100 |
| `dt`、`steps` | `0.005`，静止 12 步或运动 64 步 | 第 0 行来自初始化投影。改变网格或速度后需重新选择显式步长 |
| `motion_amplitude`、`motion_period` | 静止时省略，运动时 `0 0.18 0`、`0.32` | 以参考表面为零位移，正弦平移，壁速取时间导数。每步每个方向位移不超过一个网格间距 |
| `moment_center`、`reference_area` | `0 0 0.25`、`0.5` | 力矩参考点随物体平移。参考面积取直径乘跨度 |
| `projection_tolerance`、`projection_max_iterations` | `1.e-10`、`1000` | 复算流体单元最大绝对散度。超限退出，失败步不写入 CSV |
| `plot_interval`、`plot_dir` | 上例命令行给出 `16`、`cycle` | 同时指定正整数间隔与新目录。省略两者时只写 CSV |

换用自己的表面时，点和单元编号应各自唯一，单元类型为 `tri`。每个连通面片应为可定向流形。表面必须在网格上分辨出固体与近壁流体。与 x、y 外边界至少隔一个单元，还须给载荷的两层法向采样和三线性插值留足流体空间。跨越整个 z 周期的物体应在周期两侧匹配，端盖在运动期间须严格留在域外。短于周期的物体可穿越周期接缝。单个 UCD 内的多个连通部分共用刚体运动，输出合载荷。独立运动应使用[多体输入](#串列双圆柱)。

## 薄板和开口平片

闭合体默认用单元中心判定内外。薄板可能穿过网格，但内部没有任何单元中心。此时可设 `ibm.thin=1`，多体时按物体设置，例如 `ibm.rear.thin=1`。该选项还允许开口的平面三角网格。开口平片的两个面独立采样，`wetted_area` 计两面，`reference_area` 仍由输入指定。

`thin_faces` 统计两端均为流体且被薄体截断的网格面，`thin_forced` 统计为薄体增加的近壁单元。两项都是全域计数。薄片不能与单元中心重合，不能把压力区域隔成与出口不连通的部分。开口曲面、薄片接触与局部切割体积尚未支持。

在计算节点运行[薄体检查](../../tests/ibm/thin_audit.py)会生成厚度 0.04 的闭合板与同尺寸开口平片，检验受力运动、双侧面积、壁函数和换分块重启。工作目录需要已经存在。

~~~bash
python3 -B "$AVWIS_SOURCE/tests/ibm/thin_audit.py" \
    --exe "$AVWIS_BUILD/avwis_ibm_flow" --work-root "$AVWIS_RUN_ROOT"
~~~

## 从 VWiS 导入 UCD 坐标

[UCD 读取器](../../src/ibm/AVWiSIBSurface.cpp)按原版 `ImmersedBoundary::ReadUCD` 的顺序，先将文件中的顶点坐标除以正的特征长度，再加上物体的初始偏移。三轴均按 x、y、z 排列。设文件坐标为 $\mathbf X$，读入后参考位置为 $\mathbf x_0$，则

$$
\mathbf x_0=\mathbf X/L+\mathbf b.
$$

| VWiS 参数 | 当前输入 | 单位与取值 |
| --- | --- | --- |
| `-char_length_ibm` | `ibm.char_length_ibm` | $L$ 与 UCD 坐标同单位，默认 1。须为有限正数 |
| `-CMx_c -CMy_c -CMz_c` | `ibm.offset` | $\mathbf b$ 按网格单位给出，默认三个分量均为零 |
| `-x_c -y_c -z_c` 或旋转轴心 `-x_r -y_r -z_r` | `ibm.moment_center` | 以网格单位填写加偏移前的中心。若原版给的是世界坐标 $\mathbf c$，此处填 $\mathbf c-\mathbf b$ |

读取器不自动旋转坐标轴。[圆柱复演](../../tests/legacy_replay/IBM_REPLAY.md)中，原版入口沿 K 轴，当前驱动的入口沿 x 轴。若沿用该复演的坐标约定，先将原版的 $(X,Y,Z)$ 变换为 $(Z,Y,-X)$，再按上表读入。偏移、中心和运动向量采用同一旋转。例如原版轴心 $(-0.25,0,0)$ 对应当前坐标 $(0,0,0.25)$。此旋转保持右手系，三角形连接顺序不变。

若 UCD 采用毫米、网格采用米，原点平移至 $(2,0,0.5)$ 米，目标轴心为 $(2,0,1.5)$ 米，输入如下。

~~~text
ibm.char_length_ibm = 1000
ibm.offset = 2 0 0.5
ibm.moment_center = 0 0 1
~~~

多体算例分别写入各物体的前缀，如 `ibm.front.char_length_ibm` 和 `ibm.rear.offset`。原版的这组 UCD 换算参数作用于所有物体，复现时按体填写同一组数值。各体也可以使用不同的文件单位。原版 `CurvGrid::ReadGrid` 另用 `-chact_leng` 换算流体网格。本程序的 `prob_lo`、`prob_hi`、平移和结构位移均直接采用网格单位，`reference_area` 应按网格长度的平方给出。

几何检查和包围盒树构建使用换算后的坐标。若换算产生无穷大、重复点或退化三角形，读入阶段即报错。重启校验使用换算后的顶点、定向连接关系和最终力矩中心。换用预处理文件时，这些数据须逐位一致，并保持其余续算参数匹配。[应用测试](../../tests/ibm/ucd_transform_audit.py)核对单体换算后跨分块续算、几何不匹配拒绝及双体独立单位下的流固耦合响应。

## 可选的载荷与面通量更新

- `ibm.wallfunction=1` 从第一步起应用[原版光滑或粗糙壁函数](../../../_Docs/verification/浸入边界壁函数.md)，初始化仍采用无滑移线性插值。黏度须为正。`ibm.roughness_size` 与坐标同单位，零表示光滑壁面。关闭壁函数时粗糙度须为零。
- `ibm.load_scheme=legacy_faces` 在普通流体和近壁流体之间的网格面上积分。默认值为 `triangles`。网格面积分不能与 `thin=1` 或显式指定的 `ibm.shear_scheme` 合用。输出的 `native_raw_moment_x` 等三列沿用原版力矩符号，转动方程仍用右手系力矩。此选项和[逐轴面积换算](#原版平移载荷的换算)分别控制积分与结构输入。重启时须保留原配置。
- 短物体平移或绕 z 轴旋转时，`legacy_faces` 先将积分面移回[物体所在的周期像](../../../_Docs/09_浸入边界法.md#周期力臂与近距离采样)，再计算力臂。贯穿周期的圆柱沿用域内坐标。
- `ibm.momentum_budget=1` 要求开启 `mirror_remap`。`momentum_budget_recorded=1` 的行给出六个阶段各方向的流体动量，依次为 `start`、`predicted`、`carried`、`contracted`、`implicit`、`projected`。例如 `momentum_projected_y` 是投影后重构的横向动量。此项默认关闭，核算方法见[平移圆柱动量与功](../../../_Docs/verification/平移圆柱动量与功.md)。
- `ibm.shear_scheme=quadratic` 用壁速和两层流体速度拟合二次多项式。默认 `linear_fit` 保持原剪切力算法。此项只改变载荷计算。
- `ibm.mirror_remap=1` 在近壁一格内隐式施加镜像速度，并在流体面趋于关闭时修正原有相对通量。该试验限单体、正黏度，与薄体、壁函数及以下两个增量模式互斥。[六周期对照](../../../_Docs/verification/镜像重映射与几何冲量.md)列出步长影响和平均载荷偏差。默认关闭。
- `ibm.open_sweep=1` 要求同时设置 `ibm.mirror_remap=1`。单个闭合体平移时，在单元由固体转回流体或被固体覆盖时转移相对动量，并平滑开闭面的相对通量。周围没有保持流体状态的共面邻格时拒绝本步。默认关闭。旋转体不支持此选项，续算不得切换。详见[局部缺口和全振幅压力对照](../../../_Docs/verification/平移物体的开闭面处理.md)。
- `ibm.stationary_increment=1` 在固定几何上按镜像速度增量更新强制层面通量，并按流向单元通过时间松弛。默认关闭。此项会改变流场，不能用于运动算例。
- `ibm.persistent_increment=1` 可用于规定平移，也可用于转子定速和[两种力矩反馈](#在同一步内迭代转轴和流场)。它只对前后两步均连通流体的面传递通量增量。新打开的面从当前预测速度插值。默认关闭，与 `ibm.stationary_increment` 互斥。此项用于定位运动载荷误差，[首次切换试验](../../../_Docs/verification/浸入边界载荷加密.md#运动强制层的面通量与压力采样)中细步长的升力差反而增大。

[载荷加密与长时对照](../../../_Docs/verification/浸入边界载荷加密.md)列出复测命令及适用范围。实验选项尚未通过真实圆柱载荷的空间收敛检查。

## 圆柱输出

- `step,time` 给出初始化及每个接受步。`position_*` 是当前力矩参考点，`velocity_*` 是物体速度。振荡初始位移为零，此时横向速度最大。
- `fluid,forced,solid` 分别计数普通流体、近壁流体和固体，三者之和为 6144。`newly_covered,newly_revealed` 是相邻步的转换次数。`fallback_stencils` 汇总镜像点和露出恢复中未使用三点模板的次数。
- `projection_iterations,initial_divergence,divergence` 记录迭代数和投影前后的最大流体散度。`wall_flux_error` 是流固交界网格面上相对壁速的最大绝对体积通量误差。`inlet_flux,outlet_flux` 同取正 x 方向。
- `pressure_force_*`、`viscous_force_*` 和两组 `*_moment_*` 为流体施加给物体的力和力矩。`Cd,Cl` 用总力的 x、y 分量除以 `0.5 * inlet_velocity² * reference_area`。`wetted_area` 是参与积分的面积，默认累计三角面，`legacy_faces` 累计近壁流体和普通流体之间的网格面。
- `cycle/plt00000` 到 `cycle/plt00064` 是五个 AMReX 单层 Plotfile，依次包含 `u,v,w,p,ib_tag,div`。始终包括初态与末态。`ib_tag=3` 为固体，可在查看流体散度时屏蔽。绘图文件不含续算历史。

## 静止体面元统计

`avwis_ibm_flow` 默认关闭面元统计。对均匀网格上的单个静止闭合体，可以另外给出新目录 `ibm.surface_dir` 和正整数 `ibm.surface_interval`。下面的例子沿用长方体网格输入，将拉伸量置零。初态和末态始终输出，每个时间层对每个三角形只写一条记录。

~~~bash
case_dir="$AVWIS_SOURCE/cases/ibm"
out=$(mktemp -d "$AVWIS_RUN_ROOT/ibm-stats.XXXXXXXX")
"$AVWIS_BUILD/avwis_ibm_flow" "$case_dir/stretched_box.in" \
  "ibm.surface=$case_dir/stretched_box.ucd" ibm.y_stretch=0 ibm.steps=3 \
  "ibm.output=$out/flow.csv" "ibm.surface_dir=$out/faces" \
  ibm.surface_interval=1 ibm.surface_format=csv
~~~

输出文件从 `faces/surface000000_0.csv` 到 `faces/surface000003_0.csv`。默认格式为 CSV，改用 `ibm.surface_format=tecplot` 可写出 FEBLOCK 格式的 `.dat`。目录所在文件系统应支持硬链接。

- `area` 为完整三角形的几何面积，`count` 为全局有效强制点数。`count=0` 表示缺测。剪切为零但有样本时，压力仍有效。
- `p` 取当步投影后用于载荷积分的压力场。相对速度和瞬时剪切使用投影前的预测速度。面元均值和合载荷的采样位置不同。
- 平均剪切和雷诺应力取此前已接受的正时间层，由面通量重构的速度逐步累计。输出间隔只控制写文件，不影响累计。第 0 至 3 步的 `history_steps` 依次为 0、0、1、2。

此功能要求正黏度、`fluid` 投影和 `triangles` 载荷，允许壁函数。暂不支持多体、运动、FSI、薄体、拉伸网格和 `mirror_remap`。详见[取样时刻和原版对照条件](../../tests/legacy_replay/SURFACE_STATS.md)。

使用 `ibm.checkpoint` 时，面元帧、最后写出时刻和各供值点的速度累计量一并保存。用 `ibm.restart` 恢复时，仍须开启统计并指定新的面元目录。可改变网格分块、输出间隔和格式。程序从下一步接续，不重复累计已保存的帧。示例见[从第 2 步恢复到第 4 步](../../tests/legacy_replay/SURFACE_STATS.md#从静止体联合检查点续算)。

## 圆柱完整回归

启用 `BUILD_TESTING=ON`，按构建指南编译测试目标后运行短测。以下完整检查使用 Python 3 标准库和实际可执行程序，输出独立目录。短测只跑 3 步静止和 16 步振荡，完整检查跑 12 步和 64 步。

~~~bash
cmake --build "$AVWIS_BUILD" --parallel 4 --target avwis_ibm_checks
ctest --test-dir "$AVWIS_BUILD" -R '^avwis_ibm_' --no-tests=error --output-on-failure
audit="$AVWIS_SOURCE/tests/ibm/cylinder_audit.py"
work=$(mktemp -d "$AVWIS_RUN_ROOT/ibm-audit.XXXXXXXX")
python3 -B "$audit" --exe "$AVWIS_BUILD/avwis_ibm_flow" --work "$work/reference"
~~~

以上一步的单进程结果为参考。在分配了至少三个 CPU 进程的计算节点上，让 `MPI_BUILD` 指向 MPI 构建目录。可用 `--mpi-exec` 指定启动器，用 `--mpi-numproc-flag=-np` 指定进程数选项。

~~~bash
python3 -B "$audit" --exe "$MPI_BUILD/avwis_ibm_flow" --ranks 3 \
  --work "$work/mpi3" --compare "$work/reference"
~~~

[检查脚本](../../tests/ibm/cylinder_audit.py)独立用正多边形半平面计算掩码，核对每步力、流量、对称性和运动，还检查改变力矩中心、错误配置、拒绝覆盖、压力不收敛及绘图帧。比较已有完整结果时可只传 `--work` 和 `--compare`，此时不重新运行程序。

要对照 EB，用独立 CPU 安装前缀和构建目录，按[重建依赖](../../../_Docs/04_编译与运行.md#重建依赖或迁移到新机器)将 `-DAMReX_EB=OFF` 改成 `-DAMReX_EB=ON`。在该 AVWiS 构建中执行 `ctest --test-dir "$AVWIS_BUILD" -R '^avwis_ibm_eb_reference$' -V --no-tests=error`。测试会自行生成同一圆柱并比较两种几何和压力载荷。
